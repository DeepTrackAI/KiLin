"""Verify the ranked document choice list of single-document tools.

The fixture mirrors 080_interactive_tools Q1, "Give me a short overview of
one paper in this collection.", with its three files and the paper
overview's choice question. Ranking is a deterministic stub; the scoped
source services are the real resolver's.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.tools._contract import EarlierTurn, ToolRequest
from kilin.tools._shared.choose_document import choose_document
from kilin.tools._shared.group_reading import choose_group, reading_policy
from kilin.trace_logging import NullTraceLogger
from tests.kilin.tools._shared._support import bind_sources, chunk

BRAPH = Path("tiunn26braph2.pdf")
STUDY = Path("study_a.txt")
DIVA = Path("patil25deep.pdf")
QUESTION = "Give me a short overview of one paper in this collection."
CHOICE = "Which paper should I summarize?"
EXAMPLE = "give me a short summary of smith2020.pdf"
# The 0.1.0b3 reference's options for 080 Q1.
B3_OPTIONS = ("tiunn26braph2.pdf (best match for the question)",
              "study_a.txt (matches the question)",
              "patil25deep.pdf (in this project)")


def ranking(*hits):
    """Return a rank stub listing passages best first."""
    def rank(text):
        return [HybridResult(1.0 / (60 + i), item, ("semantic",))
                for i, item in enumerate(hits)]
    return Mock(side_effect=rank)


class TestRankedChoice(unittest.TestCase):

    def context(self, files=(BRAPH, STUDY, DIVA), hits=None, choose=0,
                scoped=True):
        """Return a model-free tool context over the given files."""
        chunks = [chunk(f"{path.stem}-{i}", f"{path.stem} passage {i}.",
                        path=path.as_posix(), line=10 * i + 1)
                  for path in files for i in range(4)]
        by_id = {item.identifier: item for item in chunks}
        if hits is None:
            # 080 Q1 in 0.1.0b3: four BRAPH passages and one study_a
            # passage in the top five; patil25deep.pdf ranks below them.
            hits = ("tiunn26braph2-0", "tiunn26braph2-1", "study_a-0",
                    "tiunn26braph2-2", "tiunn26braph2-3", "patil25deep-0")
        context = SimpleNamespace(
            instruct=lambda system, **kwargs: system,
            chunks=chunks, rank=ranking(*(by_id[h] for h in hits
                                          if h in by_id)),
            retrieval_count=5, progress=Mock(), done=Mock(),
            trace=NullTraceLogger(), trace_turn_id=None,
            choose=Mock(return_value=choose),
            ask_router=Mock(return_value="ALL"),
            record_source_resolution=Mock(),
        )
        if scoped:
            bind_sources(context)
        return context

    def overview(self, context, question=QUESTION, earlier=()):
        """Choose like paper_overview: PDFs preferred, papers only."""
        return choose_group(
            ToolRequest(question, question, earlier=earlier), context,
            reading_policy((), (), ()), question=CHOICE, example=EXAMPLE,
            prefer=(".pdf",), paper_only=True,
        )

    def test_080_q1_offers_the_b3_options(self):
        context = self.context()
        reading = self.overview(context)
        context.choose.assert_called_once_with(CHOICE, B3_OPTIONS)
        self.assertEqual(reading.anchor, BRAPH)
        self.assertEqual(reading.reason,
                         "chosen by you (best match for the question)")
        self.assertFalse(reading.guessed)
        context.rank.assert_called_once()

    def test_earlier_turn_files_come_first(self):
        earlier = (EarlierTurn(2, "Summarize study_a.txt.",
                               paths=(STUDY,) * 3),)
        context = self.context()
        self.overview(context, earlier=earlier)
        self.assertEqual(context.choose.call_args.args[1], (
            "study_a.txt (used in turn 2)",
            "tiunn26braph2.pdf (best match for the question)",
            "patil25deep.pdf (in this project)",
        ))

    def test_at_most_four_files_preferred_types_first(self):
        files = (BRAPH, STUDY, DIVA, Path("a_notes.md"), Path("b2020.pdf"),
                 Path("c2021.pdf"))
        context = self.context(files, hits=("study_a-0", "study_a-1"))
        self.overview(context)
        self.assertEqual(context.choose.call_args.args[1], (
            "study_a.txt (best match for the question)",
            "b2020.pdf (in this project)",
            "c2021.pdf (in this project)",
            "patil25deep.pdf (in this project)",
        ))

    def test_refusal_names_the_best_matches(self):
        """Nobody to ask, or a cancel, never selects a file."""
        expected = ("No single document was chosen. Name one, for example: "
                    "give me a short summary of smith2020.pdf. Best "
                    "matches: tiunn26braph2.pdf, study_a.txt, "
                    "patil25deep.pdf.")
        for chooser in (None, Mock(return_value=None)):
            with self.subTest(chooser=chooser):
                context = self.context()
                context.choose = chooser
                self.assertEqual(self.overview(context), expected)
                decision = context.record_source_resolution.call_args.args[0]
                self.assertEqual(decision.status, "ambiguous")
                self.assertEqual(decision.paths, (BRAPH, STUDY, DIVA))

    def test_named_paper_is_not_ranked(self):
        """080 Q5 names its paper: no list, no ranking."""
        context = self.context()
        reading = self.overview(
            context, "Give me a short overview of patil25deep.pdf.",
        )
        self.assertEqual(reading.anchor, DIVA)
        context.choose.assert_not_called()
        context.rank.assert_not_called()

    def test_physical_inventory_host_ranks_its_chunks(self):
        """A host without scoped services ranks every chunk, as before."""
        context = self.context(scoped=False)
        chosen = choose_document(
            ToolRequest(QUESTION, QUESTION), context, question=CHOICE,
            example=EXAMPLE, prefer=(".pdf",), paper_only=True,
        )
        context.choose.assert_called_once_with(CHOICE, B3_OPTIONS)
        self.assertEqual(chosen, (
            BRAPH, "chosen by you (best match for the question)", False,
        ))


if __name__ == "__main__":
    unittest.main()
