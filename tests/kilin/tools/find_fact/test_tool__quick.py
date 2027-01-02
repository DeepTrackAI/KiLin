"""Test the quick answer of the fact search.

Check which passages it reads when terms of the question are in the
documents or missing, its plan, and when it reads one more page.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import unittest
from unittest.mock import Mock

from kilin._document_resolution import DocumentResolution
from kilin._instructions import InstructionContext
from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.tools import EarlierTurn, ToolRequest, find_fact as tool
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.find_fact._support import _quick_context


class TestQuickAnswer(unittest.TestCase):

    def _quick(self, texts, question, terms, closest, page=5, **settings):
        """Give a quick answer; ``closest`` ranks the passages per query."""

        passages = [chunk(str(number), text, path="a.md")
                    for number, text in enumerate(texts, 1)]
        context = _quick_context(passages, terms)
        context.retrieval_count = page
        context.rank.side_effect = lambda query: [
            HybridResult(1.0, passages[number - 1], ("semantic",))
            for number in closest.get(query, range(1, len(texts) + 1))
        ]
        context.ask_model = Mock(return_value="NOTHING")
        context.write.return_value = "Not stated."
        result = tool.run(
            tool.FactSettings(**settings), ToolRequest(question, question),
            context,
        )
        read = [number for number, text in enumerate(texts, 1)
                if f"[{number}] {text.strip()}" in "".join(
                    call.args[1] for call in context.ask_model.call_args_list)]
        return read, context, result

    def test_quick_answer_ranks_when_no_passage_has_the_terms(self) -> None:
        """Answer from ranked passages when the exact terms are absent.

        """

        passages = [
            chunk("a", "Introduction to brain networks.", path="a.md"),
            chunk("b", "Graph measures and statistics.", path="a.md"),
            chunk("c", "Implemented in MATLAB with C++ parts.", path="a.md"),
        ]
        question = "Which languages does metadata table C6 list?"
        context = _quick_context(passages, ["metadata table C6"])
        context.instruct = InstructionContext(
            "Project", "Intent", (
                ("evidence_available", "Evidence marker."),
                ("evidence_unavailable", "No evidence marker."),
                ("multiple_sources", "Multiple sources marker."),
                ("incomplete_coverage", "Coverage marker."),
            ),
        ).compose

        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )

        context.write.assert_called_once()
        self.assertTrue(context.write.call_args.args[0].startswith(
            "Project\n\nIntent\n\n"
        ))
        system = context.write.call_args.args[0]
        self.assertIn("Evidence marker.", system)
        self.assertIn("Coverage marker.", system)
        self.assertNotIn("No evidence marker.", system)
        self.assertNotIn("Multiple sources marker.", system)
        prompt = context.write.call_args.args[1]
        self.assertIn("Passages by document", prompt)
        # Ranked passages are numbered 1, 2... in reading order.
        self.assertIn("[1] Graph measures", prompt)
        self.assertIn("[2] Implemented in MATLAB", prompt)
        self.assertNotIn("Introduction to brain networks", prompt)
        # The quote is in passage [2], so the citation moves there.
        self.assertIn('C++" [2].', result.answer)
        self.assertEqual(
            result.summary["quote_citations"], {"moved": 1, "unplaced": 0}
        )
        self.assertIn("best-ranked passages", result.answer)
        self.assertIn("“metadata table C6”", result.answer)
        self.assertEqual(
            result.summary["terms_without_hits"], ["metadata table C6"]
        )
        self.assertEqual(
            [(item["citation"], item["text"]) for item in result.evidence],
            [(2, "Implemented in MATLAB with C++ parts.")],
        )
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.quick_label, "Quick answer")
        self.assertIn("No passage mentions", plan.quick_note)

    def test_ranked_passages_are_only_a_part(self) -> None:
        """What is not in them can stand elsewhere in the same file."""

        passages = [
            chunk("a", "The bell was cast in 1911.", path="tower.md"),
            chunk("b", "The tower has 140 steps.", path="tower.md"),
            chunk("c", "The clock is wound twice a week.", path="tower.md"),
        ]
        question = "What did the new rope of the bell cost?"
        for page, rule in (
            (2, "What was found does not cover every passage of tower.md. If "
                "something that the question asks for is not above, say that "
                "it was not found in the passages read, and not that a "
                "document does not state it."),
            (3, "Every passage of tower.md was read. If something that the "
                "question asks for is not above, say plainly that it is not "
                "stated there."),
        ):
            with self.subTest(page=page):
                context = _quick_context(passages, [])
                context.retrieval_count = page
                context.instruct = InstructionContext(conditional=(
                    ("incomplete_coverage", "Coverage marker."),)).compose
                result = tool.run(tool.FactSettings(),
                                  ToolRequest(question, question), context)
                system, prompt, _ = context.write.call_args.args
                self.assertIn(f"\n{rule}\nFollow any length", prompt)
                self.assertNotIn("examined material", prompt)
                self.assertEqual("Coverage marker." in system, page == 2)
                self.assertEqual(result.summary["passages_read"], page)
                self.assertNotIn("record", result.summary)

    def test_ranked_passages_of_several_files(self) -> None:
        """Only a file whose passages are all given can lack something."""

        context = _quick_context([
            chunk("a", "The bell was cast in 1911.", path="bell.md"),
            chunk("b", "The tower has 140 steps.", path="tower.md"),
            chunk("c", "The tower is of brick.", path="tower.md"),
            chunk("d", "The clock is wound twice a week.", path="clock.md"),
        ], [], links=(("clock.md", "tower.md", "supplement_to"),))
        question = "What did the repair of the tower cost?"
        tool.run(tool.FactSettings(related_evidence=("supplement_to",)),
                 ToolRequest(question, question), context)
        prompt = context.write.call_args.args[1]
        # The two that rank best are the last passages of two files.
        self.assertIn("tower.md:\n[1] The tower is of brick.\n\n"
                      "clock.md (linked to tower.md):\n[2] The clock", prompt)
        self.assertIn("does not cover every passage of bell.md and tower.md. ",
                      prompt)
        self.assertIn("But every passage of clock.md (linked to tower.md) was "
                      "read: say plainly what is not stated there.\n", prompt)

    def test_files_with_the_same_name(self) -> None:
        """Give the ranked passages of both to the answer."""

        context = _quick_context([
            chunk("a", "The bell is of bronze.", path="old/bells.md"),
            chunk("b", "The bell is of steel.", path="new/bells.md"),
        ], [])
        question = "Which metal is the bell made of?"
        tool.run(tool.FactSettings(), ToolRequest(question, question),
                 context)
        self.assertIn("bells.md:\n[1] The bell is of bronze.\n\n"
                      "bells.md:\n[2] The bell is of steel.\n\n",
                      context.write.call_args.args[1])

    def test_quick_answer_from_a_note_that_cites_the_page(self) -> None:
        """Answer from the only note, which cites page 3 for passage 2."""

        passages = [
            replace(chunk(str(page), text, path="ocr_pages.pdf"),
                    kind="pdf_page", section=f"Page {page}")
            for page, text in (
                (1, "NATIVE PANEL: LARK-01\n\n"
                    "The calibration wavelength is 520 nm."),
                (3, "SCAN PANEL: ORCHID-17\nExposure time: 37 milliseconds."
                    "\nSynthetic test information."),
                (4, "Mixed panel\nMIXED PANEL: IRIS-29\nFrame count: 240."),
            )
        ]
        question = "What is ORCHID-17's exposure time?"
        note = "- ORCHID-17's exposure time is 37 milliseconds"
        context = _quick_context(passages, ["ORCHID-17"])
        context.ask_model = Mock(return_value=f"{note} [3]")
        context.write = Mock(return_value=f"{note[2:]} [2].")
        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )
        context.ask_model.assert_called_once()
        self.assertIn("[2] Source: ocr_pages.pdf | Page 3 | Lines 1-3\n",
                      context.ask_model.call_args.args[1])
        self.assertIn(
            f"{note} [2] (source coordinates: citation 2: ocr_pages.pdf | "
            "Page 3 | Lines 1-3)\n", context.write.call_args.args[1],
        )
        self.assertTrue(result.answer.startswith(f"{note[2:]} [2]."))
        self.assertEqual(
            [(item["citation"], item["page"]) for item in result.evidence],
            [(2, 3)],
        )

    def test_quick_answer_reads_closest_to_an_absent_term(self) -> None:
        """The paper words "exposure time" as "37 ms exposure"."""

        texts = ("The authors thank the workshop.",
                 "Images used a 37 ms exposure.",
                 "The acquisition temperature was 22 C.",
                 "Drift was corrected afterwards.")
        read, context, result = self._quick(
            texts, "What exposure time and acquisition temperature are used?",
            ["exposure time", "acquisition temperature"],
            # Passage 3 is read anyway, so it does not use up the page.
            {"exposure time": (3, 2, 4, 1)}, page=1,
        )
        self.assertEqual(read, [2, 3])
        plan = context.confirm.call_args.args[0]
        self.assertEqual(
            (plan.quick_label, plan.quick_items, plan.quick_note),
            ("Quick answer", 2,
             "1 passage mentions “acquisition temperature”; none mentions "
             "“exposure time”, so the 1 closest passage is read too"),
        )
        self.assertEqual(result.summary["terms_without_hits"],
                         ["exposure time"])
        self.assertEqual(result.summary["passages_read"], 2)
        self.assertIn(
            "Quick answer from the 2 passages that mention “acquisition "
            "temperature” or are closest to “exposure time”;", result.answer)

    def test_absent_terms_take_turns(self) -> None:
        """Two absent terms share one page, and each gets its best match."""

        texts = [f"Passage {number}." for number in range(1, 9)]
        texts[7] = "The laser power is 5 mW."
        question = "What are the laser power, dwell time and pixel size?"
        terms = ["laser power", "dwell time", "pixel size"]
        ranks = {"dwell time": (1, 2, 3, 4, 5), "pixel size": (6, 1, 7, 5, 4)}
        for page, expected in ((5, [1, 2, 3, 6, 7, 8]), (1, [1, 6, 8])):
            with self.subTest(page=page):
                read, context, _ = self._quick(texts, question, terms, ranks,
                                               page)
                self.assertEqual(read, expected)
                self.assertIn(
                    "none mentions “dwell time” or “pixel size”, so the "
                    f"{len(expected) - 1} closest passages are read too",
                    context.confirm.call_args.args[0].quick_note)

    def test_quick_answer_reads_the_best_of_many_matches(self) -> None:
        """Every passage names the bell, and only some of them are read."""

        texts = [f"Bell {number} rings. " + "It is of bronze. " * 200
                 for number in range(1, 9)]
        question = "Which bell is the loudest?"
        ranks = {question: (7, 2, 8, 1, 5, 3, 6, 4)}
        read, context, result = self._quick(
            texts, question, ["bell"], ranks, quick_passages=5)
        self.assertEqual(read, [1, 2, 5, 7, 8])
        plan = context.confirm.call_args.args[0]
        self.assertEqual(
            (plan.quick_label, plan.quick_items, plan.quick_note),
            ("Exact matches only", 5,
             "8 passages mention “bell”; the 5 best are read"))
        self.assertIn("Quick answer from the 5 best of 8 passages that "
                      "mention “bell”; ask again", result.answer)
        self.assertEqual(result.summary["passages_read"], 5)
        self.assertEqual(plan.items, 8)
        # The time is that of the passages that are read.
        _, every, _ = self._quick(texts, question, ["bell"], ranks)
        whole = every.confirm.call_args.args[0]
        self.assertEqual((whole.quick_items, whole.quick_note),
                         (8, "8 passages mention “bell”"))
        self.assertLess(plan.quick_seconds, whole.quick_seconds)

    def test_a_match_that_is_not_read_can_be_closest(self) -> None:
        """The limit is for matches; an absent term keeps its page."""

        texts = [f"Bell {number} rings." for number in range(1, 9)]
        question = "How loud is the bell, and what is its pitch?"
        read, context, result = self._quick(
            texts, question, ["bell", "pitch"],
            {question: range(1, 9), "pitch": (1, 7, 2, 3, 4, 5, 6, 8)},
            page=1, quick_passages=5)
        self.assertEqual(read, [1, 2, 3, 4, 5, 7])
        self.assertEqual(
            context.confirm.call_args.args[0].quick_note,
            "8 passages mention “bell”; the 5 best are read; none mentions "
            "“pitch”, so the 1 closest passage is read too")
        self.assertIn("Quick answer from the 6 best of 8 passages that "
                      "mention “bell” or are closest to “pitch”;",
                      result.answer)

    def test_document_names_are_not_absent_terms(self) -> None:
        """130 and 150 name files and linked evidence, not only content."""

        texts = ("The temperature was 22 C.", "Another passage.")
        question = ("What temperature do a.md and its linked supplementary "
                    "evidence report?")
        read, context, result = self._quick(
            texts, question,
            ["a.md", "temperature", "linked supplementary evidence"], {},
        )
        self.assertEqual(read, [1])
        context.rank.assert_called_once_with(question)
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.quick_label, "Exact matches only")
        self.assertNotIn("none mentions", plan.quick_note)
        self.assertNotIn("terms_without_hits", result.summary)
        # With an absent term, only terms that occur are said to occur.
        question = question.replace("temperature", "temperature and humidity")
        read, context, result = self._quick(
            texts, question,
            ["a.md", "temperature", "humidity",
             "linked supplementary evidence"], {"humidity": (2, 1)},
        )
        self.assertEqual(read, [1, 2])
        self.assertEqual(
            context.confirm.call_args.args[0].quick_note,
            "1 passage mentions “temperature”; none mentions “humidity”, "
            "so the 1 closest passage is read too")
        self.assertIn("2 passages that mention “temperature” or are closest "
                      "to “humidity”;", result.answer)

    def test_document_of_the_last_answer_gets_all_places(self) -> None:
        """If the model finds the answer in it, and half of them otherwise."""

        passages = [
            chunk(f"{name}{number}", f"Passage {number} of {name}",
                  path=f"{name}.md")
            for name in "ab" for number in (1, 2, 3)
        ]
        request = ToolRequest("Who paid for it?", "Who paid for it?", earlier=(
            EarlierTurn(
                1, "How many mice are there?", (Path("a.md"),),
                source_resolution=DocumentResolution("project").record()),))
        for reply, scope, read in (
            ("yes", "a.md (the file discussed in turn 1)", ("a", "a")),
            ("no", "All 2 indexed files, a.md first", ("a", "b")),
        ):
            with self.subTest(reply=reply):
                context = _quick_context(passages, [])
                context.ask_judge = Mock(return_value=reply)
                # Another question: are these few passages enough?
                context.ask_check = Mock(return_value="yes")
                tool.run(tool.FactSettings(), request, context)
                context.ask_judge.assert_called_once()
                context.ask_check.assert_called_once()
                plan = context.confirm.call_args.args[0]
                self.assertEqual(plan.scope, scope)
                prompt = context.write.call_args.args[1]
                self.assertEqual(tuple(re.findall(
                    r"Passage \d of (\w)", prompt)), read)

    def test_quick_plan_estimates_optional_extra_page(self) -> None:
        """Show a worst-case passage count before the user confirms."""

        passages = [
            chunk(str(i), f"Passage number {i}", path="paper.md")
            for i in range(5)
        ]
        context = _quick_context(passages, [])
        context.retrieval_count = 2
        context.ask_check = Mock(return_value="yes")
        tool.run(
            tool.FactSettings(), ToolRequest("Which?", "Which?"),
            context,
        )
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.quick_items, 4)
        self.assertIn("up to 4 passages", plan.quick_note)
        self.assertGreater(plan.quick_seconds, 0)
        context.ask_check.assert_called_once()

    def test_quick_search_zero_disables_check(self) -> None:
        """One extra page is a default, not a mandatory model call."""

        passages = [
            chunk(str(i), f"Passage number {i}", path="paper.md")
            for i in range(5)
        ]
        context = _quick_context(passages, [])
        context.ask_check = Mock(return_value="no")
        result = tool.run(
            tool.FactSettings(extra_searches=0),
            ToolRequest("Which?", "Which?"), context,
        )
        context.ask_check.assert_not_called()
        self.assertEqual(result.summary["extra_searches"], 0)
        self.assertEqual(context.confirm.call_args.args[0].quick_items, 2)

    def test_quick_answer_reads_further_when_not_enough(self) -> None:
        """Add the next-ranked passages when the router says no.

        """

        passages = [
            chunk("a", "Introduction to brain networks.", path="a.md"),
            chunk("b", "Graph measures and statistics.", path="a.md"),
            chunk("c", "Implemented in MATLAB with C++ parts.", path="a.md"),
        ]
        question = "Which languages are used?"
        context = _quick_context(passages, [])
        context.retrieval_count = 1
        context.ask_check = Mock(return_value="No.")

        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )

        prompt = context.write.call_args.args[1]
        self.assertIn("[1] Graph measures", prompt)
        self.assertIn("[2] Implemented in MATLAB", prompt)
        self.assertEqual(result.summary["extra_searches"], 1)
        check = context.ask_check.call_args.args[1]
        self.assertIn("not the whole documents", check)
        self.assertIn("[1] Implemented in MATLAB", check)
        self.assertNotIn("Graph measures", check)
        context.ask_router.assert_called_once()  # Only to name terms.


if __name__ == "__main__":
    unittest.main()
