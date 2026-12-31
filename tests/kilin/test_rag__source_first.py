"""Exercise source-first retrieval in RAG without loading real models.

Deterministic search fixtures verify the fourth ranking channel, scoping,
and original passage evidence while keeping hybrid retrieval independent.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from kilin import rag
from kilin.retrievals import build_lexical_index
from kilin.retrievals.evidence_budget import (
    COVERAGE_EXHAUSTIVE,
    EvidenceLimits,
)
from kilin.retrievals.code_graph import CodeGraph
from kilin.retrievals.source_cards.index import (
    SourceCardIndex,
    SourceCardVector,
    SourceCardVectorIndex,
)
from kilin.source_views import SourceScope
from tests.kilin import _rag_support as fixtures
from tests.kilin._rag_support import _answer_patches, _intent
from tests.kilin.retrievals._support import chunk
from tests.kilin._rag_support import _source_first_session as _session


def _limits(passages: int, *, sources: int | None = None) -> EvidenceLimits:
    """Return limits for a number of passages, as many sources by default."""
    return EvidenceLimits(sources or passages, 1, passages, 5000)


class TestSourceFirstRAG(unittest.TestCase):

    def test_card_discovers_source_outside_top_passages(self):
        session = _session()
        evidence = session._retrieve(
            "memory", source_limits=_limits(2), trace_turn_id="turn",
        )
        self.assertEqual(len(evidence), 2)
        self.assertEqual(evidence[0].path, Path("c.pdf"))
        self.assertEqual(evidence[0].text, "unrelated glucose")
        self.assertEqual(evidence[0].citation, 1)
        self.assertTrue(all(item.path.suffix == ".pdf" for item in evidence))
        session.embedding_session.embed_query.assert_called_once_with(
            "memory", trace_turn_id="turn"
        )

    def test_all_source_channels_are_ranked_without_extra_query(self):
        session = _session()
        with patch.object(
            rag, "lexical_search", wraps=rag.lexical_search
        ) as lexical, patch.object(
            rag, "hybrid_search", wraps=rag.hybrid_search
        ) as hybrid:
            session._retrieve("memory", source_limits=_limits(2))
        self.assertEqual(
            lexical.call_args.kwargs["count"], len(session.chunks)
        )
        # The best few passages, then all of them for the chosen sources.
        self.assertEqual(
            [call.kwargs["complete"] for call in hybrid.call_args_list],
            [False, True],
        )
        session.embedding_session.embed_query.assert_called_once()

    def test_registered_card_kind_does_not_change_generic_ranking(self):
        session = _session()
        record = session.source_card_vectors.records[0]
        session.source_card_vectors = SourceCardVectorIndex(
            "embed:test", (
                SourceCardVector(
                    record.path, "another_kind", record.card_sha256,
                    record.text_sha256, record.embeddings,
                ),
            )
        )
        evidence = session._retrieve("memory", source_limits=_limits(2))
        self.assertEqual(evidence[0].path, Path("c.pdf"))

    def test_without_cards_ordinary_source_rankings_still_work(self):
        session = _session(cards=False)
        evidence = session._retrieve("memory", source_limits=_limits(2))
        self.assertEqual(len(evidence), 2)
        self.assertNotIn(Path("c.pdf"), [item.path for item in evidence])
        session.embedding_session.embed_query.assert_called_once()

    def test_multiple_named_sources_restrict_evidence(self):
        session = _session()
        evidence = session._retrieve(
            "memory", source_limits=_limits(3), compare=True,
            scope=(Path("a.pdf"), Path("c.pdf")),
            scope_mode="restricted",
        )
        self.assertEqual(
            {item.path for item in evidence},
            {Path("a.pdf"), Path("c.pdf")},
        )
        self.assertEqual(len(evidence), 3)

    def test_single_named_source_is_primary(self):
        session = _session()
        evidence = session._retrieve(
            "memory", source_limits=_limits(3),
            scope=(Path("b.pdf"),),
            scope_mode="restricted",
        )
        self.assertEqual({item.path for item in evidence}, {Path("b.pdf")})

    def test_single_named_source_can_be_compared(self):
        session = _session()
        evidence = session._retrieve(
            "memory", source_limits=_limits(3), compare=True,
            scope=(Path("b.pdf"),),
            scope_mode="preferred",
        )
        self.assertEqual(evidence[0].path, Path("b.pdf"))
        self.assertGreater(len({item.path for item in evidence}), 1)

    def test_empty_source_selection_does_not_fall_back(self):
        session = _session()
        details = {"selected_sources": (), "initial_passage_limit_hit": False}
        with patch.object(session, "_source_passages",
                          return_value=([], details)):
            evidence = session._retrieve("memory", source_limits=_limits(2))
        self.assertEqual(evidence, ())
        session.embedding_session.embed_query.assert_called_once()

    def test_restricted_empty_scope_skips_all_search(self):
        for limits in (None, _limits(2)):
            with self.subTest(limits=limits):
                session = _session()
                self.assertEqual(session._retrieve(
                    "memory", 2, source_limits=limits,
                    scope_mode="restricted", scope=(),
                ), ())
                session.embedding_session.embed_query.assert_not_called()

    def test_source_count_is_bounded(self):
        session = _session()
        evidence = session._retrieve(
            "memory", source_limits=_limits(1, sources=12),
        )
        self.assertEqual(len(evidence), 1)

    def test_hybrid_retrieval_is_independent_of_source_first(self):
        session = _session()
        hybrid = session._retrieve("memory", 2)
        self.assertEqual([item.path for item in hybrid], [Path("a.pdf")] * 2)
        selected = session._retrieve("memory", source_limits=_limits(2))
        self.assertIn(Path("c.pdf"), [item.path for item in selected])

    def test_routing_dispatches_explicit_source_first_only(self):
        session = fixtures._session()
        intent = replace(
            _intent(), retrieval_strategy="source_first",
            max_sources=4, passages_per_source=2,
        )
        with _answer_patches(session, intent) as mocks:
            session.ask("What differs?", use_router=False)
        limits = mocks.retrieve.call_args.kwargs["source_limits"]
        self.assertEqual((limits.max_sources, limits.passages_per_source),
                         (4, 2))
        self.assertTrue(mocks.retrieve.call_args.kwargs["compare"])
        session = fixtures._session()
        with _answer_patches(session, _intent()) as mocks:
            session.ask("What differs?", use_router=False)
        self.assertIsNone(mocks.retrieve.call_args.kwargs["source_limits"])

    def test_source_rank_trace_records_four_channel_provenance(self):
        session = _session()
        session.trace = MagicMock()
        session.trace.include_content = False
        session._retrieve("memory", source_limits=_limits(2))
        events = [
            item for item in session.trace.emit.call_args_list
            if item.args[0] == "retrieval.sources.ranked"
        ]
        self.assertEqual(len(events), 1)
        data = events[0].kwargs["data"]
        self.assertEqual(data["selected_count"], 2)
        discovered = next(
            item for item in data["sources"]
            if item["path"] == Path("c.pdf")
        )
        self.assertIn(("cards", 1), discovered["channel_ranks"])
        self.assertTrue(discovered["chosen"])

    def test_unrelated_sources_are_left_out_of_a_comparison(self):
        session = fixtures._session()
        session.chunks = [
            chunk("a1", "memory capacity of brain networks", path="a.pdf"),
            chunk("a2", "memory capacity in aging brains", path="a.pdf"),
            chunk("b1", "memory capacity of brain graphs", path="b.pdf"),
            chunk("b2", "memory capacity and cognition", path="b.pdf"),
            chunk("c1", "plant stress and raman spectra", path="c.pdf"),
            chunk("d1", "genomic results for psychiatry", path="d.pdf"),
        ]
        session.indexes = SimpleNamespace(
            semantic=rag.SemanticIndex(
                tuple(session.chunks),
                ((1.0, 0.0), (0.95, 0.05), (0.9, 0.1), (0.85, 0.15),
                 (0.1, 0.9), (0.0, 1.0)),
            ),
            lexical=build_lexical_index(session.chunks),
            code_graph=CodeGraph((), ()),
        )
        session.embedding_session = Mock()
        session.embedding_session.embed_query.return_value = [1.0, 0.0]
        details = {}
        evidence = session._retrieve(
            "memory capacity", source_limits=_limits(4, sources=8),
            compare=True, source_report=details,
        )
        self.assertEqual(
            {item.path for item in evidence}, {Path("a.pdf"), Path("b.pdf")}
        )
        self.assertEqual(
            set(details["unrelated_sources"]), {Path("c.pdf"), Path("d.pdf")}
        )
        # A count of papers keeps at least that many.
        evidence = session._retrieve(
            "Review the four articles on memory capacity",
            source_limits=_limits(4, sources=8), compare=True,
        )
        self.assertEqual(len({item.path for item in evidence}), 4)
        # Asking about every source keeps them all.
        budget = EvidenceLimits(8, 1, 8, 5000, coverage=COVERAGE_EXHAUSTIVE)
        evidence = session._retrieve("memory capacity", source_limits=budget)
        self.assertEqual(len({item.path for item in evidence}), 4)

    def test_card_metadata_for_described_documents(self):
        session = fixtures._session()
        session.chunks = [chunk("a", path="a.pdf"), chunk("b", path="b.pdf")]
        metadata = (("title", "BRAPH: graph software"), ("year", "2017"))
        session.source_cards = SimpleNamespace(records=(
            *(SimpleNamespace(result=SimpleNamespace(
                status="valid", path=Path(path), card=SimpleNamespace(
                    path=Path(path), metadata=metadata)))
              for path in ("a.pdf", "b.pdf")),
            SimpleNamespace(result=SimpleNamespace(
                status="failed", path=Path("a.pdf"), card=None)),
        ))
        # Only documents that the operation can choose are described.
        view = session.source_view(
            scope=SourceScope("restricted", (Path("a.pdf"),)))
        self.assertEqual(
            session._card_metadata(view=view),
            {Path("a.pdf"): dict(metadata)},
        )
        session.source_cards = SourceCardIndex(())
        self.assertEqual(session._card_metadata(view=view), {})

    def test_what_a_source_is_that_is_no_paper(self):
        session = fixtures._session()
        session.chunks = [chunk("a", path="a.pdf"), chunk("b", path="b.pdf")]
        paper = SimpleNamespace(
            path=Path("a.pdf"), metadata=(("title", "Snow on old roofs"),))
        no_paper = "The excerpts are from a letter, not a paper."

        def result(status, name, card=None):
            return SimpleNamespace(result=SimpleNamespace(
                status=status, path=Path(name), card=card, reason=no_paper))

        letter = result("not_applicable", "b.pdf")
        for records, expected in (
                ([letter], {Path("b.pdf"): {"no_paper": no_paper}}),
                # Only sources that the operation can choose.
                ([result("not_applicable", "c.pdf")], {}),
                ([result("failed", "b.pdf")], {}),
                # Several kinds of cards: one is enough for a paper.
                ([result("not_applicable", "a.pdf"),
                  result("valid", "a.pdf", paper)],
                 {Path("a.pdf"): {"title": "Snow on old roofs"}}),
                ([result("valid", "a.pdf", paper),
                  result("not_applicable", "a.pdf")],
                 {Path("a.pdf"): {"title": "Snow on old roofs"}})):
            with self.subTest(records=records):
                session.source_cards = SimpleNamespace(records=records)
                self.assertEqual(
                    session._card_metadata(view=session.source_view()),
                    expected)

    def test_card_fields_for_tools(self):
        session = fixtures._session()
        statement = SimpleNamespace
        paper = SimpleNamespace(
            path=Path("a.pdf"),
            metadata=(("title", "BRAPH: graph software"), ("year", "2017")),
            statements=(
                statement(field="aim", text="Analyse brain networks."),
                statement(field="findings", text="Graph measures differ."),
                statement(field="findings", text="Hubs are stable."),
            ),
        )
        other = SimpleNamespace(
            path=Path("a.pdf"),
            metadata=(("title", "Another title"), ("venue", "PLoS One")),
            statements=(),
        )
        session.source_cards = SimpleNamespace(records=(
            SimpleNamespace(result=SimpleNamespace(card=paper)),
            SimpleNamespace(result=SimpleNamespace(card=other)),
            SimpleNamespace(result=SimpleNamespace(card=None)),
        ))
        self.assertEqual(
            session._card_fields(Path("a.pdf")),
            {
                # The first card's value wins; later cards add fields.
                "title": "BRAPH: graph software",
                "year": "2017",
                "aim": "Analyse brain networks.",
                "findings": "Graph measures differ. Hubs are stable.",
                "venue": "PLoS One",
            },
        )
        self.assertIsNone(session._card_fields(Path("b.pdf")))
        session.source_cards = SourceCardIndex(())
        self.assertIsNone(session._card_fields(Path("a.pdf")))


if __name__ == "__main__":
    unittest.main()
