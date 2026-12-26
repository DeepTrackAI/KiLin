"""Test the opt-in bounded retrieval service with deterministic indexes.

The shared service must return original chunks, preserve the selected
source ranking, enforce independent tool budgets, and avoid extra query
embeddings or model calls when cards are absent.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.retrievals.evidence_budget import EvidenceLimits
from kilin.retrievals.requests import RetrievalRequest
from kilin.retrievals.source_cards.index import (
    SourceCardVector,
    SourceCardVectorIndex,
)
from tests.kilin._rag_support import (
    _accepted_sources, _source_first_session as _session,
)


class TestToolRetrieval(unittest.TestCase):

    def test_card_discovers_source_and_preserves_original_chunk(self):
        session = _session()
        request = RetrievalRequest(
            "memory", EvidenceLimits(2, 1, 2, 1000),
            card_kinds=("scientific_paper",),
        )
        result = session._retrieve_for_tool(request, "turn")
        self.assertEqual(result.sources[0], Path("c.pdf"))
        self.assertEqual(result.passages[0], session.chunks[4])
        self.assertEqual(result.passages[0].identifier, "c1")
        self.assertEqual(result.coverage["mode"], "bounded")
        session.embedding_session.embed_query.assert_called_once_with(
            "memory", trace_turn_id="turn"
        )

    def test_missing_cards_still_use_semantic_and_lexical(self):
        session = _session(cards=False)
        result = session._retrieve_for_tool(RetrievalRequest(
            "memory", EvidenceLimits(2, 1, 2, 1000),
        ))
        self.assertEqual(len(result.passages), 2)
        self.assertNotIn(Path("c.pdf"), result.sources)
        session.embedding_session.embed_query.assert_called_once()

    def test_exhaustive_coverage_and_final_limits(self):
        session = _session()
        request = RetrievalRequest(
            "memory", EvidenceLimits(1, 1, 1, 120, "exhaustive"),
        )
        result = session._retrieve_for_tool(request)
        self.assertLessEqual(len(result.passages), 1)
        self.assertLessEqual(result.coverage["estimated_evidence_tokens"],
                             120)
        self.assertFalse(result.coverage["complete"])
        self.assertIn("sources", result.coverage["limits_hit"])
        self.assertIn("a.pdf", result.coverage["missing_sources"])

    def test_explicit_scope_limits_final_evidence(self):
        session = _session()
        request = RetrievalRequest(
            "memory", EvidenceLimits(3, 1, 3, 1000),
            scope=(Path("a.pdf"), Path("b.pdf")),
        )
        result = session._retrieve_for_tool(request)
        self.assertTrue(result.passages)
        self.assertTrue(all(
            chunk.path in request.scope for chunk in result.passages
        ))

    def test_restricted_empty_does_not_embed_or_widen(self):
        for strategy in ("hybrid", "source_first"):
            with self.subTest(strategy=strategy):
                session = _session()
                result = session._retrieve_for_tool(RetrievalRequest(
                    "memory", EvidenceLimits(2, 1, 2, 1000, "exhaustive"),
                    strategy=strategy, scope=(),
                ))
                self.assertEqual(result.sources, ())
                self.assertEqual(result.passages, ())
                self.assertEqual(result.coverage["requested_sources"], 0)
                self.assertEqual(result.coverage["scope_mode"], "restricted")
                self.assertEqual(result.coverage["scope_operands"], [])
                session.embedding_session.embed_query.assert_not_called()

    def test_unknown_and_stale_scope_never_embed(self):
        session = _session()
        for path in (Path("absent.pdf"), Path("A.pdf")):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "unselected"):
                    session._retrieve_for_tool(RetrievalRequest(
                        "memory", EvidenceLimits(2, 1, 2, 1000),
                        scope=(path,),
                    ))
        session._current_index_source_state = {"files": {}}
        with self.assertRaisesRegex(ValueError, "unselected"):
            session._retrieve_for_tool(RetrievalRequest(
                "memory", EvidenceLimits(2, 1, 2, 1000),
                scope=(Path("a.pdf"),),
            ))
        session.embedding_session.embed_query.assert_not_called()

    def test_case_insensitive_path_equality_does_not_authorize_alias(self):
        # Exercise Windows-style equality even on a case-sensitive host.
        class FoldedPath(type(Path())):
            def __eq__(self, other):
                return (isinstance(other, FoldedPath)
                        and self.as_posix().casefold()
                        == other.as_posix().casefold())

            def __hash__(self):
                return hash(self.as_posix().casefold())

        original, alias = FoldedPath("a.pdf"), FoldedPath("A.pdf")
        self.assertEqual(original, alias)
        session = _session()
        session._source_operation_state = lambda: _accepted_sources(
            {original: True})
        with self.assertRaisesRegex(ValueError, "unselected"):
            session._retrieve_for_tool(RetrievalRequest(
                "memory", EvidenceLimits(2, 1, 2, 1000), scope=(alias,),
            ))
        session.embedding_session.embed_query.assert_not_called()

    def test_restricted_comparison_does_not_expand_to_other_sources(self):
        session = _session()
        result = session._retrieve_for_tool(RetrievalRequest(
            "memory", EvidenceLimits(3, 1, 3, 1000),
            scope=(Path("a.pdf"),), scope_mode="restricted", compare=True,
        ))
        self.assertEqual(result.sources, (Path("a.pdf"),))
        self.assertTrue(result.passages)
        self.assertTrue(all(item.path == Path("a.pdf")
                            for item in result.passages))

    def test_multiple_preferred_operands_precede_other_candidates(self):
        for strategy in ("source_first", "hybrid"):
            with self.subTest(strategy=strategy):
                session = _session()
                result = session._retrieve_for_tool(RetrievalRequest(
                    "memory", EvidenceLimits(2, 1, 2, 1000),
                    scope=(Path("b.pdf"), Path("c.pdf")),
                    scope_mode="preferred", strategy=strategy,
                ))
                self.assertTrue(result.passages)
                self.assertIn(result.passages[0].path,
                              (Path("b.pdf"), Path("c.pdf")))
                session.embedding_session.embed_query.assert_called_once()

    def test_unknown_kind_rejected_without_query(self):
        session = _session()
        request = RetrievalRequest(
            "memory", EvidenceLimits(2, 1, 2, 1000),
            card_kinds=("unregistered_kind",),
        )
        with self.assertRaisesRegex(ValueError, "Unknown source-card kind"):
            session._retrieve_for_tool(request)
        session.embedding_session.embed_query.assert_not_called()

    def test_nonmatching_card_kind_is_not_used(self):
        session = _session()
        original = session.source_card_vectors.records[0]
        session.source_card_vectors = SourceCardVectorIndex(
            "embed:test", (SourceCardVector(
                original.path, "another_kind", original.card_sha256,
                original.text_sha256, original.embeddings,
            ),),
        )
        result = session._retrieve_for_tool(RetrievalRequest(
            "memory", EvidenceLimits(2, 1, 2, 1000),
            card_kinds=("scientific_paper",),
        ))
        self.assertNotIn(Path("c.pdf"), result.sources)

    def test_invalid_request_never_runs_search(self):
        session = _session()
        with self.assertRaises(TypeError):
            session._retrieve_for_tool("memory")
        session.embedding_session.embed_query.assert_not_called()


if __name__ == "__main__":
    unittest.main()
