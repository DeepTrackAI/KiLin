"""Enforce a live semantic view throughout the existing retrieval modes.

Use real workspaces and accepted metadata with deterministic in-memory
physical indexes. Models are replaced, not ranking or source resolution.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import kilin
from kilin import rag
from kilin.answering import RouteDecision
from kilin.repository import build_repository_manifest
from kilin.retrievals import build_lexical_index
from kilin.retrievals._scope import scoped_indexes
from kilin.retrievals.code_graph import CodeEntity, CodeGraph, CodeRelation
from kilin.retrievals.source_cards.index import (
    SourceCardVector, SourceCardVectorIndex,
)
from kilin.retrievals.evidence_budget import EvidenceLimits
from kilin.source_views import SourcePolicy, SourceScope, SourceViewConflict
from kilin.tools import EarlierTurn, RetrievalRequest, ToolRequest
from tests.kilin._rag_support import _intent, _session, _turn, _type_config
from tests.kilin.retrievals._support import chunk


class TestLiveSourceScope(unittest.TestCase):

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.project = kilin.initialize_project(
            Path(directory.name) / "workspace", "reviewing",
        )
        self.a = Path("manuscript.md")
        self.b = Path("unrelated.md")
        self.si = Path("supplement.md")
        self.bib = Path("refs.bib")
        self.empty = Path("empty.md")
        self.texts = {
            self.a: "experiment description",
            self.b: "memory memory experiment private distractor",
            self.si: "memory measurements",
            self.bib: "memory bibliography entry",
            self.empty: "unextractable document",
        }
        for path, text in self.texts.items():
            (self.project.source / path).write_text(text, encoding="utf-8")
        self.edit(
            kilin.RoleEdit(self.a.as_posix(), "primary"),
            kilin.RoleEdit(self.b.as_posix(), "reference"),
            kilin.RoleEdit(self.si.as_posix(), "supplementary"),
            kilin.RoleEdit(self.bib.as_posix(), "bibliography"),
            kilin.RoleEdit(self.empty.as_posix(), "primary"),
            kilin.RelationEdit(self.si.as_posix(), self.a.as_posix(),
                               "supplement_to"),
            kilin.RelationEdit(self.bib.as_posix(), self.a.as_posix(),
                               "bibliography_for"),
        )
        self.session = _session(self.project.root)
        self.session.project = self.project
        self.session.chunks = [
            chunk("a", self.texts[self.a], path=self.a.as_posix(),
                  kind="markdown_text"),
            chunk("b", self.texts[self.b], path=self.b.as_posix(),
                  kind="markdown_text"),
            chunk("si", self.texts[self.si], path=self.si.as_posix(),
                  kind="markdown_text"),
            chunk("bib", self.texts[self.bib], path=self.bib.as_posix(),
                  kind="text_file"),
        ]
        self.session.indexes = SimpleNamespace(
            fingerprint="test-index",
            semantic=rag.SemanticIndex(tuple(self.session.chunks), (
                (0.1, 0.9), (1.0, 0.0), (0.8, 0.2), (1.0, 0.0),
            )),
            lexical=build_lexical_index(self.session.chunks),
            code_graph=CodeGraph((), ()),
        )
        self.session.embedding_session.embed_query.return_value = [1.0, 0.0]
        self.session.source_card_vectors = SourceCardVectorIndex(
            "test-model", tuple(SourceCardVector(
                path, "scientific_paper", "a" * 64, "b" * 64,
                ((1.0, 0.0),),
            ) for path in (self.b, self.si, self.bib, self.empty)),
        )
        self.session._prepared_index_metadata = {"test": "configuration"}
        self.session._prepared_source_root = self.project.source.resolve()
        self.refresh_state()
        self.policy = SourcePolicy(
            related_evidence=("supplement_to",),
            related_lookup=("bibliography_for",),
        )

    def edit(self, *edits):
        return kilin.apply_source_manifest(
            self.project, kilin.preview_source_manifest(self.project, edits),
        )

    def refresh_state(self):
        self.session._current_index_source_state = build_repository_manifest({
            "repository": str(self.project.source), "complete": True,
            "selected_files": [p.as_posix() for p in self.texts],
        })

    def view(self, *paths, policy=None, mode="restricted"):
        return self.session.source_view(
            self.policy if policy is None else policy,
            SourceScope(mode, paths),
        )

    def retrieve(self, view, strategy="source_first", count=2):
        return self.session._retrieve_for_tool(RetrievalRequest(
            "memory", EvidenceLimits(count, 1, count, 2000, "exhaustive"),
            strategy=strategy, view=view,
        ))

    def test_restrict_before_channels_and_source_limits(self):
        for strategy in ("hybrid", "source_first"):
            with self.subTest(strategy=strategy):
                view = self.view(self.a)
                with (
                    patch.object(rag, "semantic_search",
                                 wraps=rag.semantic_search) as semantic,
                    patch.object(rag, "lexical_search",
                                 wraps=rag.lexical_search) as lexical,
                    patch.object(rag, "search_source_cards",
                                 wraps=rag.search_source_cards) as cards,
                ):
                    result = self.retrieve(view, strategy)
                for search in (semantic, lexical):
                    self.assertEqual({item.path for item in
                                      search.call_args.args[0].chunks},
                                     {self.a, self.si})
                self.assertTrue(result.passages)
                self.assertEqual({item.path for item in result.passages},
                                 {self.a, self.si})
                self.assertEqual(result.view, view)
                self.assertEqual(result.coverage["requested_sources"], 2)
                self.assertNotIn(self.bib, result.sources)
                # All cached cards here are ineligible (a supplement,
                # bibliography, unrelated paper, or unindexed anchor).
                cards.assert_not_called()
        self.assertEqual(self.session.embedding_session.embed_query.call_count,
                         2)

    def test_excluded_cards_are_not_scored(self):
        from kilin.retrievals.source_cards import index

        vector_index = self.session.source_card_vectors
        self.session.source_card_vectors = replace(vector_index, records=(
            *vector_index.records,
            SourceCardVector(self.a, "scientific_paper", "a" * 64,
                             "b" * 64, ((0.1, 0.9),)),
        ))
        with patch.object(index, "_cosine", wraps=index._cosine) as cosine:
            result = self.retrieve(self.view(self.a))
        cosine.assert_called_once()
        self.assertIn(self.a, result.sources)
        self.assertNotIn(self.b, result.sources)

    def test_graph_ranking_and_expansion_receive_only_allowed_entities(self):
        session = self.session
        names = ("main.target", "other.distractor", "extra.measure")
        chunks = [replace(item, kind="python_function", symbol=name)
                  for item, name in zip(session.chunks[:3], names)]
        chunks.append(session.chunks[3])
        session.chunks = chunks
        session.indexes.semantic = replace(session.indexes.semantic,
                                           chunks=tuple(chunks))
        session.indexes.lexical = build_lexical_index(chunks)
        session.indexes.code_graph = CodeGraph(tuple(
            CodeEntity(name, "python_function", item.path)
            for name, item in zip(names, chunks[:3])
        ), (CodeRelation(names[0], "calls", names[1]),
            CodeRelation(names[1], "calls", names[2])))
        view = self.view(self.a)
        with (
            patch.object(rag, "code_search", wraps=rag.code_search) as code,
            patch.object(rag, "expand_retrieval_context",
                         wraps=rag.expand_retrieval_context) as expand,
        ):
            result = session._retrieve_for_tool(RetrievalRequest(
                "Explain target()", EvidenceLimits(2, 1, 2, 2000),
                strategy="hybrid", view=view,
            ))
        code.assert_called_once()
        expand.assert_called_once()
        graph, ranked_chunks = code.call_args.args[:2]
        self.assertEqual({item.path for item in graph.entities},
                         {self.a, self.si})
        self.assertEqual(graph.relations, ())
        self.assertEqual({item.path for item in ranked_chunks},
                         {self.a, self.si})
        self.assertEqual(expand.call_args.args[2], graph)
        self.assertNotIn(self.b, result.sources)
        session.embedding_session.embed_query.assert_called_once()

    def test_physical_tool_scope_before_truncation(self):
        for strategy in ("source_first", "hybrid"):
            with self.subTest(strategy=strategy):
                result = self.session._retrieve_for_tool(RetrievalRequest(
                    "memory", EvidenceLimits(1, 1, 1, 1000),
                    strategy=strategy, scope=(self.a,),
                ))
                self.assertEqual(tuple(item.path for item in result.passages),
                                 (self.a,))

    def test_lookup_can_rank_bibliography_but_not_unrelated_papers(self):
        view = self.view(self.a, policy=replace(self.policy, purpose="lookup"))
        result = self.retrieve(view)
        self.assertEqual({item.path for item in result.passages},
                         {self.a, self.bib})
        self.assertNotIn(self.si, result.sources)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self.session._retrieve_for_tool(RetrievalRequest(
                "memory", EvidenceLimits(2, 1, 2, 2000),
                view=view, include_bibliographies=False,
            ))

    def test_preferred_comparison_keeps_other_eligible_candidates(self):
        result = self.retrieve(self.view(self.a, mode="preferred"))
        self.assertEqual(result.sources[0], self.a)
        self.assertTrue(result.passages)
        self.assertIn(self.b, result.view.candidates)
        self.assertNotIn(self.bib, result.sources)

    def test_empty_and_unindexed_restrictions_never_embed(self):
        for path in ((), (self.empty,)):
            result = self.retrieve(self.view(*path))
            self.assertEqual(result.passages, ())
            self.assertEqual(result.coverage["requested_sources"], len(path))
            if path:
                self.assertIn("empty.md", result.coverage["missing_sources"])
        self.session.embedding_session.embed_query.assert_not_called()

    def test_stale_and_forged_view_fail_before_query(self):
        view = self.view(self.a)
        forged_group = replace(view.groups[0], evidence=(self.a, self.b))
        forged = replace(view, groups=(forged_group,))
        with self.assertRaises(SourceViewConflict):
            self.retrieve(forged)
        self.edit(kilin.RoleEdit(self.a.as_posix(), "reference"))
        with self.assertRaises(SourceViewConflict):
            self.retrieve(view)
        view = self.view(self.a)
        self.session.indexes.fingerprint = "new-index"
        with self.assertRaises(SourceViewConflict):
            self.retrieve(view)
        self.session.embedding_session.embed_query.assert_not_called()

    def test_index_generation_changed_during_query_rejected(self):
        view = self.view(self.a)

        def embed(*args, **kwargs):
            self.session.indexes.fingerprint = "new-index"
            return [1.0, 0.0]

        self.session.embedding_session.embed_query.side_effect = embed
        with self.assertRaisesRegex(SourceViewConflict, "generation changed"):
            self.retrieve(view)

    def test_document_selection_only_uses_targets(self):
        view = self.view(self.a)
        selection = self.session._read_document("memory", 1000, view=view)
        self.assertEqual(selection.path, self.a)
        self.assertEqual(tuple(item.path for item in selection.chunks),
                         (self.a,))
        self.assertIsNone(self.session._read_document(
            "memory", 1000, view=self.view(self.empty),
        ))
        selection = self.session._read_document(
            "memory", 1000, view=self.view(self.bib,
                                          policy=SourcePolicy("lookup")),
        )
        self.assertEqual(selection.path, self.bib)

    def test_named_document_not_preferred_by_passage_quota(self):
        intent = replace(_intent(), retrieval_strategy="source_first",
                         related_evidence=("supplement_to",),
                         related_lookup=("bibliography_for",),
                         passages_per_source=4)
        request = ToolRequest("Explain manuscript.md", "memory")
        view = self.session._ordinary_source_view(request, intent)
        self.assertEqual(view.operation.scope.mode, "restricted")
        self.assertEqual(set(view.evidence), {self.a, self.si})
        view = self.session._ordinary_source_view(
            ToolRequest("Compare manuscript.md with others", "memory"),
            intent, compare=True,
        )
        self.assertEqual(view.operation.scope.mode, "preferred")
        self.assertIn(self.b, view.candidates)
        # Explicitly naming a supplement is a physical lookup, not an
        # independent-document candidate.
        view = self.session._ordinary_source_view(
            ToolRequest("Read supplement.md", "memory"), intent,
        )
        self.assertEqual(view.operation.policy.purpose, "lookup")
        self.assertEqual(view.lookup, (self.si,))

    def test_explicit_lookup_operand_precedes_earlier_paper(self):
        view = self.session._ordinary_source_view(
            ToolRequest("Find refs.bib entries about this paper", "memory",
                        earlier=(EarlierTurn(1, "Read manuscript.md",
                                             (self.a,)),)),
            _intent(),
        )
        self.assertEqual(view.operation.scope.paths, (self.bib,))
        self.assertEqual(view.operation.policy.purpose, "lookup")
        self.assertEqual(view.lookup, (self.bib,))

    def test_raw_view_cannot_rank_passages(self):
        with self.assertRaisesRegex(ValueError, "Raw-file"):
            self.retrieve(self.view(self.a, policy=SourcePolicy("raw")))
        self.session.embedding_session.embed_query.assert_not_called()

    def test_removed_known_target_never_becomes_project_search(self):
        (self.project.source / self.a).unlink()
        self.session.chunks = self.session.chunks[1:]
        self.session._current_index_source_state["files"].pop(
            self.a.as_posix()
        )
        with self.assertRaisesRegex(SourceViewConflict, "no longer selected"):
            self.session._ordinary_source_view(
                ToolRequest("Read manuscript.md", "memory"), _intent(),
            )
        with self.assertRaisesRegex(SourceViewConflict, "no longer selected"):
            self.session._ordinary_source_view(
                ToolRequest("What are its limitations?", "memory", earlier=(
                    EarlierTurn(1, "Read manuscript.md", (self.a,)),
                )), _intent(),
            )

    def earlier_turn(self):
        evidence = tuple(rag.Evidence(
            n, c.path, c.start_line, c.end_line, c.symbol, c.text, c.cell,
        ) for n, c in enumerate(self.session.chunks, 1))
        return _turn(evidence=evidence, parameters={
            "evidence_source_sha256": {
                path: item["sha256"] for path, item in
                self.session._current_index_source_state["files"].items()
            },
        })

    def test_current_reuse_checks_view_digest_and_original_chunk(self):
        prior = self.earlier_turn()
        view = self.view(self.a)
        result, = self.session._current_evidence_turns((prior,), view)
        self.assertEqual({item.path for item in result.evidence},
                         {self.a, self.si})
        self.assertEqual(len(prior.evidence), 4)
        (self.project.source / self.si).write_text("changed contents")
        result, = self.session._current_evidence_turns((prior,), view)
        self.assertEqual(tuple(item.path for item in result.evidence),
                         (self.a,))
        unknown, = self.session._current_evidence_turns(
            (replace(prior, parameters={}),), view,
        )
        self.assertEqual(unknown.evidence, ())
        bad = replace(prior, evidence=(replace(prior.evidence[0],
                                               text="incorrect"),))
        result, = self.session._current_evidence_turns((bad,), view)
        self.assertEqual(result.evidence, ())

    def test_answer_search_reuse_and_related_turns_use_same_view(self):
        session = self.session
        prior = self.earlier_turn()
        session.turns = [prior]
        intent = replace(_intent(related=True),
                         related_evidence=("supplement_to",))
        config = _type_config(intent)
        config.retrieval_instruction = "Retrieve evidence"
        decision = RouteDecision(intent.intent_id, False,
                                 related_turn_ids=(1,))
        with (
            patch.object(session, "_behavior_config",
                         return_value=config),
            patch.object(session, "_route", return_value=decision),
            patch.object(session, "_save_conversation", side_effect=lambda
                         pending_turn, **options: session.turns.append(
                             pending_turn)),
        ):
            session.ask("Explain manuscript.md", use_router=False)
            self.assertEqual(
                {item.path for item in session.turns[-1].evidence},
                {self.a, self.si},
            )
            self.assertEqual(set(session.turns[-1].parameters[
                "evidence_source_sha256"]), {"manuscript.md", "supplement.md"})
            self.assertEqual(len(prior.evidence), 4)
            session.embedding_session.embed_query.reset_mock()
            session.ask("Explain manuscript.md", reuse_evidence=True,
                        use_router=False)
            self.assertEqual(
                {item.path for item in session.turns[-1].evidence},
                {self.a, self.si},
            )
            session.embedding_session.embed_query.assert_not_called()

    def test_graph_projection_removes_disallowed_seeds_and_bridges(self):
        paths = [Path("a.py"), Path("b.py"), Path("c.py")]
        chunks = [chunk(str(i), "def target(): pass", path=str(path),
                        symbol=f"{name}.target")
                  for i, (name, path) in enumerate(zip("abc", paths))]
        graph = CodeGraph(tuple(CodeEntity(
            f"{name}.target", "python_function", path,
        ) for name, path in zip("abc", paths)), (
            CodeRelation("a.target", "calls", "b.target"),
            CodeRelation("b.target", "calls", "c.target"),
        ))
        scoped = scoped_indexes(chunks, rag.SemanticIndex(
            tuple(chunks), ((1.0, 0.0),) * 3,
        ), build_lexical_index(chunks), graph,
            frozenset((paths[0], paths[2])))
        self.assertEqual({item.path for item in scoped.code_graph.entities},
                         {paths[0], paths[2]})
        self.assertEqual(scoped.code_graph.relations, ())
        self.assertEqual({item.path for item in scoped.chunks},
                         {paths[0], paths[2]})


if __name__ == "__main__":
    unittest.main()
