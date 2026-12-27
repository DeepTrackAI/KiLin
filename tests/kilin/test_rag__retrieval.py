"""Test the search of a session, and the reading of one document.

Embeddings are deterministic and the search channels are simulated.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
from kilin import rag
from kilin.retrievals import DocumentSelection
from kilin.retrievals.code_graph import CodeGraph
from kilin.retrievals.context_expansion import ContextExpansionPlan
from tests.kilin.retrievals._support import (
    chunk,
    graph,
    ranked,
)

from tests.kilin._rag_support import (
    _search_patches,
    _session,
)


class TestRAGRetrieval(unittest.TestCase):
    """Exercise RAG search coordination without loading embedding models."""

    def test_retrieval_uses_formatted_semantic_and_raw_lexical_query(
        self,
    ) -> None:
        """Keep embedding-query formatting separate from lexical search."""
        session = _session()
        session.chunks = [chunk("indexed")]
        session._format_query = Mock(return_value="formatted question")
        with _search_patches() as mocks:
            self.assertEqual(
                session._retrieve(
                    "question", 8, scope_mode="project",
                ), (),
            )
        mocks["semantic_search"].assert_called_once_with(
            session.indexes.semantic,
            "formatted question",
            session.embedding_session,
            count=8,
            trace_turn_id=None,
            query_vector=session.embedding_session.embed_query.return_value,
        )
        session.embedding_session.embed_query.assert_called_once_with(
            "formatted question", trace_turn_id=None
        )
        mocks["lexical_search"].assert_called_once_with(
            session.indexes.lexical, "question", count=8
        )
        mocks["code_search"].assert_not_called()
        mocks["hybrid_search"].assert_called_once_with(
            semantic=[], lexical=[], code=[], count=8, complete=False
        )
        session._format_query.assert_called_once_with("question")

    def test_retrieval_widening_reuses_one_query_embedding(self) -> None:
        """Request-local cache avoids embedding the same text twice."""

        session = _session()
        session.chunks = [chunk("indexed")]
        session.embedding_session.embed_query.return_value = [1.0, 0.0]
        vectors = {}
        with _search_patches() as mocks:
            session._retrieve(
                "question", 2, _query_vectors=vectors, scope_mode="project",
            )
            session._retrieve(
                "question", 4, _query_vectors=vectors, scope_mode="project",
            )
        session.embedding_session.embed_query.assert_called_once_with(
            "question", trace_turn_id=None
        )
        self.assertEqual(mocks["semantic_search"].call_count, 2)
        for call in mocks["semantic_search"].call_args_list:
            self.assertEqual(call.kwargs["query_vector"], [1.0, 0.0])
        self.assertEqual(vectors, {"question": [1.0, 0.0]})

    def test_retrieval_reports_all_search_stages(self) -> None:
        """Report the expected retrieval stages in execution order."""
        session = _session()
        session.chunks = [chunk("indexed")]
        messages = []
        with _search_patches() as mocks:
            session._retrieve(
                "question", status_callback=messages.append,
                scope_mode="project",
            )
        self.assertIn("Running lexical search", messages)
        self.assertIn("Combining and ranking search results", messages)
        self.assertIn("Expanding related context", messages)
        self.assertLess(
            messages.index("Running lexical search"),
            messages.index("Combining and ranking search results"),
        )
        self.assertEqual(mocks["semantic_search"].call_args.kwargs["count"],
                         5)
        self.assertEqual(messages[0], "Formatting the search query")

    def test_code_graph_search_is_conditional_on_entities(self) -> None:
        """Use code-graph retrieval only when entities are available."""
        session = _session()
        session.indexes.code_graph = graph("module.func")
        session.chunks = [chunk("a", "def func(): pass")]
        with _search_patches() as mocks:
            mocks["code_search"].return_value = [
                ranked(session.chunks[0])
            ]
            session._retrieve(
                "func", trace_turn_id="turn-1", scope_mode="project",
            )
        mocks["code_search"].assert_called_once_with(
            session.indexes.code_graph, session.chunks, "func", count=5
        )
        self.assertEqual(len(mocks["hybrid_search"].call_args.kwargs["code"]),
                         1)

    def test_retrieval_renumbers_expanded_chunks_and_keeps_cells(self) -> None:
        """Renumber evidence while retaining notebook cell locations."""
        session = _session()
        first = chunk("a", "first", path="a.py", start=3)
        second = replace(chunk("b", "second", path="b.ipynb"), cell=2)
        session.chunks = [chunk("indexed"), first, second]
        with _search_patches() as mocks:
            mocks["expand_retrieval_context"].return_value = [
                first, second
            ]
            evidence = session._retrieve("question", scope_mode="project")
        self.assertEqual([item.citation for item in evidence], [1, 2])
        self.assertEqual([item.path for item in evidence],
                         [Path("a.py"), Path("b.ipynb")])
        self.assertEqual(evidence[1].cell, 2)
        self.assertEqual(evidence[0].text, "first")
        self.assertEqual(
            mocks["expand_retrieval_context"].call_args.args[1],
            session.chunks,
        )

    def test_source_code_preference_ranks_documentation_later(self) -> None:
        """Documentation follows source code only when the intent asks."""
        session = _session()
        session.chunks = [chunk("indexed")]
        tutorial = ranked(
            chunk("t", path="tutorials/a.ipynb", kind="notebook_markdown")
        )
        guide = ranked(chunk("g", path="docs/a.md", kind="markdown_section"))
        test = ranked(chunk("x", path="tests/test_a.py"))
        source = ranked(chunk("s", path="pkg/a.py"))
        # Preferring source code keeps SOURCE_SEARCH_RESULTS fused results.
        for prefer, expected in (
            (True, [source, tutorial, guide, test]),
            (False, [tutorial, guide]),
        ):
            with self.subTest(prefer=prefer), _search_patches() as mocks:
                mocks["hybrid_search"].return_value = [
                    tutorial, guide, test, source
                ]
                session._retrieve(
                    "question", 2, prefer_source_code=prefer,
                    scope_mode="project",
                )
                self.assertEqual(
                    mocks["expand_retrieval_context"].call_args.args[0],
                    expected,
                )
        with _search_patches() as mocks:
            mocks["hybrid_search"].return_value = [tutorial, test, source]
            session._retrieve(
                "question", 3, prefer_source_code=True, scope_mode="project",
            )
            self.assertEqual(
                mocks["expand_retrieval_context"].call_args.args[0],
                [source, tutorial, test],
            )

    def test_source_code_preference_searches_deeper(self) -> None:
        """Channels rank deeper and keep their best source code."""
        session = _session()
        session.chunks = [chunk("indexed")]
        guides = [
            ranked(chunk(f"g{i}", path=f"docs/{i}.md",
                         kind="markdown_section"))
            for i in range(3)
        ]
        source = ranked(chunk("s", path="pkg/a.py"))
        with _search_patches() as mocks:
            mocks["lexical_search"].return_value = [*guides, source]
            session._retrieve(
                "question", 1, prefer_source_code=True, scope_mode="project",
            )
            depth = rag.SOURCE_SEARCH_DEPTH
            self.assertEqual(
                mocks["lexical_search"].call_args.kwargs["count"], depth
            )
            self.assertIn(
                source, mocks["hybrid_search"].call_args.kwargs["lexical"]
            )
        with _search_patches() as mocks:
            mocks["lexical_search"].return_value = [*guides, source]
            session._retrieve("question", 1, scope_mode="project")
            self.assertEqual(
                mocks["lexical_search"].call_args.kwargs["count"], 1
            )

    def test_single_document_scope_uses_full_ranking(self) -> None:
        """Preferred operands can outrank higher-ranked general results."""
        session = _session()
        session.chunks = [chunk("indexed"), chunk("target", path="target.py")]
        first = ranked(chunk("a", path="other.py"))
        focused = ranked(session.chunks[1])
        session._rank_everything = Mock()
        with _search_patches() as mocks:
            mocks["semantic_search"].return_value = [first, focused]
            mocks["hybrid_search"].return_value = [first, focused]
            mocks["expand_retrieval_context"].return_value = [focused.chunk]
            evidence = session._retrieve(
                "question", 1, scope=[Path("target.py")],
                scope_mode="preferred",
            )
        session._rank_everything.assert_not_called()
        self.assertEqual(
            mocks["hybrid_search"].call_args.kwargs["semantic"],
            [first, focused],
        )
        self.assertEqual(
            mocks["expand_retrieval_context"].call_args.args[0],
            [focused],
        )
        self.assertEqual(evidence[0].path, Path("target.py"))

    def test_named_paper_is_searched_and_not_read_in_full(self) -> None:
        """Only code files that a question names are added as a whole."""
        for headers, paths in ((True, ("model.py",)),
                               (False, ("a.pdf", "model.py"))):
            session = _session()
            session.chunks = [
                chunk("a", path="a.pdf", kind="pdf_page"),
                chunk("model", path="model.py", kind="python_function")]
            config = SimpleNamespace(
                code_graph=True, document_headers=headers, source_cards=())
            with self.subTest(headers=headers), _search_patches() as mocks, \
                    patch.object(session, "_behavior_config",
                                 return_value=config):
                mocks["plan_context_expansion"].return_value = (
                    ContextExpansionPlan(
                        (Path("a.pdf"), Path("model.py")), (), False, (), ()))
                session._retrieve("Compare a.pdf with model.py.", 2,
                                  scope_mode="project")
            plan = mocks["expand_retrieval_context"].call_args.args[3]
            self.assertEqual(
                [path.as_posix() for path in plan.paths], list(paths))

    def test_preferred_documents_leave_places_to_the_others(self) -> None:
        """A long file does not take all of them."""
        session = _session()
        session.chunks = [chunk("a", path="long.py"),
                          chunk("b", path="short.py")]
        for count, others, scope, expected in (
            (1, 9, "long.py", "long0"),
            (4, 9, "long.py", "long0 long1 other0 other1"),
            (5, 9, "long.py", "long0 long1 long2 other0 other1"),
            (4, 1, "long.py", "long0 long1 other0 short0"),
            (4, 0, "long.py", "long0 long1 long2 short0"),
            # Each named document has a place.
            (4, 9, "long.py short.py", "long0 short0 other0 other1"),
            (2, 9, "long.py short.py", "long0 short0"),
        ):
            with self.subTest(count=count, others=others, scope=scope), \
                    _search_patches() as mocks:
                mocks["hybrid_search"].return_value = [
                    ranked(chunk(f"{name}{number}", path=f"{name}.py"))
                    for name, passages in (
                        ("other", others), ("long", 9), ("short", 1))
                    for number in range(passages)]
                session._retrieve(
                    "question", count, scope_mode="preferred",
                    scope=[Path(name) for name in scope.split()])
                found = mocks["expand_retrieval_context"].call_args.args[0]
                self.assertEqual(
                    [item.chunk.identifier for item in found],
                    expected.split())

    def test_multiple_scoped_paths_do_not_focus_ranking(self) -> None:
        """Prioritize multiple preferred paths within a single ranking."""
        session = _session()
        session.chunks = [chunk("a", path="a.py"), chunk("b", path="b.py")]
        session._rank_everything = Mock()
        first = ranked(session.chunks[0])
        second = ranked(session.chunks[1])
        general = ranked(chunk("other", path="other.py"))
        with _search_patches() as mocks:
            mocks["hybrid_search"].return_value = [general, first, second]
            session._retrieve(
                "question", 2, scope=[Path("a.py"), Path("b.py")],
                scope_mode="preferred",
            )
        self.assertIs(
            mocks["hybrid_search"].call_args.kwargs["complete"], True
        )
        session._rank_everything.assert_not_called()
        self.assertEqual(
            mocks["expand_retrieval_context"].call_args.args[0],
            [first, second],
        )

    def test_retrieval_emits_content_when_tracing_enabled(self) -> None:
        """Attach exact retrieved content when tracing is enabled."""
        session = _session()
        session.chunks = [chunk("indexed")]
        session.trace = MagicMock()
        session.trace.include_content = True
        session.trace.artifact.return_value = "artifact-reference"
        sample = chunk("a", "private source")
        with _search_patches() as mocks:
            mocks["expand_retrieval_context"].return_value = [sample]
            session._retrieve(
                "question", trace_turn_id="t", scope_mode="project",
            )
        event = [
            item for item in session.trace.emit.call_args_list
            if item.args[0] == "retrieval.context.expanded"
        ][0]
        self.assertEqual(
            event.kwargs["data"]["chunks_artifact"],
            "artifact-reference",
        )
        self.assertNotIn("chunks", event.kwargs["data"])
        session.trace.artifact.assert_called_once()
        formatted = [
            item for item in session.trace.emit.call_args_list
            if item.args[0] == "retrieval.query.formatted"
        ][0]
        self.assertEqual(formatted.kwargs["data"]["question"],
                         "question")

    def test_rank_everything_requests_all_chunks(self) -> None:
        """Pass the complete indexed set to unrestricted ranking."""
        session = _session()
        session.chunks = [chunk("a"), chunk("b")]
        session._format_query = Mock(return_value="formatted")
        with _search_patches() as mocks:
            result = session._rank_everything("question", "turn-2")
        self.assertEqual(result, [])
        embed_query = session.embedding_session.embed_query
        embed_query.assert_called_once_with(
            "formatted", trace_turn_id="turn-2")
        self.assertEqual(mocks["semantic_search"].call_args.kwargs, {
            "count": 2, "trace_turn_id": "turn-2",
            "query_vector": embed_query.return_value,
        })
        self.assertEqual(mocks["lexical_search"].call_args.kwargs,
                         {"count": 2})
        self.assertEqual(mocks["hybrid_search"].call_args.kwargs, {
            "semantic": [], "lexical": [], "code": [], "count": 2,
            "complete": True,
        })
        session.indexes.code_graph = graph("f")
        with _search_patches() as mocks:
            session._rank_everything("question")
        mocks["code_search"].assert_called_once()

    def test_document_selection_skips_empty_index(self) -> None:
        """Skip document selection when no source chunks are indexed."""
        session = _session()
        session._rank_everything = Mock()
        self.assertIsNone(session._read_document(
            "question", 1000, view=session.source_view()))
        session._rank_everything.assert_not_called()

    def test_document_selection_delegates_with_token_budget(self) -> None:
        """Forward document-selection limits and query metadata."""
        session = _session()
        session.chunks = [chunk("a")]
        session._rank_everything = Mock(return_value=[
            ranked(session.chunks[0])
        ])
        selection = DocumentSelection(
            Path("src/example.py"), (), "search",
            tuple(session.chunks), 1, 20, True,
        )
        with patch.object(
            rag, "read_document", return_value=selection
        ) as read:
            result = session._read_document(
                "question", 1200, 2, view=session.source_view(),
                trace_turn_id="turn-3",
            )
        self.assertIs(result, selection)
        read.assert_called_once_with(
            "question", session.chunks, session.indexes.code_graph,
            session._rank_everything.return_value,
            max_tokens=1200, top=2, path=session.chunks[0].path,
            include_bibliographies=False,
        )

    def test_query_format_plain_and_qwen3(self) -> None:
        """Apply the selected embedding query format consistently."""
        session = _session()
        self.assertEqual(session._format_query("  Question  "),
                         "  Question  ")
        session.project.profile.query_format = "qwen3"
        with patch.object(
            rag, "format_qwen3_query", return_value="formatted"
        ) as formatter:
            self.assertEqual(session._format_query("Question"),
                             "formatted")
        formatter.assert_called_once_with(
            "Question", rag.project_type("code").retrieval_instruction
        )
        self.assertEqual(session._system_prompt(),
                         rag.project_type("code").system_prompt)


    def test_empty_retrieval_skips_models_and_all_search_stages(self) -> None:
        """An empty project answers without fabricated retrieval results."""

        session = _session()
        messages = []
        with _search_patches() as mocks:
            self.assertEqual(
                session._retrieve(
                    "hello", status_callback=messages.append,
                    scope_mode="project",
                ),
                (),
            )
            self.assertEqual(session._rank_everything("hello"), [])
        for operation in mocks.values():
            operation.assert_not_called()
        session.embedding_session.embed_query.assert_not_called()
        self.assertEqual(
            messages, ["No indexed source passages; skipping retrieval"]
        )

    def test_relationship_progress_is_generic_and_reports_real_work(
        self,
    ) -> None:
        """Report graph operations by available entities, not type IDs."""

        session = _session()
        session.project.profile.type_id = "literature"
        session.chunks = [chunk("indexed")]
        for available in (False, True):
            with self.subTest(available=available):
                session.indexes.code_graph = (
                    graph("pkg.func_name") if available else CodeGraph((), ())
                )
                messages = []
                with _search_patches() as mocks:
                    session._retrieve(
                        "How does func_name work?",
                        status_callback=messages.append,
                        scope_mode="project",
                    )
                if available:
                    mocks["code_search"].assert_called_once()
                    self.assertIn(
                        "Searching relationships between source entities",
                        messages,
                    )
                    self.assertIn("Relationship search ranked 0 results",
                                  messages)
                else:
                    mocks["code_search"].assert_not_called()
                    self.assertIn(
                        "No source relationships indexed; skipping graph "
                        "search", messages,
                    )
                    self.assertNotIn(
                        "Searching relationships between source entities",
                        messages,
                    )


    def test_prose_question_skips_the_code_graph_channel(self) -> None:
        """Without named code, graph search is not run."""
        session = _session()
        session.chunks = [chunk("indexed")]
        session.indexes.code_graph = graph(
            "pkg.Check.valid", kind="python_method"
        )
        messages = []
        with _search_patches() as mocks:
            session._retrieve(
                "Which files are valid?", status_callback=messages.append,
                scope_mode="project",
            )
        mocks["code_search"].assert_not_called()
        self.assertIn(
            "No code named in the question; skipping graph search", messages
        )


if __name__ == "__main__":
    unittest.main()
