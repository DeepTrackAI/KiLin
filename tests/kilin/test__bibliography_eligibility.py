"""Regression tests for bibliography lookup and independent document discovery.

Use real ranking, document selection and tool entry points with synthetic
indexed text. No test loads an answering or embedding model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin import rag
from kilin.question_suggestions import (
    SuggestionWords, question_suggestions, suggestion_files, suggestion_words,
    welcome_prompts,
)
from kilin.retrievals import build_lexical_index
from kilin.retrievals.code_graph import CodeGraph
from kilin.retrievals.document_reading import read_document
from kilin.retrievals.evidence_budget import EvidenceLimits
from kilin.retrievals.requests import RetrievalRequest
from kilin.retrievals.source_cards import SourceDescriptor
from kilin.retrievals.source_cards.index import (
    SourceCardMatch, SourceCardVector, SourceCardVectorIndex,
    search_source_cards,
)
from kilin.retrievals.source_cards.kinds.scientific_paper import (
    ScientificPaperKind,
)
from kilin.retrievals.source_descriptions import described_sources
from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.retrievals.strategies.retrieval_semantic import SemanticResult
from kilin.retrievals.strategies.retrieval_sources import source_first_search
from kilin.source_card_policy import SourceCardPolicy, select_source_card_kinds
from kilin.source_eligibility import (
    bibliography_lookup, document_candidate, paper_request,
)
from kilin.tools import (
    batch_review, find_fact, find_passages, paper_overview, project_summary,
    reference_check, scan_and_list, suggest_reference,
)
from kilin.tools._contract import ToolRequest, require_source_services
from kilin.tools._shared.choose_document import choose_document
from kilin.tools.project_summary._documents import group_documents
from kilin.tools.suggest_reference.tool import candidate_files
from tests.kilin._rag_support import _source_first_session as _session
from tests.kilin.tools._shared._support import bind_sources, chunk


class TestBibliographyEligibility(unittest.TestCase):
    """Keep physical source access separate from paper discovery."""

    def setUp(self) -> None:
        """Create dominant bibliography hits and a lower-ranked paper."""

        self.bib = chunk("bib", "memory Key2020", path="refs.BIB")
        self.bbl = chunk("bbl", "memory Key2020", path="refs.bbl")
        self.paper = chunk("paper", "memory findings", path="paper.pdf")
        self.chunks = [self.bib, self.bbl, self.paper]
        self.semantic = [SemanticResult(1.0, item) for item in self.chunks]
        self.ranked = [
            HybridResult(1.0, item, ("semantic",)) for item in self.chunks
        ]

    def _session_with_sources(self, chunks):
        """Supply a real index with fixed vectors and a stale paper card."""

        session = _session(cards=False)
        session.chunks = chunks
        session._current_index_source_state = {
            "files": {chunk.path.as_posix(): {"size_bytes": len(chunk.text)}
                      for chunk in chunks}
        }
        session.indexes = SimpleNamespace(
            semantic=rag.SemanticIndex(
                tuple(chunks), tuple((1.0, 0.0) for _ in chunks),
            ),
            lexical=build_lexical_index(chunks),
            code_graph=CodeGraph((), ()),
        )
        session.source_card_vectors = SourceCardVectorIndex(
            "embed:test", (SourceCardVector(
                self.bib.path, "scientific_paper", "a" * 64,
                "b" * 64, ((1.0, 0.0),),
            ),),
        )
        return session

    def _context(self, chunks):
        """Return fail-observable tool services without model loading."""

        return SimpleNamespace(
            chunks=chunks, graph=CodeGraph((), ()), retrieval_count=1,
            rank=Mock(return_value=self.ranked), ask_router=Mock(),
            ask_model=Mock(), write=Mock(), choose=Mock(), confirm=Mock(),
            progress=Mock(), done=Mock(), card=Mock(return_value=None),
            trace=SimpleNamespace(emit=Mock(), include_content=False),
            trace_turn_id=None,
        )

    def test_intrinsic_suffix_and_lookup_purpose(self) -> None:
        """Recognize both formats without classifying arbitrary PDFs."""

        self.assertFalse(document_candidate(self.bib.path))
        self.assertFalse(document_candidate(self.bbl.path))
        self.assertTrue(document_candidate(self.paper.path))
        self.assertTrue(bibliography_lookup("Find Key2020 in refs.BIB."))
        self.assertTrue(bibliography_lookup("List bibliography entries"))
        self.assertTrue(bibliography_lookup("Key2020", (self.bbl.path,)))
        self.assertTrue(paper_request("Which papers mention memory?"))
        self.assertTrue(paper_request("Show papers on bibliography tools"))
        self.assertFalse(paper_request('List all mentions of "papers"'))
        self.assertFalse(paper_request("Which papers are in refs.bbl?"))
        self.assertFalse(bibliography_lookup("Show refs.bib.txt"))

    def test_paper_words_inside_source_filenames(self) -> None:
        """Distinguish document names from paper-discovery requests."""

        for question in (
            "Describe manuscript.txt and supplement.txt.",
            "Compare article.tex and SI.tex.",
            "Read notes/article.tex.",
            "Explain `paper.md`.",
        ):
            with self.subTest(question=question):
                self.assertFalse(paper_request(question))
        self.assertTrue(paper_request(
            "Which papers discuss the method in article.tex?"
        ))
        self.assertTrue(bibliography_lookup("Find refs.bib entries."))

    def test_fusion_and_reference_candidates_before_limits(self) -> None:
        """A bibliography cannot occupy a paper slot in any channel."""

        cards = (SourceCardMatch(1.0, self.bib.path, "scientific_paper"),)
        result = source_first_search(
            semantic=self.semantic, lexical=self.semantic,
            code=self.semantic, cards=cards, count=1,
        )
        self.assertEqual([item.path for item in result], [self.paper.path])
        self.assertEqual(dict(result[0].channel_ranks), {
            "semantic": 1, "lexical": 1, "code": 1,
        })
        lookup = source_first_search(
            semantic=self.semantic, cards=cards, count=3,
            include_bibliographies=True,
        )
        self.assertEqual(lookup[0].path, self.bib.path)
        self.assertNotIn("cards", dict(lookup[0].channel_ranks))
        picked, _ = candidate_files(
            "memory", {item.path: [item] for item in self.chunks},
            lambda _: self.semantic, 1,
        )
        self.assertEqual(picked, [self.paper.path])

    def test_rag_scientific_discovery_and_raw_lookup(self) -> None:
        """Exercise bounded production retrieval, not only fusion."""

        session = self._session_with_sources(self.chunks)
        result = session._retrieve_for_tool(RetrievalRequest(
            "memory", EvidenceLimits(1, 1, 1, 1000, "exhaustive"),
        ))
        self.assertEqual(result.sources, (self.paper.path,))
        self.assertEqual(result.passages, (self.paper,))
        self.assertEqual(result.coverage["requested_sources"], 1)
        session.embedding_session.embed_query.assert_called_once()
        for bibliography in (self.bib, self.bbl):
            with self.subTest(path=bibliography.path):
                result = session._retrieve_for_tool(RetrievalRequest(
                    "Key2020", EvidenceLimits(1, 1, 1, 1000),
                    scope=(bibliography.path,),
                ))
                self.assertEqual(result.sources, (bibliography.path,))
                self.assertEqual(result.passages, (bibliography,))
        with self.assertRaisesRegex(ValueError, "ineligible"):
            session._retrieve_for_tool(RetrievalRequest(
                "Key2020 in refs.BIB", EvidenceLimits(1, 1, 1, 1000),
                scope=(self.bib.path,), include_bibliographies=False,
            ))

    def test_only_bibliographies_skip_discovery_and_model_calls(self):
        """An empty eligible collection must never widen to bibliography."""

        only = [self.bib, self.bbl]
        session = self._session_with_sources(only)
        result = session._retrieve_for_tool(RetrievalRequest(
            "Which papers study memory?", EvidenceLimits(1, 1, 1, 1000),
        ))
        self.assertEqual(result.sources, ())
        self.assertEqual(result.passages, ())
        session.embedding_session.embed_query.assert_not_called()
        for tool, question in (
            (suggest_reference, "Suggest a reference for memory findings"),
            (paper_overview, "Summarize a paper"),
            (reference_check, "Check the references of a paper"),
            (project_summary, "Summarize the entire project"),
            (batch_review, "Read a paper in full"),
            (find_fact, "What parameters do the papers report?"),
            (find_passages, "List papers that discuss memory"),
        ):
            with self.subTest(tool=tool.__name__):
                context = self._context(only)
                if tool in (suggest_reference, reference_check, paper_overview,
                            batch_review, find_fact, find_passages):
                    bind_sources(context)
                if tool is project_summary:
                    # The report format is resolved before sources are read.
                    temporary = TemporaryDirectory()
                    self.addCleanup(temporary.cleanup)
                    context.project_root = Path(temporary.name)
                    folder = context.project_root / "templates/project_summary"
                    folder.mkdir(parents=True)
                    bind_sources(context)
                    shutil.copyfile(
                        project_summary.SHIPPED_TEMPLATES_DIR
                        / "project_overview.md",
                        folder / "project_overview.md",
                    )
                result = tool.run(
                    tool.parse_settings({}, "test"),
                    ToolRequest(question, question), context,
                )
                self.assertFalse(result.evidence)
                if tool is project_summary:
                    self.assertEqual(result.summary["template"],
                                     "project_overview")
                    self.assertIn("no indexed documents", result.answer)
                    context.done.assert_called_once_with(
                        "No documents", evidence_count=0,
                    )
                for callback in (context.ask_model, context.ask_router,
                                 context.rank, context.write, context.choose,
                                 context.confirm, context.card):
                    callback.assert_not_called()

    def test_chooser_document_and_report_selection(self):
        """Rank eligible files before limits; keep explicit raw access."""

        context = self._context(self.chunks)
        context.choose = None
        selection = choose_document(
            ToolRequest("Summarize a paper", "memory"), context,
            question="Which paper?", example="paper.pdf", paper_only=True,
        )
        self.assertEqual(selection[0], self.paper.path)
        question = "Summarize refs.BIB"
        refused = choose_document(
            ToolRequest(question, question), context,
            question="Which paper?", example="paper.pdf", paper_only=True,
        )
        self.assertIn("bibliography", refused)
        raw = read_document(
            question, self.chunks, CodeGraph((), ()), self.ranked,
            max_tokens=1000, top=1,
        )
        self.assertEqual(raw.path, self.bib.path)
        chosen = read_document(
            "Summarize a paper", self.chunks, CodeGraph((), ()),
            self.ranked, max_tokens=1000, top=1,
        )
        self.assertEqual(chosen.path, self.paper.path)
        bind_sources(context)
        policy = project_summary.source_policies(
            project_summary.parse_settings({}, "test")
        )[0]
        documents = group_documents(
            require_source_services(context, policy), card_limit=10,
        )
        self.assertEqual([item.path for item in documents], [self.paper.path])
        context.card.assert_called_once_with(self.paper.path)

    def test_stale_bibliography_cards_and_suggestions(self):
        """No stale paper card or suggestion can reclassify a container."""

        paths = [item.path for item in self.chunks]
        self.assertEqual(select_source_card_kinds(
            paths, SourceCardPolicy(True, "scientific_paper", True), {},
        ), {self.paper.path: "scientific_paper"})
        for item in (self.bib, self.bbl):
            descriptor = SourceDescriptor(
                item.path, "Reference list", item.path.suffix.lower(),
                (item.identifier,),
            )
            self.assertFalse(ScientificPaperKind().precheck(descriptor))
        session = self._session_with_sources(self.chunks)
        self.assertEqual(search_source_cards(
            session.source_card_vectors, [1.0, 0.0], count=1,
        ), ())
        self.assertEqual(described_sources("The 2020 paper", {
            self.bib.path: {"title": "Memory", "year": "2020"},
        }), [])
        self.assertEqual(suggestion_files(self.chunks, prefer_code=False),
                         ("paper.pdf",))
        only = [self.bib, self.bbl]
        ask = Mock()
        with TemporaryDirectory() as folder:
            self.assertEqual(suggestion_words(
                Path(folder), only, (), ask, "model", prefer_code=False,
            ), SuggestionWords((), ()))
        ask.assert_not_called()
        words = SuggestionWords(("memory",), ("Key2020",))
        self.assertEqual(question_suggestions(
            (("paper_overview", "Summarize {file}"),), only, words,
            prefer_code=False,
        ), [])
        self.assertEqual(welcome_prompts(
            ("What do your papers say about {topic}?",), only, words,
            prefer_code=False,
        ), [])

    def test_literal_key_scan_remains_available(self):
        """Physical scanning counts real entries in either format."""

        result = scan_and_list.scan_mentions(self.chunks, ["Key2020"])
        self.assertEqual(result.counts(), {
            self.bib.path: 1, self.bbl.path: 1,
        })


if __name__ == "__main__":
    unittest.main()
