"""Verify what the answering session gives to the indexing of source cards.

Synthetic document passages and a fake generation session stand for papers
and a model. ``test_indexing.py`` checks the indexing itself.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from kilin import rag
from kilin.chunking import Chunk
from kilin.retrievals import (
    LexicalIndex, PersistentIndexes, SemanticIndex,
)
from kilin.retrievals.code_graph import CodeGraph
from kilin.retrievals.document_headers import DocumentInfo
from kilin.retrievals.source_cards import load_source_cards
from kilin.retrievals.source_cards.indexing import reconcile_source_cards
from tests.kilin import _rag_support as fixtures

REPLY = json.dumps({
    "applicable": True,
    "title": "Model title",
    "authors": "A. Smith, B. Lee",
    "year": "2020",
    "abstract": "We study sleep [1].",
    "aim": "Why sleep declines [1].",
    "methods": "Actigraphy in a cohort [2].",
    "findings": "Sleep declines with age [3].",
})


def _page(identifier: str, text: str, page: int, path: str = "a.pdf",
          start: int = 1) -> Chunk:
    """Return one PDF passage on a page."""
    return Chunk(identifier, Path(path), text, start, start + 3,
                 "pdf_page", None, f"Page {page}")


def _paper(path: str = "a.pdf") -> list[Chunk]:
    """Return three passages of one paper, out of reading order."""
    return [
        _page(f"{path}-3", "Results show sleep declines.", 5, path),
        _page(f"{path}-1", "Title and abstract.", 1, path),
        _page(f"{path}-2", "Methods: we used actigraphy.", 2, path),
    ]


class TestSessionCards(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = fixtures._session(Path(folder.name))
        # This fixture has no real answering model; refresh still releases
        # and restores its mocked conversation during card generation.
        self.session._new_chat_session = Mock(return_value=MagicMock())
        self.session.project.profile = SimpleNamespace(
            **{**vars(fixtures._profile()), "type_id": "literature"}
        )
        self.session.project.indexes.mkdir(parents=True)
        self.embedding = SimpleNamespace(
            _retrieval_model_identity="embed:1",
            embed_documents=Mock(
                side_effect=lambda texts: [[1.0, 0.0] for _ in texts]
            ),
        )
        self.chunks = _paper("a.pdf") + _paper("b.pdf")
        self.session._current_index_source_state = {"files": {
            "a.pdf": {"sha256": "a" * 64}, "b.pdf": {"sha256": "b" * 64},
        }}
        info = patch.object(rag, "document_info",
                            return_value=DocumentInfo("PDF title", None))
        info.start()
        self.addCleanup(info.stop)

    def _prepare(self, *, dimension=2):
        """Return the cards, their vectors, and the model that wrote them."""

        model = Mock(return_value=REPLY)

        class FakeGenerator:
            def __init__(self, settings, **_kwargs):
                self.settings = settings
                self.generate = model

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

        indexes = PersistentIndexes(
            "fp", SemanticIndex((), ((1.0,) * dimension,)),
            LexicalIndex((), (), {}), CodeGraph((), ()),
        )
        with patch.object(rag, "reconcile_source_cards", side_effect=partial(
            reconcile_source_cards, generator_factory=FakeGenerator
        )):
            cards, vectors = self.session._prepare_source_cards(
                self.chunks, indexes, self.embedding
            )
        return cards, vectors, model

    def test_cards_are_written_embedded_and_reused(self):
        cards, vectors, model = self._prepare()
        self.assertEqual(model.call_count, 2)
        self.assertEqual(len(cards.records), 2)
        card = cards.get(Path("a.pdf"), "scientific_paper").result.card
        self.assertEqual(dict(card.metadata)["title"], "Model title")
        self.assertEqual(len(vectors.records[0].embeddings), 3)
        self.assertTrue(
            (self.session.project.indexes / "source_cards.json").is_file()
        )
        self.embedding.embed_documents.reset_mock()
        again, again_vectors, model = self._prepare()
        model.assert_not_called()
        self.embedding.embed_documents.assert_not_called()
        self.assertEqual(again, cards)
        self.assertEqual(again_vectors, vectors)

    def test_wrong_vector_dimension_reembeds_without_card_generation(self):
        self._prepare()
        self.embedding.embed_documents.side_effect = (
            lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
        )
        self.embedding.embed_documents.reset_mock()
        cards, vectors, model = self._prepare(dimension=3)
        model.assert_not_called()
        self.assertEqual(len(vectors.records[0].embeddings[0]), 3)
        self.assertEqual(len(cards.records), 2)
        self.embedding.embed_documents.assert_called_once()

    def test_code_projects_and_errors_give_no_cards(self):
        self.session.project.profile = fixtures._profile()
        self.assertFalse(self._prepare()[0].records)
        self.session.project.profile = SimpleNamespace(
            **{**vars(fixtures._profile()), "type_id": "literature"}
        )
        self.embedding.embed_documents.side_effect = RuntimeError("closed")
        cards, vectors, _ = self._prepare()
        self.assertEqual(len(cards.records), 2)
        self.assertFalse(vectors.records)
        self.assertEqual(len(load_source_cards(
            self.session.project.indexes / "source_cards.json"
        ).records), 2)


if __name__ == "__main__":
    unittest.main()
