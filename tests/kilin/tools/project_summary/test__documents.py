"""Test how the documents of a project report are ordered and excerpted.

Check their numbers and titles, the order of pages and notebook cells, and
what an excerpt takes when its budget is small.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.chunking import Chunk
from kilin.source_views import SourceScope
from kilin.tools.project_summary._documents import prepare_excerpt, query_words
from tests.kilin.tools._shared._support import chunk, marks_chunk
from tests.kilin.tools.project_summary._support import _documents


class TestDocuments(unittest.TestCase):

    def setUp(self) -> None:
        self.chunks = [
            chunk("b2", "Results: the networks segment nuclei well.",
                  path="b.pdf", line=20),
            chunk("a1", "Title A. Abstract.", path="a.pdf", line=1),
            chunk("b1", "Title B. Abstract.", path="b.pdf", line=1),
            chunk("b3", "Datasets: we used the public BBBC dataset.",
                  path="b.pdf", line=40),
            chunk("b4", "Acknowledgements and funding.", path="b.pdf",
                  line=60),
        ]

    def test_numbered_with_cards(self) -> None:
        def card(path):
            return {"title": "Study B", "aim": "Segment nuclei."} if (
                path == Path("b.pdf")) else None
        documents = _documents(self.chunks, card)
        self.assertEqual(
            [(d.number, d.path.name, d.title) for d in documents],
            [(1, "a.pdf", "a.pdf"), (2, "b.pdf", "Study B")],
        )
        self.assertEqual([c.start_line for c in documents[1].passages],
                         [1, 20, 40, 60])
        only = _documents(
            self.chunks, scope=SourceScope("restricted", (Path("b.pdf"),)),
        )
        self.assertEqual([(d.number, d.title) for d in only],
                         [(1, "b.pdf")])

    def test_marks_of_the_publisher_are_not_among_the_passages(self) -> None:
        marks = marks_chunk("m", "Loan copy", path="b.pdf", line=5)
        self.assertEqual(
            [document.passages for document in _documents(
                [marks, *self.chunks])],
            [document.passages for document in _documents(self.chunks)],
        )

    def test_notebook_cells_are_ordered_before_cell_local_lines(
        self,
    ) -> None:
        passages = [
            Chunk("a", Path("notes.ipynb"), "Cell one opening", 1, 1,
                  "python", None, None, 1),
            Chunk("b", Path("notes.ipynb"), "Cell one end", 40, 40,
                  "python", None, None, 1),
            Chunk("c", Path("notes.ipynb"), "Cell two opening", 1, 1,
                  "python", None, None, 2),
        ]
        document = _documents(list(reversed(passages)))[0]
        self.assertEqual(
            [item.text for item in document.passages],
            [item.text for item in passages],
        )
        excerpt = prepare_excerpt(document, {"opening"}, 1000)
        self.assertLess(excerpt.text.index("Cell one end"),
                        excerpt.text.index("Cell two opening"))
        self.assertEqual(excerpt.passages, tuple(passages))

    def test_pdf_pages_are_ordered_before_page_local_lines(self) -> None:
        first = Chunk("p1", Path("paper.pdf"), "Page one conclusion", 40,
                      40, "pdf", None, "Page 1")
        second = Chunk("p2", Path("paper.pdf"), "Page two opening", 1,
                       1, "pdf", None, "Page 2")
        document = _documents([second, first])[0]
        self.assertEqual(document.passages, (first, second))
        excerpt = prepare_excerpt(document, set(), 1000)
        self.assertLess(excerpt.text.index("Page one conclusion"),
                        excerpt.text.index("Page two opening"))
        self.assertEqual(excerpt.passages, (first, second))

    def test_excerpt(self) -> None:
        def card(path):
            return {"title": "Study B", "aim": "Segment nuclei."}
        document = _documents(self.chunks, card)[1]
        words = query_words(["Datasets", "the public dataset used"])
        excerpt = prepare_excerpt(document, words, 1000)
        self.assertTrue(excerpt.text.startswith(
            "From the document's card:\nTitle: Study B\nAim: Segment "
            "nuclei."
        ))
        self.assertIn("Title B. Abstract.", excerpt.text)
        self.assertIn("the public BBBC dataset", excerpt.text)
        self.assertNotIn("Acknowledgements", excerpt.text)
        self.assertEqual(excerpt.passages, document.passages[:3])
        # The opening comes first even when the budget is small.
        small = prepare_excerpt(document, words, 20)
        self.assertIn("Title B. Abstract.", small.text)
        self.assertNotIn("Datasets: we used", small.text)
        self.assertEqual(small.passages, document.passages[:1])


if __name__ == "__main__":
    unittest.main()
