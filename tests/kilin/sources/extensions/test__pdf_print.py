"""Test what is collected from a PDF page: words, lines and shaded areas.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest
from unittest.mock import patch

from pdfminer.layout import LTFigure, LTImage, LTLine, LTPage
from pdfminer.pdftypes import PDFStream

from kilin.sources.extensions import _pdf_print
from kilin.sources.extensions._pdf_layout import read_pages
from kilin.sources.extensions._pdf_print import (
    Box,
    PrintedPage,
    Rule,
    area_ends,
    joined_spans,
    printed_page,
)
from tests.kilin.sources._pdf_support import Page, make_pdf


def _read(words=(), shapes=()) -> PrintedPage:
    """Read a page.

    Parameters
    ----------
    words: Sequence[tuple], optional
        Its words. Defaults to none.
    shapes: Sequence[tuple], optional
        Its lines and shaded areas. Defaults to none.

    Returns
    -------
    PrintedPage
        What is printed on it.

    """

    page, = read_pages(make_pdf(Page(words, shapes)))
    return printed_page(page)


class TestPrintedPage(unittest.TestCase):

    def test_words_with_their_line_and_size(self) -> None:
        page = _read([
            (72, 700, "Mean dose", 10, 0), (118, 703, "2", 6, 0),
            (69, 603, "b", 5, 0), (72, 600, "Range", 8, 0),
        ])
        words = page.words()
        self.assertEqual([word.text for word in words],
                         ["Mean", "dose2", "bRange"])
        self.assertEqual([(word.base, word.size) for word in words],
                         [(700, 10), (700, 10), (600, 8)])
        self.assertEqual([(word.line, word.place) for word in words],
                         [(0, 0), (0, 1), (1, 0)])
        self.assertAlmostEqual(words[0].x0, 72, 1)
        self.assertLess(words[0].y0, words[0].middle)

    def test_one_line_from_many_pieces(self) -> None:
        for name, shapes in {
            "one line": [(72, 700, 300, 700)],
            "pieces": [(72, 700, 150, 700), (151, 700.5, 300, 700.5)],
            "a double line": [(72, 698.5, 300, 698.5),
                              (72, 701.5, 300, 701.5)],
            "a thin area": [(72, 699.5, 300, 700.5, 0)],
        }.items():
            with self.subTest(shapes=name):
                rule, = _read(shapes=shapes).rules
                self.assertAlmostEqual(rule.y, 700, delta=0.6)
                self.assertEqual((rule.x0, rule.x1), (72, 300))

    def test_lines_that_are_not_one(self) -> None:
        for name, shapes in {
            "far apart": [(72, 700, 300, 700), (72, 690, 300, 690)],
            "with a gap": [(72, 700, 150, 700), (160, 700, 300, 700)],
            "with other ends": [(72, 698, 300, 698), (72, 701, 200, 701)],
        }.items():
            with self.subTest(shapes=name):
                self.assertEqual(len(_read(shapes=shapes).rules), 2)

    def test_pieces_with_a_small_gap(self) -> None:
        page = _read(shapes=[
            (72, 700, 110, 700), (110.5, 700, 150, 700), (153, 700, 300, 700),
        ])
        self.assertEqual([rule[1:] for rule in page.rules], [(72, 300)])
        self.assertEqual([piece[1:] for piece in page.pieces],
                         [(72, 150), (153, 300)])

    def test_vertical_lines(self) -> None:
        page = _read(shapes=[
            (100, 600, 100, 650), (100, 651, 100, 700), (103, 600, 103, 700),
            (200, 600, 200, 640), (200, 660, 200, 700),
        ])
        self.assertEqual(page.rules, ())
        one, other = page.uprights
        self.assertEqual(one.pieces, ((600, 700),))
        self.assertEqual(other.pieces, ((600, 640), (660, 700)))

    def test_shaded_areas(self) -> None:
        page = _read(shapes=[
            (72, 684, 200, 706, 0.8), (200, 684, 300, 706, 0.8),
            (72, 600, 300, 650, 0.9),
        ])
        self.assertEqual(sorted(page.areas), [
            (72, 600, 300, 650), (72, 684, 300, 706),
        ])

    def test_lines_that_are_pictures_or_areas(self) -> None:
        """Ghostscript prints a line as a picture of one dot."""

        page = LTPage(1, (0, 0, 612, 792))
        figure = LTFigure("figure", (0, 0, 612, 792), (1, 0, 0, 1, 0, 0))
        for name, dots, top in (("line", 1, 700.5), ("photo", 300, 600.5)):
            figure.add(LTImage(
                name, PDFStream({"Width": dots, "Height": dots}, b""),
                (72, top - 0.5, 300, top),
            ))
        page.add(figure)
        page.add(LTLine(20, (72, 500), (300, 500), stroke=True))
        printed = printed_page(page)
        self.assertEqual([(rule.x0, rule.x1) for rule in printed.rules],
                         [(72, 300)])
        self.assertAlmostEqual(printed.rules[0].y, 700.25, delta=0.1)
        self.assertEqual(printed.areas, ((72, 490, 300, 510),))

    def test_a_drawing_with_very_many_lines(self) -> None:
        shapes = [(72, 700 - 10 * n, 300, 700 - 10 * n) for n in range(9)]
        with patch.object(_pdf_print, "_MOST_LINES", 5):
            self.assertEqual(len(_read(shapes=shapes).rules), 5)

    def test_ends_of_shaded_areas(self) -> None:
        """Join those that stand side by side at the same height."""

        self.assertEqual(
            area_ends([Box(0, 10, 50, 30), Box(50, 20, 99, 30),
                       Box(50, 10.4, 99, 20)]),
            [Rule(10.2, 0, 99), Rule(20, 50, 99), Rule(30, 0, 99)],
        )

    def test_joined_spans(self) -> None:
        self.assertEqual(
            joined_spans([(9, 12), (0, 3), (5, 8), (2, 4), (30, 31)]),
            [(0, 12), (30, 31)],
        )
        self.assertEqual(joined_spans([(0, 3), (5, 8)], 1), [(0, 3), (5, 8)])


if __name__ == "__main__":
    unittest.main()
