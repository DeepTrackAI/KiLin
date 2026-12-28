"""Test how words become lines of print, and how the columns are found.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Sequence
import unittest

from kilin.sources.extensions._pdf_columns import (
    Columns,
    Strip,
    base,
    find_strips,
    free_strips,
    pieces,
    print_lines,
    span,
)
from kilin.sources.extensions._pdf_print import Upright, Word


def _word(text: str, x: float, height: float = 700, size: float = 10) -> Word:
    """Return a word whose letters are half as wide as high.

    Parameters
    ----------
    text: str
        Its letters.
    x: float
        Where it begins.
    height: float, optional
        Height of the line on which it stands. Defaults to 700.
    size: float, optional
        Size of its letters. Defaults to 10.

    Returns
    -------
    Word
        The word.

    """

    return Word(x, height, x + len(text) * size / 2, height + size, text,
                height, size, 0, 0)


def _line(*words: tuple) -> list[Word]:
    """Return a line of print.

    Parameters
    ----------
    *words: tuple
        Text and place of each word.

    Returns
    -------
    list[Word]
        The words.

    """

    return [_word(*word) for word in words]


def _texts(lines: Sequence[Sequence[Word]]) -> list[list[str]]:
    """Return the text of words.

    Parameters
    ----------
    lines: Sequence[Sequence[Word]]
        Lines, or cells.

    Returns
    -------
    list[list[str]]
        The texts.

    """

    return [[word.text for word in line] for line in lines]


class TestLinesOfPrint(unittest.TestCase):

    def test_words_on_the_same_line(self) -> None:
        for words, lines in (
            # A raised and a lowered sign right beside a word.
            ([("dose", 0, 700), ("a", 20, 704, 6), ("CO", 50, 700),
              ("2", 60, 698, 6)], [["dose", "a", "CO", "2"]]),
            # Another font, a little higher.
            ([("Dye", 0, 700), ("Mean", 60, 702)], [["Dye", "Mean"]]),
            # A small text that stands alone is no raised sign.
            ([("Dye", 0, 700), ("note", 90, 706, 6)], [["note"], ["Dye"]]),
            # A label in the middle of two lines.
            ([("Dye", 0, 700), ("low", 60, 705), ("high", 60, 690)],
             [["Dye", "low"], ["high"]]),
            ([("low", 60, 705), ("dose", 60, 700)], [["low"], ["dose"]]),
        ):
            with self.subTest(words=words):
                self.assertEqual(
                    _texts(print_lines(_word(*word) for word in words)), lines)

    def test_place_of_a_line(self) -> None:
        line = _line(("dose", 0), ("a", 20, 704, 6), ("mean", 40, 701))
        self.assertEqual(span(line), (0, 60))
        self.assertEqual(base(line), 700.5)

    def test_pieces_end_at_wide_spaces(self) -> None:
        line = _line(("Low", 0), ("dose", 18), ("High", 50), ("dose", 73))
        self.assertEqual(_texts(pieces(line)),
                         [["Low", "dose"], ["High", "dose"]])
        self.assertEqual(len(pieces(line, 0.2)), 4)
        self.assertEqual(len(pieces(line, 3)), 1)


class TestStrips(unittest.TestCase):

    def _strips(self, *lines, header=()) -> list[tuple[int, int]]:
        """Return the places of the strips, rounded to points."""

        return [
            (round(strip.x0), round(strip.x1)) for strip in free_strips(
                [_line(*line) for line in lines],
                [_line(*line) for line in header], 0, 200, 10,
            )
        ]

    def test_strips_between_the_words(self) -> None:
        rows = [(("Dye", 0), ("1.5", 60), ("2.5", 120))] * 2
        self.assertEqual(self._strips(*rows), [(16, 60), (76, 120)])
        # One row alone can be any text, unless the header has the same gaps.
        self.assertEqual(self._strips(rows[0]), [])
        self.assertEqual(self._strips(rows[0], header=rows[:1]),
                         [(16, 60), (76, 120)])

    def test_lines_that_say_nothing_or_little(self) -> None:
        rows = [(("Dye", 0), ("1.5", 60), ("2.5", 120))] * 5
        heading = (("a heading over all of the columns", 0),)
        self.assertEqual(len(self._strips(*rows, heading)), 2)
        # One of six rows can have a long name.
        name = (("a long name of one dye", 0), ("2.5", 120))
        self.assertEqual(len(self._strips(*rows, name)), 2)
        self.assertEqual(len(self._strips(*rows, name, name)), 1)

    def test_a_cell_that_stands_free_is_no_strip(self) -> None:
        rows = [(("Dye", 0), ("2.5", 120))] * 8
        middle = (("Dye", 0), ("1.5", 60), ("2.5", 120))
        self.assertEqual(self._strips(*rows, middle), [(16, 60), (76, 120)])

    def test_printed_lines_divide_columns(self) -> None:
        lines = [_line(("Dye", 5), ("1.5", 60), ("2.5", 120))] * 3
        whole = Upright(100, ((640, 700),))
        short = Upright(150, ((690, 700),))
        strips = find_strips(
            lines, [], (0, 200), 10, [whole, short], (640, 700),
        )
        self.assertEqual([strip.printed for strip in strips],
                         [((640, 700),), None])
        self.assertEqual(round(strips[1].x1), 60)
        # Between two lines that are close together is no column.
        double = find_strips(
            lines, [], (0, 200), 10,
            [Upright(95, whole.pieces), Upright(105, whole.pieces)],
            (640, 700),
        )
        self.assertEqual(len(double), 3)


class TestColumns(unittest.TestCase):

    def setUp(self) -> None:
        """Set two rows with three columns, at 0, 60 and 120."""

        rows = [_line(("Dye", 0), ("1.55", 60), ("2.55", 120))] * 2
        strips = [Strip(20, 58), Strip(82, 118)]
        self.columns = Columns(strips, (0, 200), 10, rows)

    def test_cells_of_a_line(self) -> None:
        for words, cells, one_text in (
            ([("Red", 0), ("1.5", 62), ("7", 130)],
             [["Red"], ["1.5"], ["7"]], False),
            ([("Red", 0), ("7", 130)], [["Red"], [], ["7"]], False),
            # One text over several columns.
            ([("Dyes", 0), ("that", 23), ("glow", 46), ("warm", 69)],
             [["Dyes", "that", "glow", "warm"], [], []], True),
            # A long text begins in its column.
            ([("Red", 0), ("not", 60), ("measured", 78), ("yet", 121)],
             [["Red"], ["not", "measured", "yet"], []], False),
            # Two cells that almost touch.
            ([("Red", 0), ("1.555555", 60), ("2.5", 105)],
             [["Red"], ["1.555555"], ["2.5"]], False),
        ):
            with self.subTest(words=words):
                found = self.columns.cells(_line(*words))
                self.assertEqual((_texts(found[0]), found[1]),
                                 (cells, one_text))

    def test_where_the_cells_of_a_column_stand(self) -> None:
        rows = [_line(("Dye", 0), ("1.55", 60))] * 2
        marks = Columns(
            [Strip(20, 58), Strip(82, 118)], (0, 200), 10, rows,
        ).marks
        self.assertEqual([mark[0] for mark in marks], [0, 60, None])

    def test_headings_of_the_columns(self) -> None:
        for words, headings in (
            ([("Low", 60), ("dose", 78)], [(["Low", "dose"], 1)]),
            # A wide space at a strip if both stand above the cells of a
            # column, and a usual one if they stand as the cells do.
            ([("Low", 60), ("High", 105)], [(["Low"], 1), (["High"], 2)]),
            ([("Low", 60), ("High", 95)], [(["Low", "High"], 1)]),
            ([("Low-dosage", 60), ("High", 113)],
             [(["Low-dosage", "High"], 1)]),
            ([("Low-dosages", 60), ("High", 120)],
             [(["Low-dosages"], 1), (["High"], 2)]),
        ):
            with self.subTest(words=words):
                self.assertEqual([
                    ([word.text for word in part], column) for part, column
                    in self.columns.headings(_line(*words), 703)
                ], headings)

    def test_a_printed_line_divides_at_its_height(self) -> None:
        columns = Columns(
            [Strip(50, 50, ((690, 710),))], (0, 100), 10,
            [_line(("Dye", 0), ("1.5", 60))],
        )
        line = _line(("doses", 20), ("low", 52))
        self.assertTrue(columns.has_wall(0, 700))
        self.assertFalse(columns.has_wall(0, 720))
        self.assertEqual(_texts(columns.cells(line)[0]), [["doses"], ["low"]])
        self.assertEqual(len(columns.headings(line, 700)), 2)
        self.assertEqual(len(columns.headings(line, 720)), 1)


if __name__ == "__main__":
    unittest.main()
