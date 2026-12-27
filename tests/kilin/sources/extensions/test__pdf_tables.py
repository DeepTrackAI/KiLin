"""Test how the tables of a PDF page are written row by row.

Each test sets a page with invented text: words with their places, lines and
shaded areas.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest
from unittest.mock import patch

from kilin.sources.extensions import _pdf_tables
from kilin.sources.extensions._pdf_layout import page_text
from kilin.sources.extensions._pdf_tables import (
    lines_with_tables,
    text_with_tables,
)
from tests.kilin.sources.extensions._table_support import (
    CAPTION,
    ROWS,
    lines,
    read_page,
    set_rows,
    tables_of,
    written,
)


def _mixed_rows() -> list[tuple[str, ...]]:
    """Return rows with several numbers in a cell, as if columns were lost.

    Returns
    -------
    list[tuple[str, ...]]
        Their cells, the header first.

    """

    return [ROWS[0], *(
        (name, f"{low} (0.5) {high} (0.7)", low)
        for name, low, high in ROWS[1:]
    )]


class TestTablesOfAPage(unittest.TestCase):

    def test_rows_behind_the_caption(self) -> None:
        """Write what pdfminer gives column by column."""

        before = (72, 760, "We measured all of the dyes.")
        after = (72, 560, "They did not differ in the end.")
        page = read_page(
            [before, CAPTION, *set_rows(ROWS), after],
            lines(706, 684, 636),
        )
        self.assertNotIn(written(ROWS), page_text(page))
        self.assertEqual(
            text_with_tables(page),
            f"{before[2]}\n\n{CAPTION[2]}\n\n{written(ROWS)}\n\n{after[2]}"
            "\n\n",
        )

    def test_the_same_text_line_by_line(self) -> None:
        page = read_page([CAPTION, *set_rows(ROWS)], lines(706, 684, 636))
        found = lines_with_tables(page)
        self.assertEqual("".join(text for _, text in found),
                         text_with_tables(page).removesuffix("\n"))
        # A table stands where its caption ends.
        self.assertEqual([box for box, _ in found], [found[0][0]] * 2)

    def test_lines_and_areas_that_show_a_table(self) -> None:
        inside = [(x, 636, x, 706) for x in (190, 290)]
        for name, shapes in {
            "three lines": lines(706, 684, 636),
            "a line below each row": lines(706, 684, 668, 652, 636),
            "double lines": lines(708, 706, 684, 638, 636),
            "lines in pieces": [
                line for start in (72, 208, 344)
                for line in lines(706, 684, 636, left=start,
                                   right=start + 136)
            ],
            "all lines": [
                *lines(706, 684, 668, 652, 636), *inside,
                (72, 636, 72, 706), (480, 636, 480, 706),
            ],
            "one line below the header and one beside the names": [
                *lines(684), (190, 636, 190, 706),
            ],
            "shaded rows": [
                (72, 684, 480, 706, 0.8), (72, 652, 480, 668, 0.9),
                *lines(636),
            ],
            "a shaded area for each cell": [
                (left, low, right, high, gray)
                for low, high, gray in (
                    (684, 706, 0.8), (668, 684, 0.9), (652, 668, 0.8),
                    (636, 652, 0.9),
                )
                for left, right in ((72, 200), (200, 300), (300, 480))
            ],
            "thin areas as lines": [
                (72, height, 480, height + 1, 0) for height in (706, 684, 636)
            ],
        }.items():
            with self.subTest(shapes=name):
                self.assertEqual(
                    tables_of([CAPTION, *set_rows(ROWS)], shapes),
                    [written(ROWS)],
                )

    def test_places_beside_a_caption(self) -> None:
        shapes = lines(706, 684, 636)
        for name, caption in {
            "above the table": [CAPTION],
            "below the table": [(72, 618, CAPTION[2])],
            "below the table, without a title": [(72, 618, "TABLE IV")],
            "with its title in another line": [
                (72, 732, "TABLE IV"), (72, 718, "Doses of the dyes"),
            ],
        }.items():
            with self.subTest(place=name):
                self.assertEqual(
                    tables_of([*caption, *set_rows(ROWS)], shapes),
                    [written(ROWS)],
                )
        beside = [
            (220 if x == 72 else x + 90, y, text)
            for x, y, text in set_rows(ROWS)
        ]
        self.assertEqual(
            tables_of([(72, 698, "Table 1. Doses."), *beside],
                      lines(706, 684, 636, left=220, right=560)),
            [written(ROWS)],
        )

    def test_captions_that_are_narrower_than_the_table(self) -> None:
        """Take the title, or the rest of the line, as a part of them."""

        rows = [(x + 120, y, text) for x, y, text in set_rows(ROWS)]
        for name, caption in {
            "the title below it": [
                (72, 742, "Table 1"), (100, 720, "Doses of the dyes in 2020"),
            ],
            "the rest of its line": [
                (72, 720, "Table 1. Doses"),
                (151, 720, "of the dyes in the first room"),
            ],
        }.items():
            with self.subTest(caption=name):
                self.assertEqual(
                    tables_of([*caption, *rows],
                              lines(706, 684, 636, left=190, right=540)),
                    [written(ROWS)],
                )

    def test_a_table_without_a_line_at_its_end(self) -> None:
        for shapes in (lines(706, 684), ()):
            for top in (620, 600):
                with self.subTest(shapes=len(shapes), text=top):
                    text = [
                        (72, top - 12 * n, "This text goes over all of the "
                         "columns of the table, and it is not a part of it.")
                        for n in range(3)
                    ]
                    self.assertEqual(
                        tables_of([CAPTION, *set_rows(ROWS), *text], shapes),
                        [written(ROWS)],
                    )

    def test_the_last_row_below_a_shaded_one(self) -> None:
        """Expect no line at the end if the table goes on on the next page."""

        rows = [*ROWS, ("Black", "7.25", "8.50")]
        shapes = [*lines(706, 684), *(
            (72, y, 480, y + 16, 0.8) for y in (668, 636)
        )]
        for name, below, line, count in (
            ("nothing", [], (), 5),
            ("a short note", [(72, 610, "In mg.")], (), 5),
            ("text over the columns", [
                word for n in range(6) for word in (
                    (72, 610 - 16 * n, "All doses were measured in the room"),
                    (400, 610 - 16 * n, "of all."),
                )
            ], (), 5),
            ("another table", set_rows([ROWS[1]], 596), (), 5),
            ("a row below the line at the end", [], lines(636), 4),
        ):
            with self.subTest(below=name):
                self.assertEqual(
                    tables_of([CAPTION, *set_rows(rows), *below],
                              [*shapes, *line]), [written(rows[:count])],
                )
        words = set_rows(rows[:1]) + [
            word for number, row in enumerate(rows[1:], 1)
            for word in set_rows(
                [row, ("", "in the", "in the"), ("", "room", "")],
                706 - 40 * number, step=12,
            )
        ]
        table, = tables_of([CAPTION, *words], [
            *lines(706, 684), *(
                (72, y, 480, y + 44, 0.8) for y in (636, 556)
            ),
        ])
        self.assertEqual(table, written([rows[0], *(
            (name, f"{low} in the room", f"{high} in the")
            for name, low, high in rows[1:]
        )]))

    def test_a_table_without_lines_wider_than_its_caption(self) -> None:
        """Take the texts beside it that stand on its lines of print."""

        rows = [(*row, row[2].replace("5", more), row[1].replace("5", more))
                for row, more in zip(ROWS, "5678")]
        for start in (72, 180):
            with self.subTest(caption=start):
                table, = tables_of([
                    (start, 720, CAPTION[2]),
                    *set_rows(rows, lefts=(72, 185, 250, 330, 400)),
                ])
                self.assertEqual(table, written(rows))

    def test_what_stands_beside_a_table_without_lines(self) -> None:
        left, right = (
            [(start, 720, f"Table {number}. Doses of dyes in the room."),
             *set_rows(ROWS, lefts=(start, start + 58, start + 108))]
            for number, start in ((1, 72), (2, 320))
        )
        for name, words in {
            "another table": right,
            "the next column of the page": [
                (320, 690 - 16 * n, "This text belongs to the next column of")
                for n in range(4)
            ],
            "the numbers of a figure": [
                (320, 695 - 7 * n, f"{n}.0") for n in range(8)
            ],
        }.items():
            with self.subTest(beside=name):
                self.assertEqual(
                    tables_of([*left, *words]),
                    [written(ROWS)] * (1 + (words is right)),
                )

    def test_several_tables_of_one_caption(self) -> None:
        other = (("Dye", "Cold", "Warm", "Hot"), ("Red", "7.5", "8.5", "9.5"),
                 ("Blue", "10.5", "11.5", "12.5"))
        self.assertEqual(
            tables_of(
                [CAPTION, *set_rows(ROWS),
                 *set_rows(other, 610, lefts=(110, 200, 270, 340))],
                [*lines(706, 684, 636),
                 *lines(626, 604, 572, left=100, right=390)],
            ), [written(ROWS), written(other)],
        )

    def test_two_tables_with_a_line_between_them(self) -> None:
        """Read them apart, because their columns do not fit together."""

        many, few = (
            [("Dye", *(f"Day {n}" for n in range(count))), *(
                (name, *(f"{n}.{number}{more}" for n in range(count)))
                for number, name in enumerate(("Red", "Blue", "Green"), 1)
            )] for count, more in ((6, ""), (3, " (0.05 to 0.25)"))
        )
        lefts = {7: (72, 130, 180, 230, 280, 330, 380), 4: (72, 130, 240, 350)}
        below = (72, 548, CAPTION[2])
        for caption, upper, lower in (
            (CAPTION, many, few), (below, few, many),
        ):
            with self.subTest(caption=caption[1]):
                self.assertEqual(set(tables_of(
                    [caption, *set_rows(upper, lefts=lefts[len(upper[0])]),
                     *set_rows(lower, 620, lefts=lefts[len(lower[0])])],
                    lines(706, 684, 636, 614, 566),
                )), {written(many), written(few)})

    def test_a_further_table_that_is_almost_as_wide(self) -> None:
        self.assertEqual(
            tables_of(
                [CAPTION, *set_rows(ROWS),
                 *set_rows(ROWS, 610, lefts=(110, 210, 310))],
                [*lines(706, 684, 636),
                 *lines(626, 604, 556, left=90, right=460)],
            ), [written(ROWS)] * 2,
        )

    def test_each_caption_with_its_own_table_below_it(self) -> None:
        other = [(name, high, low) for name, low, high in ROWS]
        self.assertEqual(
            tables_of(
                [CAPTION, *set_rows(ROWS),
                 (72, 616, "Table 2. Doses of the dyes in the other room."),
                 *set_rows(other, 586)],
                lines(706, 684, 636, 602, 580, 532),
            ), [written(ROWS), written(other)],
        )

    def test_one_table_between_two_captions(self) -> None:
        """Give it to the caption beside which it stands."""

        other = (72, 596, "Table 2. Doses of the dyes in the other room.")
        page = read_page(
            [CAPTION, *set_rows(ROWS), other], lines(706, 684, 636))
        self.assertEqual(
            text_with_tables(page),
            f"{CAPTION[2]}\n\n{written(ROWS)}\n\n{other[2]}\n\n",
        )

    def test_two_tables_side_by_side(self) -> None:
        """Take each table with its own caption."""

        right = [(x + 240 - 0.5 * (x - 72), y, text.replace("5", "8"))
                 for x, y, text in set_rows(ROWS)]
        left = [(72 + 0.5 * (x - 72), y, text)
                for x, y, text in set_rows(ROWS)]
        first, second = tables_of(
            [(72, 720, "Table 1. Doses in one."), *left,
             (312, 720, "Table 2. Doses in two."), *right],
            [*lines(706, 684, 636, right=280),
             *lines(706, 684, 636, left=312, right=520)],
        )
        self.assertEqual(first, written(ROWS))
        self.assertEqual(second, written(ROWS).replace("5", "8"))


class TestWhatIsNoTable(unittest.TestCase):

    def _check_unchanged(self, words, shapes=()):
        """Expect the text as pdfminer writes it."""

        page = read_page(words, shapes)
        self.assertEqual(text_with_tables(page), page_text(page))

    def test_without_a_caption(self) -> None:
        for text in ("Doses of the dyes.", "Figure 1. Doses of the dyes.",
                     "Tables are useful."):
            with self.subTest(text=text):
                self._check_unchanged(
                    [(72, 720, text), *set_rows(ROWS)], lines(706, 684, 636),
                )

    def test_words_without_a_line_near_the_caption(self) -> None:
        """Expect no table where the lines belong to something else."""

        self._check_unchanged([CAPTION, *set_rows(ROWS)], lines(600, 560))
        self._check_unchanged([CAPTION], lines(706))

    def test_a_sentence_that_names_a_table(self) -> None:
        self._check_unchanged(
            [(72, 732, "The doses of all of the dyes are shown in"),
             (72, 720, "Table 1 and in the text below it."), *set_rows(ROWS)],
            lines(706, 684, 636),
        )

    def test_text_between_two_lines(self) -> None:
        left = "This text stands in two columns, and it"
        right = "is no table although it has lines and"
        formula = [
            word for n in range(5) for word in (
                (100, 692 - 16 * n, "alpha"), (102, 690 - 16 * n, "beta"),
                (200, 690 - 16 * n, "= 5.1"), (300, 690 - 16 * n, "= 7.2"),
            )
        ]
        upwards = [
            (100 + 40 * column, 690 - 12 * row, letter)
            for column in range(5)
            for row, letter in enumerate("doses")
        ]
        for name, words in {
            "two columns of text": [
                (x, 690 - 12 * n, text) for n in range(8)
                for x, text in ((72, left), (290, right))
            ],
            "formulas": formula, "text printed upwards": upwards,
            "few words": set_rows(ROWS[:1]),
            "one column": [(72, 690 - 16 * n, f"Dye {n}") for n in range(6)],
        }.items():
            with self.subTest(words=name):
                self._check_unchanged([CAPTION, *words], lines(706, 580))

    def test_a_table_that_is_cut_or_mixed_up(self) -> None:
        wide = _mixed_rows()
        # The lines end inside of the last column.
        rows = [(*row, "a cell of many words") for row in ROWS]
        self._check_unchanged(
            [CAPTION, *set_rows(rows, lefts=(72, 160, 240, 320))],
            lines(706, 684, 636, right=370),
        )
        self._check_unchanged(
            [CAPTION, *set_rows(wide, lefts=(72, 160, 340))],
            lines(706, 684, 636),
        )

    def test_a_table_that_is_clear_only_in_part(self) -> None:
        """Do not write one half of the numbers without the other."""

        lefts = (72, 160, 340)
        mixed = [*_mixed_rows(), *_mixed_rows()[1:]]
        self._check_unchanged(
            [CAPTION, *set_rows(ROWS, lefts=lefts),
             *set_rows(mixed, 620, lefts=lefts)], lines(706, 636, 520),
        )
        self._check_unchanged(
            [*set_rows(mixed, lefts=lefts), *set_rows(ROWS, 576, lefts=lefts),
             (72, 500, CAPTION[2])], lines(706, 592, 570, 522),
        )

    def test_a_page_with_an_unusual_table(self) -> None:
        """Keep the usual text if reading a table fails."""

        words, shapes = [CAPTION, *set_rows(ROWS)], lines(706, 684, 636)
        with patch.object(_pdf_tables, "read_table", side_effect=IndexError):
            self._check_unchanged(words, shapes)


if __name__ == "__main__":
    unittest.main()
