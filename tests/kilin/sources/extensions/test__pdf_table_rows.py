"""Test how the lines of print in a table become its header and rows.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.sources.extensions._pdf_print import Box, Word, printed_page
from kilin.sources.extensions._pdf_table_rows import (
    MixedCellsError,
    UnclearTableError,
    cell_text,
    is_number,
    read_table,
    words_text,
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

FRAME = lines(706, 684, 600)


def _word(text: str, x: float, base: float = 700, size: float = 10) -> Word:
    """Return a word whose letters are half as wide as high.

    Parameters
    ----------
    text: str
        Its letters.
    x: float
        Where it begins.
    base: float, optional
        Height of its line. Defaults to 700.
    size: float, optional
        Size of its letters. Defaults to 10.

    Returns
    -------
    Word
        The word.

    """

    return Word(x, base, x + len(text) * size / 2, base + size, text, base,
                size, 0, 0)


class TestTextOfCells(unittest.TestCase):

    def test_spaces_as_the_print_has_them(self) -> None:
        for words, text in (
            ([("1.2", 0), ("(0.3)", 20)], "1.2 (0.3)"),
            ([("1.2", 0), ("a", 15, 703, 6)], "1.2a"),
            # A raised number over a lowered one.
            ([("7.1", 0), ("-0.2", 15, 697, 6), ("+0.3", 15, 704, 6)],
             "7.1+0.3 -0.2"),
            ([("7.1", 0), ("+0.3", 15, 704, 6), ("-0.2", 15.5, 697, 6)],
             "7.1+0.3 -0.2"),
            ([], ""),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    words_text(_word(*word) for word in words), text)

    def test_lines_of_a_cell(self) -> None:
        for lines_of_print, text in (
            ((), ""), (("", "Dye"), "Dye"), (("0.1–", "0.3"), "0.1–0.3"),
            (("dose-", "response", "curve"), "dose-response curve"),
            (("warm –", "or cold"), "warm – or cold"),
            (("-", "not measured"), "- not measured"),
        ):
            with self.subTest(text=text):
                self.assertEqual(cell_text(lines_of_print), text)

    def test_numbers(self) -> None:
        for text in ("7", "-0.35", "<0.001**", "69.4(9.0)", "12/34"):
            self.assertTrue(is_number([_word(text, 0)]), text)
        for text in ("", "Dye", "p-value1", "1" * 30, "n.a."):
            self.assertFalse(is_number([_word(text, 0)]), text)


class TestHeaders(unittest.TestCase):

    def _header(self, words, shapes=(), rows=ROWS[1:]) -> list[str]:
        """Return the header of a table with some rows."""

        table, = tables_of(
            [CAPTION, *words, *set_rows(rows, 660)], [*FRAME, *shapes],
        )
        self.assertTrue(table.endswith(written(rows)))
        return table.splitlines()[0].split(" | ")

    def test_headings_over_several_columns(self) -> None:
        """Give a heading to each column below it."""

        below = [(200, 688, "low"), (300, 688, "high")]
        rows = [(*row, row[1]) for row in ROWS[1:]]
        cases = {
            "a short line below it": (
                [(225, 698, "Dose of the dye"), *below],
                [(200, 696, 325, 696)], ROWS[1:],
                ["", "Dose of the dye low", "Dose of the dye high"],
            ),
            "its middle over the two columns": (
                [(243, 698, "Dose"), *below], [], ROWS[1:],
                ["", "Dose low", "Dose high"],
            ),
            "not over the third column": (
                [(243, 698, "Dose"), (400, 698, "Note"), *below], [], rows,
                ["", "Dose low", "Dose high", "Note"],
            ),
            "over one column": (
                [(200, 698, "Dose"), (300, 698, "Time"), *below], [],
                ROWS[1:], ["", "Dose low", "Time high"],
            ),
        }
        for name, (words, shapes, body, header) in cases.items():
            with self.subTest(heading=name):
                self.assertEqual(self._header(words, shapes, body), header)

    def test_heading_between_vertical_lines(self) -> None:
        words = [
            CAPTION, (80, 690, "Dye"), (210, 690, "Dose"),
            *[(x, y - 16, text) for x, y, text in set_rows(
                [("", "low", "high"), *ROWS[1:]], 690,
                lefts=(80, 200, 300),
            )],
        ]
        walls = [(190, 610, 190, 706), (290, 610, 290, 684)]
        table, = tables_of(
            words, [*lines(706, 684, 668, 652, 636, 610), *walls])
        self.assertEqual(table.splitlines()[0].split(" | "),
                         ["Dye", "Dose", "Dose"])

    def test_text_between_the_caption_and_the_table(self) -> None:
        """Do not take it for the first line of the header."""

        note = (72, 716, "In mg.")
        table, = tables_of(
            [(72, 740, CAPTION[2]), note, *set_rows(ROWS)],
            lines(706, 684, 636),
        )
        self.assertEqual(table, written(ROWS))

    def test_header_shaded_in_pieces(self) -> None:
        """Take the first row for a row, although no line stands above it."""

        table, = tables_of([CAPTION, *set_rows(ROWS, step=14)], [
            (72, 684, 200, 706, 0.8), (200, 695, 480, 706, 0.8),
            (200, 684, 480, 695, 0.8), (72, 656, 480, 670, 0.9),
            *lines(642),
        ])
        self.assertEqual(table, written(ROWS))

    def test_rows_of_numbers_are_no_header(self) -> None:
        rows = [("Dye", "Low", "High"), *(
            (f"Dye {n}", f"{n}.25", f"{n}.75") for n in range(8)
        )]
        for caption, gap in ((CAPTION, 4), ((72, 530, CAPTION[2]), 4)):
            table, = tables_of(
                [caption, *set_rows(rows)],
                lines(706, 684 - 16 * gap, 684 - 16 * 8),
            )
            self.assertEqual(table, written(rows))

    def test_a_frame_that_is_wider_than_the_table(self) -> None:
        """Find the end of the header by a line that is as long as the rows."""

        lefts = (72, 130, 190)
        table, = tables_of(
            [CAPTION, (146, 698, "Dose of it"),
             *set_rows([("Dye", "low", "high")], 688, lefts=lefts),
             *set_rows(ROWS[1:], 670, lefts=lefts)],
            [*lines(706, 632), *lines(684, right=215)],
        )
        self.assertEqual(table, written([
            ("Dye", "Dose of it low", "Dose of it high"), *ROWS[1:],
        ]))

    def test_header_of_several_lines_without_a_line_below_it(self) -> None:
        """Take a line that lacks headings of the next one for its part."""

        below = [("Dye", "low", "high"), *ROWS[1:]]
        for name, words, rows in (
            ("a heading over two columns", [(243, 698, "Dose")],
             [("Dye", "Dose low", "Dose high"), *ROWS[1:]]),
            ("a heading in two lines", [(300, 698, "Very")],
             [("Dye", "low", "Very high"), *ROWS[1:]]),
            ("a first row without numbers",
             set_rows([("Name", "Dose", "Dose")], 698),
             [("Name", "Dose", "Dose"), *below]),
        ):
            with self.subTest(first_line=name):
                table, = tables_of(
                    [CAPTION, *words, *set_rows(below, 688, step=12)],
                    lines(706, 640),
                )
                self.assertEqual(table, written(rows))
        # The first line lacks a heading, but few of the rows have numbers.
        rows = [("Dye", "Room", ""), ("Red", "dark", "warm"), ROWS[1],
                ("Blue", "clear", "cold"), ("Green", "dark", "cold")]
        table, = tables_of([CAPTION, *set_rows(rows)], lines(706, 620))
        self.assertEqual(table, written(rows))
        group = [below[0], ("Dyes in water", "", ""), *ROWS[1:]]
        table, = tables_of(
            [CAPTION, (243, 698, "Dose"), *set_rows(group, 688, step=12)],
            lines(706, 630),
        )
        self.assertEqual(table, written([
            ("Dye", "Dose low", "Dose high"), *group[1:],
        ]))

    def test_headings_of_groups_above_a_line(self) -> None:
        """Give them the columns above their own piece of the line."""

        lefts = (72, 160, 240, 320, 400)
        below = [("Dye", "low", "high", "low", "high")]
        rows = [(*row, *row[1:]) for row in ROWS[1:]]
        for name, line in {
            "one line, but not over the first column": [(125, 696, 480, 696)],
            "two pieces with a small gap": [
                (155, 696, 316, 696), (319.8, 696, 480, 696),
            ],
        }.items():
            # One heading stands in the middle, or both where a group begins.
            for dose, time in ((188, 347), (160, 320)):
                if len(line) == 1 and dose == 160:
                    continue
                with self.subTest(line=name, dose=dose):
                    table, = tables_of(
                        [CAPTION, (dose, 700, "Dose of it"),
                         (time, 700, "Time of it"),
                         *set_rows(below, 684, lefts=lefts),
                         *set_rows(rows, 664, lefts=lefts)],
                        [*lines(712, 678, 610), *line],
                    )
                    self.assertEqual(table, written([
                        ("Dye", "Dose of it low", "Dose of it high",
                         "Time of it low", "Time of it high"), *rows,
                    ]))

    def test_an_edge_of_a_shaded_area_inside_of_the_header(self) -> None:
        """Do not take it for the end, as a line would be."""

        lefts = (72, 180, 280, 400)
        rows = [(*row, row[1]) for row in ROWS[1:]]
        words = [
            CAPTION, *set_rows([("", "Low", "High", "")], 700, lefts=lefts),
            *set_rows([("Dye", "(n = 12)", "(n = 14)", "P < 0.05")], 684,
                      lefts=lefts),
            *set_rows(rows, 664, lefts=lefts),
        ]
        shaded = [(72, y, 480, y + 16, 0.8) for y in (660, 628)]
        table, = tables_of(words, [
            *lines(712, 612), (72, 697, 480, 735, 0.9), *shaded,
        ])
        self.assertEqual(table, written([
            ("Dye", "Low (n = 12)", "High (n = 14)", "P < 0.05"), *rows,
        ]))
        table, = tables_of(words, [*lines(712, 697, 612), *shaded])
        self.assertEqual(table, written([
            ("", "Low", "High", ""),
            ("Dye", "(n = 12)", "(n = 14)", "P < 0.05"), *rows,
        ]))

    def test_a_heading_in_two_lines_that_begin_at_the_same_place(self) -> None:
        """Do not take its first line for a heading over three columns."""

        words = [
            CAPTION, (250, 698, "Very long"), (72, 688, "Dye"),
            (160, 688, "low"), (250, 688, "time of it all"),
            (362, 688, "high"), *(
                word for number, (name, low, high) in enumerate(ROWS[1:])
                for word in set_rows([(name, low, high, low)],
                                     660 - 16 * number,
                                     lefts=(72, 160, 258, 362))
            ),
        ]
        table, = tables_of(words, FRAME)
        self.assertEqual(table.splitlines()[0].split(" | "),
                         ["Dye", "low", "Very long time of it all", "high"])

    def test_a_heading_with_a_wide_space(self) -> None:
        """Divide it only where each part stands above a value."""

        for start, header in (
            (270, ["Dye", "N", "(V - I) mean"]),
            (210, ["Dye", "N (V", "- I) mean"]),
        ):
            with self.subTest(start=start):
                table, = tables_of([
                    CAPTION, (72, 690, "Dye"), (190, 690, "N"),
                    (start, 690, "(V"), (start + 15, 690, "- I) mean"),
                    *set_rows(ROWS[1:], 660, lefts=(
                        72, 200, 330 if start == 270 else 232)),
                ], FRAME)
                self.assertEqual(
                    table.splitlines()[0].split(" | "), header)

    def test_header_above_the_first_line(self) -> None:
        """Read it whole, also if its last heading is wider than the rows."""

        wide = [("Dye", "Low", "High dose of it in the first room"), *ROWS[1:]]
        for rows, lefts in ((ROWS, (72, 200, 300)), (wide, (72, 130, 190))):
            with self.subTest(heading=rows[0][2]):
                table, = tables_of(
                    [(72, 740, CAPTION[2]),
                     *set_rows(rows[:1], 712, lefts=lefts),
                     *set_rows(rows[1:], 690, lefts=lefts)], lines(706, 640),
                )
                self.assertEqual(table, written(rows))

    def test_headings_that_stand_close_together(self) -> None:
        """Divide them where the cells of their columns begin."""

        rows = [("Dye", "Morning", "Evening"), *ROWS[1:]]
        table, = tables_of(
            [CAPTION, *set_rows(rows, lefts=(72, 160, 199))],
            lines(706, 684, 636),
        )
        self.assertEqual(table, written(rows))


class TestRows(unittest.TestCase):

    def _check(self, printed, rows, shapes=FRAME, top=690, step=12):
        """Set lines of print and compare the rows of the table."""

        table, = tables_of(
            [CAPTION, *(
                (x, y, text)
                for index, (gap, line) in enumerate(printed)
                for x, y, text in set_rows(
                    [line], top - step * index - sum(
                        other for other, _ in printed[:index + 1])
                )
            )], shapes,
        )
        self.assertEqual(table, written(rows))

    def test_empty_cells(self) -> None:
        rows = [ROWS[0], ("Red", "", "2.50"), ("Blue", "3.75", ""),
                ("Green", "5.25", "6.50"), ("", "7.25", "8.50")]
        table, = tables_of([CAPTION, *set_rows(rows)], lines(706, 684, 620))
        self.assertEqual(table, written(rows))

    def test_headings_of_groups(self) -> None:
        rows = [ROWS[0], ("Dyes that glow in warm water",), *ROWS[1:3],
                ("Others",), *ROWS[3:]]
        table, = tables_of([CAPTION, *set_rows(rows)], lines(706, 684, 604))
        self.assertEqual(table, written([
            (*row, "", "")[:3] for row in rows
        ]))

    def test_lines_that_go_on_with_a_row(self) -> None:
        first = (0, ROWS[0])
        for name, printed in {
            "a name in two lines, the second further to the right": [
                first,
                (8, ("Red dye", "1.25", "2.50")), (0, ("  of the sea",)),
                (0, ("Blue dye", "3.75", "4.50")), (0, ("  of the sky",)),
                (0, ("Green dye", "5.25", "6.50")), (0, ("  of the tree",)),
            ],
            "text of a cell in two lines, and rows that stand apart": [
                first, (8, ("Red dye", "1.25", "dark, then")),
                (0, ("", "", "warm")),
                (6, ("Blue dye", "3.75", "dark, then")), (0, ("", "", "cold")),
                (6, ("Green dye", "5.25", "dark, then")),
                (0, ("", "", "warm")),
            ],
        }.items():
            with self.subTest(rows=name):
                rows = []
                for _, line in printed:
                    if line[0].startswith("  ") or not line[0]:
                        rows[-1] = [
                            " ".join(filter(None, (old, new.strip())))
                            for old, new in zip(rows[-1], (*line, "", ""))
                        ]
                    else:
                        rows.append(list(line))
                moved = [
                    (gap, line) if not line[0].startswith("  ")
                    else (gap, (line[0],)) for gap, line in printed
                ]
                self._check(moved, rows)

    def test_a_printed_line_ends_each_row(self) -> None:
        words = [
            CAPTION, *set_rows(ROWS[:1]),
            (72, 672, "Red dye"), (200, 672, "1.25"), (300, 672, "2.50"),
            (72, 660, "Sea water"), (200, 660, "(1.15,"),
            (300, 660, "in oil,"), (200, 648, "1.35)"), (300, 648, "warm"),
            (72, 628, "Blue dye"), (200, 628, "3.75"), (300, 628, "4.50"),
            (72, 616, "of the sky"),
            (72, 596, "Green dye"), (200, 596, "0.75"), (300, 596, "in oil,"),
            (72, 584, "extract"), (200, 584, "in water"), (300, 584, "5.50"),
        ]
        table, = tables_of(words, lines(706, 684, 642, 610, 578))
        self.assertEqual(table, written([
            ROWS[0],
            ("Red dye Sea water", "1.25 (1.15, 1.35)", "2.50 in oil, warm"),
            ("Blue dye of the sky", "3.75", "4.50"),
            ("Green dye extract", "0.75 in water", "in oil, 5.50"),
        ]))

    def test_rows_of_a_group_between_two_lines(self) -> None:
        """Take "–" for a minus if the other cells have new numbers too."""

        rows = [("Dye", "Room", "Change", "Error", "Ratio", "P")]
        for number, name in enumerate(("Red", "Blue", "Green"), 1):
            rows += [
                (name, "warm", f"0.{number}5", f"0.0{number}", "3.45", "0.01"),
                ("", "cold", f"–0.{number}2", f"0.2{number}", "–1.25", "0.15"),
            ]
        table, = tables_of(
            [CAPTION, *set_rows(rows, lefts=(72, 130, 200, 270, 340, 410))],
            lines(706, 684, 652, 620, 588),
        )
        self.assertEqual(table, written(rows))

    def test_intervals_below_their_values(self) -> None:
        printed, rows = [ROWS[0]], [ROWS[0]]
        for name, low, high in ROWS[1:]:
            printed += [
                (name, low, high), ("", "(1.15,", "[2.40–"),
                ("", "8.35)", "8.60]"),
            ]
            rows.append((name, f"{low} (1.15, 8.35)", f"{high} [2.40–8.60]"))
        table, = tables_of(
            [CAPTION, *set_rows(printed, step=12)], lines(706, 684, 575))
        self.assertEqual(table, written(rows))
        # A name with a bracket is another row.
        rows = [("Dye", "Tracer", "Dose")]
        for number, (name, dose, _) in enumerate(ROWS[1:]):
            rows += [(name, f"[11C]P9{number}", dose),
                     ("", f"[18F]T8{number}", "")]
        table, = tables_of(
            [CAPTION, *set_rows(rows, step=12)], lines(706, 684, 610))
        self.assertEqual(table, written(rows))

    def test_a_name_that_goes_on_in_the_next_line(self) -> None:
        """Join its lines if a sign shows that they belong together."""

        others = [*ROWS[2:], ("Black", "7.25", "8.50")]
        for sign, first, second, joined in (
            ("a hyphen", ("Red deep-", "1.25", "2.50"), ("Water dye",),
             ("Red deep-Water dye", "1.25", "2.50")),
            ("an open bracket", ("Red (Sea", "1.25", "2.50"), ("Water) dye",),
             ("Red (Sea Water) dye", "1.25", "2.50")),
            ("a small letter", ("Red dye of", "It was dark", "2.50"),
             ("the sea", "but not warm"),
             ("Red dye of the sea", "It was dark but not warm", "2.50")),
            ("a small letter and no value", ("Red", "1.25", "2.50"), ("dye",),
             ("Red dye", "1.25", "2.50")),
            ("a whole line in brackets", ("Red", "1.25", "2.50"),
             ("(From the sea)",), ("Red (From the sea)", "1.25", "2.50")),
        ):
            with self.subTest(sign=sign):
                self._check(
                    [(0, row) for row in (ROWS[0], first, second, *others)],
                    [ROWS[0], joined, *others],
                )

    def test_names_with_small_letters_that_are_rows(self) -> None:
        """Expect a text of several words above, and capitals elsewhere."""

        for rows in (
            [ROWS[0], ("Red", "dark", "warm"), ("acid", "clear", "cold"),
             *ROWS[2:], ("Black", "7.25", "8.50")],
            [("dye", "low", "high"), ("red dye of the sea", "1.25", "2.50"),
             ("others", "", ""), ("blue dye of the sky", "3.75", "4.50"),
             ("green", "5.25", "6.50")],
        ):
            with self.subTest(names=rows[1][0]):
                self._check([(0, row) for row in rows], rows)

    def test_names_of_several_lines_in_rows_that_stand_apart(self) -> None:
        printed, rows = [(0, ROWS[0])], [ROWS[0]]
        for name, low, high in ROWS[1:]:
            printed += [
                (8, (f"{name} dye;", low, high)),
                (0, ("Kept in a room", "Clear in")),
                (0, ("Below the sea", "Water")),
                (0, ("All the time",)),
            ]
            rows.append((
                f"{name} dye; Kept in a room Below the sea All the time",
                f"{low} Clear in Water", high,
            ))
        self._check(printed, rows, lines(706, 684, 500))

    def test_numbers_below_texts_begin_another_row(self) -> None:
        for name, rows in {
            "headings inside of the table, and names further to the right": [
                ROWS[0], ("Age", "Number", "Mean"),
                ("  Below 50", "10", "3.25"), ("  Above 50", "22", "8.50"),
            ],
            "values of two sides": [
                ("Area", "Left", "Error", "Right"),
                ("Red area", "–", "–", "1.25"), ("", "2.50", "0.25", "–"),
                ("Blue area", "–", "–", "3.75"), ("", "4.50", "0.75", "–"),
            ],
        }.items():
            with self.subTest(rows=name):
                self._check([(0, row) for row in rows], [
                    [cell.strip() for cell in row] for row in rows
                ])

    def test_a_value_that_goes_on_in_the_next_line(self) -> None:
        rows = [ROWS[0], *((name, f"{low} (0.01–", f"{high} (0.02–")
                           for name, low, high in ROWS[1:])]
        ends = ("", "0.95)", "0.97)")
        table, = tables_of(
            [CAPTION, *set_rows([
                rows[0], rows[1], ends, rows[2], ends, rows[3], ends,
            ])], lines(706, 684, 652, 620, 588),
        )
        self.assertEqual(table, written([ROWS[0], *(
            (name, f"{low} (0.01–0.95)", f"{high} (0.02–0.97)")
            for name, low, high in ROWS[1:]
        )]))

    def test_last_row_goes_on_in_further_lines(self) -> None:
        printed = [(0, ROWS[0]), (4, ("Red dye", "1.25", "It was dark in"))]
        for name in ("Blue", "Green"):
            printed += [
                (0, ("", "", "the first room.")),
                (0, (f"{name} dye", "3.75", "It was dark in")),
            ]
        printed += [(0, ("", "", "the first and")), (0, ("", "", "the last."))]
        rows = [
            ROWS[0], ("Red dye", "1.25", "It was dark in the first room."),
            ("Blue dye", "3.75", "It was dark in the first room."),
            ("Green dye", "3.75", "It was dark in the first and the last."),
        ]
        # The lines are far from each other, or each has its own shaded area.
        for step, shapes in (
            (18, lines(706, 684, 530)),
            (12, [
                (72, 686 - 12 * n, 480, 698 - 12 * n, 0.8 + 0.1 * (n % 2))
                for n in range(9)
            ]),
        ):
            with self.subTest(step=step):
                self._check([
                    (gap if step == 18 else 0, line) for gap, line in printed
                ], rows, shapes, step=step)

    def test_notes_below_the_rows_stay_outside(self) -> None:
        notes = [
            (72, 624, "The dyes were measured on three days, and all of these "
                      "are means."),
            (72, 612, "The first room was warm, and the other one was cold "
                      "at that time."),
        ]
        for shapes in (lines(706, 684, 604), lines(706, 684, 636, 604)):
            with self.subTest(shapes=len(shapes)):
                text = tables_of([CAPTION, *set_rows(ROWS), *notes], shapes)
                self.assertEqual(text, [written(ROWS)])

    def test_notes_in_two_columns_below_the_rows(self) -> None:
        rows = [("Dye", "Low", "High", "Mean", "Error"), *(
            (f"Dye {n}", f"{n}.25", f"{n}.75", f"{n}.50", "0.05")
            for n in range(12)
        )]
        words = [CAPTION, *set_rows(rows, lefts=(72, 150, 220, 290, 360)), *(
            word for height in (480, 468) for word in (
                (72, height, "a The dyes were measured on two"),
                (250, height, "b The room was warm on the last"),
            )
        )]
        # The last line stands above the notes, or higher.
        for height in (492, 668):
            with self.subTest(line=height):
                table, = tables_of(words, lines(706, 684, height, 460))
                self.assertEqual(table, written(rows))


class TestRefusedTables(unittest.TestCase):

    def test_why_a_frame_is_refused(self) -> None:
        text = ("This sentence goes over almost all of the width of the frame "
                "of the table.")
        stacked = [
            word for n in range(4) for word in (
                (72, 692 - 16 * n, "alpha"), (74, 690 - 16 * n, "beta"),
                (200, 690 - 16 * n, "gamma"),
            )
        ]
        # A long word closes the strip between the first two columns of values.
        joined = [
            (72, 642, "Dye"), (190, 642, "fluorescein-isothiocyanate"),
            (340, 642, "1.5"), *(
                word for n, (name, low, high) in enumerate(ROWS[1:])
                for word in (
                    (72, 690 - 16 * n, name), (200, 690 - 16 * n, low),
                    (232, 690 - 16 * n, high), (340, 690 - 16 * n, low),
                )
            ),
        ]
        sparse = [
            *set_rows(ROWS[:2]),
            *[(72, 658 - 16 * n, f"Another dye {n}") for n in range(4)],
        ]
        for words, error, reason in (
            (set_rows(ROWS[:1]), UnclearTableError, "few words"),
            (set_rows([("Name of dye", "Dose in mg"), ("Red dye", "2.5 mg")]),
             UnclearTableError, "few rows"),
            (sparse, UnclearTableError, "few cells"),
            ([(72 + 20 * n, 690 - 12 * m, "x") for n in range(5)
              for m in range(4)], UnclearTableError, "turned text"),
            ([(72, 690 - 12 * n, text) for n in range(6)],
             UnclearTableError, "running text"),
            ([(72, 690 - 12 * n, f"Dye {n}") for n in range(6)],
             UnclearTableError, "no columns"),
            (stacked, MixedCellsError, "formulas"),
            (joined, MixedCellsError, "several numbers"),
        ):
            with self.subTest(reason=reason):
                page = printed_page(read_page(
                    words, lines(684) if reason == "few rows" else ()))
                with self.assertRaisesRegex(error, reason):
                    read_table(page, Box(72, 600, 480, 706), page.words())


if __name__ == "__main__":
    unittest.main()
