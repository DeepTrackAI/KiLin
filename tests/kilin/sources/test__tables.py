"""Test how tables are written as text, and found again in it.

The text has a line for each row, as the readers of KíLín write it, or is a
Markdown file with tables of its author.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import re
import unittest

from kilin.chunking import chunk_source_units
from kilin.sources._tables import (
    find_tables,
    table_text,
    with_table_parts,
)
from kilin.sources.sources import SourceUnit

TABLE = """Variable | Control | Treated
Women |  |
Age | 45.2 | 47.1
 | 0.8 | 0.9
Men |  |
Age | 50.2 |
"""


def _rows(text: str) -> list[list[tuple[str, str]]]:
    """Return the rows of the tables in a text.

    Parameters
    ----------
    text: str
        The text.

    Returns
    -------
    list[list[tuple[str, str]]]
        For each table, the text and the header of each row.

    """

    return [
        [(row.text, row.header) for row in table.rows]
        for table in find_tables(text)
    ]


def _count(text: str) -> int:
    """Count tokens as many models do for numbers.

    Parameters
    ----------
    text: str
        A text.

    Returns
    -------
    int
        One for each digit and sign, and for up to five letters.

    """

    return len(re.findall(r"\d|[^\w\s]|[^\W\d_]{1,5}|_", text))


def _unit(text: str) -> SourceUnit:
    """Return the page of a PDF with a text.

    Parameters
    ----------
    text: str
        The text.

    Returns
    -------
    SourceUnit
        The page.

    """

    return SourceUnit(Path("a.pdf"), text, 1, len(text.splitlines()),
                      "pdf_page", section="Page 1")


class TestTableText(unittest.TestCase):

    def test_all_cells_of_each_row(self) -> None:
        self.assertEqual(
            table_text([["Dye", " low\ndose ", "P(a | b)"], ["", " "],
                        ["Red", "", "5 |"], ["", "7"], ["Blue"]]),
            "Dye | low dose | P(a|b)\nRed |  | 5|\n | 7 |\nBlue |  |\n",
        )

    def test_parts_of_a_long_table(self) -> None:
        title = "Table 1. " + "Doses of all the dyes in our rooms, " * 5
        rows = [["Dye", "low", "high"]]
        for group in ("Warm", "Cold"):
            rows.append([group])
            rows += [[f"{group} {n}", f"{n}.5", f"{n}.7"] for n in range(90)]
        text = table_text(rows, title)
        parts = text.split("\n\n")
        self.assertGreater(len(parts), 3)
        self.assertEqual(parts[0].splitlines()[:2],
                         ["Dye | low | high", "Warm |  |"])
        start = ("Table 1. Doses of all the dyes in our rooms, Doses of all "
                 "the dyes in our rooms, Doses of …")
        for part in parts[1:]:
            lines = part.splitlines()
            self.assertEqual(lines[:2], [start, "Dye | low | high"])
            self.assertLessEqual(_count(part), 600)
        # Every row has its group, and stands there once.
        found = [
            (row.text, row.header)
            for table in find_tables(text) for row in table.rows
            if row.text[-1].isdigit()
        ]
        self.assertEqual(found, [
            (" | ".join(row), f"Dye | low | high / {row[0].split()[0]}")
            for row in rows if len(row) > 2 and row[1] != "low"
        ])

    def test_caption_counts_for_the_first_part(self) -> None:
        rows = [["Dye", "Dose"], *([f"Dye {n}", f"{n}"] for n in range(99))]
        short, long = (
            table_text(rows, title).split("\n\n")[0].count("\n")
            for title in ("Table 1. Doses", "Table 1. " + "dose " * 150)
        )
        self.assertGreater(short, long)

    def test_rows_without_a_name_stay_with_the_one_above(self) -> None:
        rows = [["Dye", "Dose"]]
        for number in range(60):
            rows += [[f"Dye {number}", "1.25"], ["", "2.25"], ["", "3.25"]]
        parts = table_text(rows, "Table 1").split("\n\n")
        self.assertGreater(len(parts), 1)
        for part in parts[1:]:
            self.assertRegex(part, r"^Table 1 …\nDye \| Dose\nDye \d+ \| 1")
        # Too many of them would leave almost nothing in the part before.
        rows = [["Dye", "Dose"], ["Red", "1.25"], *[["", "2.25"]] * 200]
        first = table_text(rows).split("\n\n")[0]
        self.assertGreater(first.count("\n"), 50)


class TestTableParts(unittest.TestCase):

    def test_text_without_a_table_stays_whole(self) -> None:
        for text in ("One.\n\nTwo.\n", "Nature | Vol 1\n\nOne.\n", ""):
            unit = _unit(text)
            self.assertIs(with_table_parts(unit), unit)

    def test_table_with_its_caption_and_note(self) -> None:
        before = "We measured all dyes in the dark, and again in light." * 5
        after = "The results show no difference between the rooms." * 5
        note = "Doses are the mean of three measurements in one room."
        table = "Dye | low | high\n" + "Red | 1.75 | 2.75\n" * 5
        text = (f"{before}\n\nTable 1. Doses.\n\n{table}\n{note}\n\n{after}"
                "\n\n12\n")
        parts = with_table_parts(_unit(text)).children
        # The number of the page is no part of its own.
        self.assertEqual([part.text.strip() for part in parts], [
            before, f"Table 1. Doses.\n\n{table}\n{note}", f"{after}\n\n12",
        ])
        # They have all lines, also the empty ones between them.
        self.assertEqual("".join(part.text for part in parts), text)
        lines = text.splitlines(keepends=True)
        for part in parts:
            self.assertEqual(
                "".join(lines[part.start_line - 1:part.end_line]), part.text)

    def test_a_page_number_stays_with_the_table_above_it(self) -> None:
        table = "Dye | low | high\n" + "Red | 1.75 | 2.75\n" * 5
        before = "We measured all dyes in the dark, and again in light." * 5
        table = f"Table 1. Doses.\n\n{table}\n12\n"
        self.assertEqual([
            part.text for part in
            with_table_parts(_unit(f"{before}\n\n{table}")).children
        ], [f"{before}\n\n", table])

    def test_what_stays_outside_of_the_table(self) -> None:
        table = "Dye | low | high\n" + "Red | 1.75 | 2.75\n" * 5
        long = "This paragraph is much longer than a caption or a note. " * 20
        words = "The next caption or text " * 9
        for above, below in (
            (long, long), ("Text above.", f"Table 2. {words}"),
        ):
            with self.subTest(below=below[:20]):
                parts = with_table_parts(
                    _unit(f"{above}\n\n{table}\n{below}\n")
                ).children
                self.assertEqual(parts[-1].text.strip(), below.strip())
                self.assertEqual(
                    parts[-2].text.strip(),
                    (table if above == long else f"{above}\n\n{table}")
                    .strip(),
                )

    def test_every_passage_of_a_long_table_has_the_header(self) -> None:
        rows = [["Dye", "low", "high"]] + [
            [f"Dye {n}", f"{n}.25", f"{n}.75"] for n in range(150)
        ]
        title = "Table 1. Doses of all dyes."
        text = (f"We measured the dyes.\n\n{title}\n\n"
                f"{table_text(rows, title)}\nThey did not differ.\n")
        passages = chunk_source_units(
            [with_table_parts(_unit(text))], count_tokens=_count,
            target_tokens=500, max_tokens=700, overlap_tokens=80,
        )
        self.assertGreater(len(passages), 3)
        for passage in passages:
            self.assertIn("Table 1. Doses of all dyes.", passage.text)
            self.assertIn("\nDye | low | high\nDye ", passage.text)
        self.assertEqual(
            sum(passage.text.count(".75") for passage in passages), 150)


class TestFindTables(unittest.TestCase):

    def test_rows_with_the_header_and_the_heading_of_their_group(self) -> None:
        header = "Variable | Control | Treated"
        self.assertEqual(_rows(TABLE), [[
            (header, ""),
            ("Women |  |", header),
            ("Age | 45.2 | 47.1", f"{header} / Women"),
            ("| 0.8 | 0.9", f"{header} / Women"),
            ("Men |  |", header),
            ("Age | 50.2 |", f"{header} / Men"),
        ]])

    def test_places_in_the_text(self) -> None:
        text = f"Some text.\n\n{TABLE}\nMore text.\n\nA | 1 | 2\nB | 3 | 4"
        first, second = find_tables(text)
        self.assertEqual(text[first.start:first.end], TABLE)
        self.assertEqual(text[second.start:second.end],
                         "A | 1 | 2\nB | 3 | 4")
        self.assertEqual(
            [text[row.start:].splitlines()[0].strip() for row in first.rows],
            [row.text for row in first.rows],
        )

    def test_header_of_several_rows(self) -> None:
        for rows, header in (
            # The rows above the first one that mostly has numbers.
            (["| Mice | Mice", "Day | Control | Treated", "1 | 20 | 21"],
             "| Mice | Mice / Day | Control | Treated"),
            # Only text: the first row.
            (["Name | Place | Task", "Ada | Lund | Optics",
              "Emmy | Kiel | Algebra"], "Name | Place | Task"),
            # Four rows of text above the numbers are no header.
            (["A | b | c", "D | e | f", "G | h | i", "J | k | l",
              "M | 1 | 2"], "A | b | c"),
        ):
            with self.subTest(rows=rows):
                found, = _rows("\n".join(rows))
                self.assertEqual(found[-1], (rows[-1], header))

    def test_two_columns_can_be_names_and_values(self) -> None:
        for rows, header in (
            (["Month | Mean", "May | 7.9", "June | 8.1"], "Month | Mean"),
            (["City | Paris", "Country | France", "River | Seine"], ""),
            (["Area | 45 km", "People | 5000", "Houses | 900"], ""),
        ):
            with self.subTest(rows=rows):
                found, = _rows("\n".join(rows))
                self.assertEqual({above for _, above in found[1:]}, {header})

    def test_further_part_begins_with_its_caption(self) -> None:
        text = f"Table 1. Age of the …\n{TABLE}"
        table, = find_tables(text)
        self.assertEqual((table.start, len(table.rows)), (0, 6))
        self.assertEqual(table.rows[0].text, "Variable | Control | Treated")

    def test_text_that_is_no_table(self) -> None:
        for text in (
            "",
            "No bar at all.\nAnd no table.",
            # One line, such as the head of a page or a caption.
            "Nature | Vol 123 | 45",
            "Fig. 2 | Images of the cells.\nScale bars, 5 µm.",
            # Lines with other numbers of cells, or with text below them.
            "A | b | c\nD | e\nF | g",
            "A | b | c\nD | e | f\nThis goes on.",
            # Formulas at the end of two lines.
            "The likelihoods P(x | a)\nand P(x | b) are normal.",
            # A list of authors with wide spaces.
            "Ada, Lund, Sweden  |  2Kiel\nEmmy, Kiel, Germany  |  3Bonn",
            "one column |x| only\nand |y| here",
        ):
            with self.subTest(text=text):
                self.assertEqual(find_tables(text), [])


class TestMarkdownTables(unittest.TestCase):

    def test_rows_below_the_rule(self) -> None:
        for rule in ("| --- | --- |", "|:--|--:|", "|-|-|", "--- | :-:"):
            with self.subTest(rule=rule):
                found, = _rows(
                    f"The means:\n| Month | Mean |\n{rule}\n"
                    "| May | 7.9 |\n|June|8.1|\n\nMore text."
                )
                self.assertEqual(found, [
                    ("| Month | Mean |", ""),
                    ("| May | 7.9 |", "| Month | Mean |"),
                    ("|June|8.1|", "| Month | Mean |"),
                ])

    def test_text_above_stays_outside(self) -> None:
        text = "The means:\n| Month | Mean |\n|---|---|\n| May | 7.9 |\n"
        table, = find_tables(text)
        self.assertEqual(text[:table.start], "The means:\n")

    def test_passage_that_begins_inside_of_a_table(self) -> None:
        self.assertEqual(
            _rows("| May | 7.9 |\n| June | 8.1 |"),
            [[("| May | 7.9 |", ""), ("| June | 8.1 |", "")]],
        )

    def test_long_lines_take_no_long_time(self) -> None:
        # Each would take hours if the time grew with its square.
        for line in ("|" + "-" * 200_000 + "a", "|" + " " * 200_000 + "a",
                     "- | " * 50_000):
            with self.subTest(line=line[:9]):
                find_tables(f"a | b\n{line}\n{line}")


if __name__ == "__main__":
    unittest.main()
