"""Test how tables are found in the text of a source.

The text has a line for each row, as the readers of KíLín write it, or is a
Markdown file with tables of its author.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.sources._tables import find_tables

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
