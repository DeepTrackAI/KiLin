"""Test reference lists read from the PDF file itself.

Check the order of columns, and that other files use their passages.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin.sources._extraction import PdfPageExtraction
from kilin.sources.extensions._pdf_print import Box
from kilin.sources.extensions.sources_pdf import read_source_file
from kilin.sources.pdf_marks import PageText, TextBox, authors_passages
from kilin.tools._shared.references import (
    _columns,
    _in_columns,
    _layout_lines,
    _PrintedLine,
    joined_text,
    numbered_reference_entries,
    pdf_text,
    reference_entries,
    reference_lists,
)
from tests.kilin.sources._pdf_support import Font, Page, make_pdf
from tests.kilin.tools._shared._references_support import (
    LAYOUT,
    NUMBERED,
    PAPER_FIXTURES,
)
from tests.kilin.tools._shared._support import chunk


class TestPdfText(unittest.TestCase):
    """Read PDF pages in column order."""

    def test_two_column_reference_list_in_order(self) -> None:
        file = PAPER_FIXTURES / "mijalkov25computational.pdf"
        text = pdf_text(file)
        self.assertIn("\f", text)
        # Extracted text interleaves references 1-4 and 23-28; read in
        # column order, the 96 printed numbers come out 1, 2, ..., 96.
        entries = numbered_reference_entries((), LAYOUT, file)
        self.assertEqual([e.number for e in entries], list(range(1, 97)))
        self.assertTrue(all(e.printed for e in entries))
        self.assertTrue(entries[26].text.startswith("LeCun, Y."))

    def test_column_order_matches_indexed_native_page_content(self) -> None:
        file = PAPER_FIXTURES / "mijalkov25computational.pdf"
        source = read_source_file(file, Path(file.name))
        source = replace(source, pdf_pages=tuple(
            PdfPageExtraction(page, "native")
            for page in range(1, len(source.text.split("\f")) + 1)
        ))
        passages = kilin.chunk_source_units(
            kilin.extract_source_units([source]),
            count_tokens=lambda text: len(text.split()),
            target_tokens=250, max_tokens=350, overlap_tokens=40,
        )
        found = reference_lists(
            passages, LAYOUT, file, cached_pdf=source,
        )
        self.assertEqual(len(found), 1)
        self.assertEqual([e.number for e in found[0].entries],
                         list(range(1, 97)))
        self.assertTrue(found[0].entries[26].text.startswith("LeCun, Y."))
        self.assertTrue(all(c.pdf_extraction is not None
                            for c in found[0].body))
        self.assertNotIn("References\n", joined_text(found[0].body))

    def test_words_of_a_line_stay_in_order(self) -> None:
        """Put the lines of both columns in order, not the pieces of a line."""

        # Some words have another font, whose upper end is higher.
        across = [
            (72, 742, "These papers stand on the shelf behind the old door."),
            (72, 730, "The key for it is kept by our"),
            (229, 730, "harbour master", 10, 1), (311, 730, "Cho."),
        ]
        # The numbers are a box of their own, and its two lines touch.
        left = [
            (72, 700, "1."), (100, 700, "Ahl A. On tides that nobody sees"),
            (72, 691, "2."), (100, 691, "Berg B. On fog."),
            (190, 691, "J. Sea Res.", 10, 1), (257, 691, "7"),
        ]
        right = [
            (330, 706, "3. Dahl D. On bells and boats."),
            (330, 694, "Town, 2021."), (330, 682, "4. Eck E. On ferries."),
            (330, 670, "5. Fors F. On noon."),
        ]
        self.assertEqual(
            pdf_text(make_pdf(Page([*right, *left, *across]), fonts=(
                Font("ABCDEF+Harbour"), Font("ABCDEF+Island", lowest=-150),
            ))),
            "\n".join(text for _, _, text, *_ in (*across, *left, *right)),
        )

    def test_columns_of_a_page(self) -> None:
        """Read two or three columns, wherever the first one begins."""

        names = ("Ahl", "Berg", "Cho", "Dahl", "Eck", "Fors", "Gill", "Hald",
                 "Ivar", "Jung", "Kerr", "Lind", "Moe", "Nyl", "Oksa")
        work = "{} A. Tides at the harbour."
        title = (72, 742, "These papers stand on the shelf behind the door of "
                          "the harbour office, and our harbour master keeps.")
        for count, left, width in (
            (2, 72, 250), (2, 40, 250), (2, 20, 250), (3, 40, 180),
            (3, 72, 165),
        ):
            rows = -(-len(names) // count)
            lines = [
                (left + width * (index // rows), 700 - 12 * (index % rows),
                 work.format(name)) for index, name in enumerate(names)]
            for above in ([], [(left, *title[1:])]):
                # The file has the lines row by row.
                page = Page([*above, *sorted(
                    lines, key=lambda line: (-line[1], line[0]))])
                with self.subTest(count=count, left=left, above=above):
                    self.assertEqual(
                        pdf_text(make_pdf(page)).split("\n"),
                        [line[2] for line in (*above, *lines)])

    def test_list_below_a_text_in_columns(self) -> None:
        """A journal can end the text in both columns above the list."""

        left, right = 72, 322
        names = ("Ahl", "Berg", "Cho", "Dahl", "Eck", "Fors", "Gill", "Hald")
        works = [f"{name} A. Tides and bells at a harbour." for name in names]
        text = [(left, 700, "The harbour master counts the tides,"),
                (left, 688, "and the boats that wait for them."),
                (right, 700, "He thanks the office for its bells,"),
                (right, 688, "and the town for its fog.")]
        for heading, place, top, divided in (
            ("References", left, 650, True), ("Literature", left, 650, True),
            # A heading of the text; too little space; a line beside it, as
            # in most papers; nothing above it in the other column.
            ("Our old bells", left, 650, False),
            ("References", left, 672, False),
            ("References", left, 640, False),
            ("References", right, 650, False),
        ):
            above = text if place == left else text[:2]
            other = top if divided or top == 672 else top + 16
            page = [*above, (place, top, heading),
                    *((left, top - 14 - 12 * row, work)
                      for row, work in enumerate(works[:4])),
                    *((right, (other if place == left else top - 14)
                       - 12 * row, work)
                      for row, work in enumerate(works[4:]))]
            by_column = [line[2] for column in (left, right)
                         for line in page if line[0] == column]
            by_part = [line[2] for line in page]
            with self.subTest(heading=heading, place=place, top=top):
                lines = pdf_text(make_pdf(Page(sorted(
                    page, key=lambda line: (-line[1], line[0])
                )))).split("\n")
                self.assertEqual(lines, by_part if divided else by_column)

    def test_numbers_beside_their_references(self) -> None:
        """Put a number in front of the line that stands at its height."""

        # The numbers are small, and a little lower than the references.
        lines = [line for row, name in enumerate(
            ("Ahl", "Berg", "Cho", "Dahl", "Eck", "Fors")) for line in (
                (72 + 250 * (row // 3), 698 - 30 * (row % 3), f"{row + 1}.",
                 7),
                (100 + 250 * (row // 3), 700 - 30 * (row % 3),
                 f"{name} A. Tides at the harbour."),
                (100 + 250 * (row // 3), 688 - 30 * (row % 3),
                 f"Town, 202{row}."))]
        # The last reference has one line.
        lines.pop()
        self.assertEqual(
            pdf_text(make_pdf(Page(lines))).split("\n"),
            [line[2] for line in lines])

    def test_columns_whose_lines_have_pieces(self) -> None:
        """Measure a line with all of its pieces."""

        # The pieces of a line are in the same box, and so is the next line.
        boxes = [TextBox(tuple(
            (Box(left, height, right, height + 9), f"{left} {height}\n")
            for height in (row, row - 12)
            for left, right in ((column, column + 60),
                                (column + 62, column + 220))))
            for row in range(700, 500, -24) for column in (72, 322)]
        with patch("kilin.sources.extensions._pdf_tables.read_texts",
                   return_value=([PageText(612, 792, tuple(boxes))], [])):
            lines = pdf_text(b"%PDF pieces").split("\n")
        self.assertEqual(lines, [
            f"{left} {height}" for column in (72, 322)
            for height in range(700, 490, -12)
            for left in (column, column + 62)])

    def test_lines_that_make_columns(self) -> None:
        """Tell columns from a few short lines and from lines over them."""

        def lines(*places: tuple[float, float, int]) -> list[_PrintedLine]:
            """Return lines from the lower end of a page to the upper one.

            Parameters
            ----------
            *places: tuple[float, float, int]
                Where lines begin and end, and how many do.

            Returns
            -------
            list[_PrintedLine]
                The lines.

            """

            return [
                _PrintedLine(left, right, 10 * row, 10 * row + 9, [str(row)])
                for left, right, count in places for row in range(count)]

        for found, edges in (
            ([], []), (lines((0, 1000, 20)), []),
            (lines((0, 480, 10), (520, 1000, 10)), [488]),
            # A mark at the edge of the page does not move them.
            (lines((0, 480, 20), (520, 1000, 20), (1400, 1410, 2)), [488]),
            (lines((-400, -390, 2), (0, 480, 20), (520, 1000, 20)), [488]),
            # The space between them can be elsewhere by the slack.
            (lines((0, 510, 10), (489, 1000, 10)), [488]),
            (lines((0, 515, 10), (515, 1000, 10)), []),
            # Three of 20 lines make a column, two do not.
            (lines((0, 480, 17), (520, 1000, 3)), [488]),
            (lines((0, 480, 18), (520, 1000, 2)), []),
            (lines((0, 480, 2), (520, 1000, 18)), []),
            # Six of 20 lines can go over the space, seven cannot.
            (lines((0, 480, 7), (520, 1000, 7), (0, 1000, 6)), [488]),
            (lines((0, 480, 7), (520, 1000, 6), (0, 1000, 7)), []),
            (lines((0, 310, 9), (345, 655, 9), (690, 1000, 9)),
             [1000 / 3 - 12, 2000 / 3 - 12]),
            (lines((0, 310, 9), (345, 1000, 9)), []),
            # Numbers of a second column are no column between both.
            (lines((0, 320, 9), (510, 530, 9), (670, 1000, 9)), [488]),
            # The words of a figure in the middle are no column.
            (lines((0, 310, 9), (450, 640, 9), (690, 1000, 9)), []),
            # A figure as wide as half of a page with three columns.
            (lines((0, 310, 9), (345, 655, 6), (690, 1000, 6),
                   (520, 1000, 5)), [1000 / 3 - 12, 2000 / 3 - 12]),
        ):
            with self.subTest(edges=edges, lines=len(found)):
                self.assertEqual([round(edge, 6) for edge in _columns(found)],
                                 [round(edge, 6) for edge in edges])
                if not edges:
                    self.assertEqual(_in_columns(found), found)

    def test_lost_signs_are_written_as_in_the_index(self) -> None:
        """Find the same lines, so that the columns of the page are used."""

        data = make_pdf(Page([
            (72, 700, b"A mean of \1 0.39", 10, 0), (320, 700, "Right"),
            (72, 680, b"if i \2= j", 10, 0), (320, 680, "column"),
        ]), fonts=[Font("Signs", {1: "H4711", 2: "negationslash"})])
        with TemporaryDirectory() as folder:
            file = Path(folder) / "paper.pdf"
            file.write_bytes(data)
            index = read_source_file(file, Path(file.name)).text
        text = pdf_text(data)
        self.assertEqual(
            text, "A mean of □ 0.39\nif i ≠ j\nRight\ncolumn"
        )
        self.assertEqual(
            sorted(filter(None, index.splitlines())), sorted(text.split("\n")),
        )

    def test_marks_are_in_no_reference(self) -> None:
        """Use the columns of a page that has a mark at its edge."""

        entries = [
            f"{number}. {name}, Tides {number}, 7 (202{number})."
            for number, name in enumerate(("A. Ahl", "B. Berg", "C. Cho",
                                           "D. Dahl", "E. Eck", "F. Fors"))
        ]
        # On each page, the third entry stands in the right column.
        pages = [
            Page([
                *([(72, 720, "References")] if first == 0 else ()),
                *((72 if row < 2 else 320, 690 - 14 * (row % 2), entry)
                  for row, entry in enumerate(entries[first:first + 3])),
                (590, 640, "Loan copy of a library", 8, 0, 270),
            ]) for first in (0, 3)
        ]
        with TemporaryDirectory() as folder:
            file = Path(folder) / "paper.pdf"
            file.write_bytes(make_pdf(*pages))
            source = read_source_file(file, Path(file.name))
            self.assertIn("Loan copy", source.text)
            self.assertNotIn("Loan copy", pdf_text(file))
            for method, details in (("native", {}), ("ocr", {
                "engine_version": "3.10.0", "model_id": "test",
                "render_dpi": 300.0, "confidence": 0.9,
            })):
                records = tuple(
                    PdfPageExtraction(number, method, **details)
                    for number in (1, 2)
                )
                saved = replace(source, pdf_pages=records)
                passages = authors_passages(kilin.chunk_source_units(
                    kilin.extract_source_units([saved]), count_tokens=len,
                    target_tokens=900, max_tokens=1000,
                ))
                for chosen, pdf in ((passages, None), (passages, saved),
                                    ((), saved)):
                    with self.subTest(method=method, passages=len(chosen),
                                      saved=pdf is not None):
                        [found] = reference_lists(
                            chosen, LAYOUT, file, cached_pdf=pdf,
                        )
                        self.assertEqual(
                            [entry.text for entry in found.entries],
                            [entry.split(" ", 1)[1] for entry in entries],
                        )
            # The saved text has a heading that the file no longer has.
            file.write_bytes(make_pdf(
                replace(pages[0], words=pages[0].words[1:]), pages[1],
            ))
            saved = replace(source, pdf_pages=tuple(
                PdfPageExtraction(number, "native") for number in (1, 2)
            ))
            [found] = reference_lists((), LAYOUT, file, cached_pdf=saved)
            self.assertEqual(len(found.entries), len(entries))
            self.assertNotIn("Loan copy", str(found.entries))

    def test_tables_are_written_as_in_the_index(self) -> None:
        """Compare a page with a table and references with its passage."""

        cells = [("Dye", "Dose", "Time"), ("Red", "1.2", "3.4"),
                 ("Blue", "5.6", "7.8")]
        words = [
            (320, 700, "1. A. Smith, Dyes, Optics 1, 2 (2020)."),
            (320, 686, "2. B. Jones, Light, Optics 3, 4 (2021)."),
            (320, 672, "3. C. Lee, Colors, Optics 5, 6 (2022)."),
            (72, 720, "Table 1. Doses of the dyes."), *(
                (72 + 70 * column, 690 - 16 * row, cells[row][column])
                for column in range(3) for row in range(3)
            ),
        ]
        lines = [(72, height, 260, height) for height in (706, 684, 652)]
        data = make_pdf(Page(words, lines))
        with TemporaryDirectory() as folder:
            file = Path(folder) / "paper.pdf"
            file.write_bytes(data)
            index = read_source_file(file, Path("paper.pdf")).text
        text = pdf_text(data)
        self.assertIn("Dye | Dose | Time\nRed | 1.2 | 3.4", text)
        self.assertEqual(_layout_lines(text), _layout_lines(index))

    def test_other_committed_pdf_reference_lists(self) -> None:
        papers = (
            ("mijalkov17braph.pdf", 56, "Sporns O."),
            ("tiunn26braph2.pdf", 25, "Seguin C"),
        )
        for name, count, first_author in papers:
            with self.subTest(name=name):
                entries = numbered_reference_entries(
                    (), LAYOUT, PAPER_FIXTURES / name
                )
                self.assertEqual(
                    [entry.number for entry in entries],
                    list(range(1, count + 1)),
                )
                self.assertTrue(all(entry.printed for entry in entries))
                self.assertTrue(entries[0].text.startswith(first_author))

    def test_other_files_use_the_passages(self) -> None:
        self.assertEqual(pdf_text(Path("notes.md")), "")
        self.assertEqual(pdf_text(Path("missing.pdf")), "")
        passages = (chunk("a", NUMBERED),)
        self.assertEqual(
            reference_entries(passages, LAYOUT, Path("missing.pdf")),
            reference_entries(passages, LAYOUT),
        )


if __name__ == "__main__":
    unittest.main()
