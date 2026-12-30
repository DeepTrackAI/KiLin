"""Test how the lines of a publisher come into the text of a PDF.

The rule that finds them is tested in ``tests/kilin/sources/pdf_marks``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.chunking import chunk_source_units
from kilin.sources import pdf_marks, pdf_signs
from kilin.sources._extraction import _passage_extraction
from kilin.sources.pdf_marks import MARKS_KIND, Mark
from tests.kilin.sources._pdf_support import Page, make_pdf

try:
    from kilin.sources.extensions import _pdf_ocr, sources_pdf
except ModuleNotFoundError as error:
    if error.name not in {"pdfminer", "pypdf"}:
        raise
    sources_pdf = None

RELATIVE = Path("papers/tides.pdf")
STAMP = (580, 600, "Loan copy of the harbour library", 8, 0, 270)
LABEL = "[Stamp on pages {}: Loan copy of the harbour library]"


def _page(number: int, *more: tuple) -> Page:
    """Return a page with two lines of text and other words."""

    return Page([
        (72, 700, f"The tide of day {number} came at noon and left the"),
        (72, 688, "harbour dry until the evening of the same day."), *more,
    ])


@unittest.skipIf(sources_pdf is None, "Optional PDF readers unavailable")
class TestMarksOfAPdf(unittest.TestCase):

    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "tides.pdf"

    def _write(self, *pages: Page) -> Path:
        """Write a PDF with these pages."""

        self.file.write_bytes(make_pdf(*pages))
        return self.file

    def test_marks_stand_behind_the_first_page_that_has_them(self) -> None:
        file = self._write(_page(1), _page(2, STAMP), _page(3, STAMP))
        for text in (
            sources_pdf.read_source_file(file, RELATIVE).text,
            sources_pdf.read_pdf_with_ocr(file, RELATIVE, mode="off").text,
        ):
            first, second, third = text.split("\f")
            self.assertNotIn("Loan", first + third)
            self.assertTrue(second.startswith("The tide of day 2 came"))
            self.assertTrue(second.endswith(
                f"evening of the same day.\n\n{LABEL.format('2 and 3')}"
            ))

    def test_marks_are_a_passage_of_their_own(self) -> None:
        """Cite them with the page and the lines where they stand."""

        file = self._write(_page(1), _page(2, STAMP), _page(3, STAMP))
        source = sources_pdf.read_pdf_with_ocr(file, RELATIVE, mode="off")
        units = sources_pdf.extract_source_units(source)
        self.assertEqual([(unit.kind, unit.section) for unit in units], [
            ("pdf_page", "Page 1"), ("pdf_page", "Page 2"),
            (MARKS_KIND, "Page 2"), ("pdf_page", "Page 3"),
        ])
        [_, page, marks, _] = units
        self.assertEqual(marks.text, LABEL.format("2 and 3"))
        self.assertNotIn("Printed", page.text)
        lines = source.text.split("\f")[1].splitlines()
        self.assertEqual((marks.start_line, marks.end_line), (4, 4))
        self.assertEqual(lines[marks.start_line - 1], marks.text)
        self.assertLess(page.end_line, marks.start_line)

        for chunk in chunk_source_units(units, count_tokens=len,
                                        target_tokens=500, max_tokens=700):
            with self.subTest(kind=chunk.kind, page=chunk.section):
                record = _passage_extraction(
                    asdict(chunk), require_page=False,
                )
                self.assertEqual(f"Page {record.page}", chunk.section)

    def test_marks_need_a_page_with_text(self) -> None:
        """Put them behind the second page if the first one is a picture."""

        file = self._write(Page([STAMP]), _page(2, STAMP), _page(3, STAMP))
        first, second, third = sources_pdf.read_source_file(
            file, RELATIVE,
        ).text.split("\f")
        self.assertEqual(first.strip(), "")
        self.assertTrue(second.endswith(LABEL.format("1 to 3")))
        self.assertNotIn("Loan", third)

    def test_scan_with_nothing_but_marks_has_no_text(self) -> None:
        file = self._write(Page([STAMP]), Page([STAMP]))
        with self.assertRaisesRegex(ValueError, "scanned PDFs need OCR"):
            sources_pdf.read_source_file(file, RELATIVE)

    def test_scanned_page_with_a_mark_is_recognized(self) -> None:
        """Decide without the marks, and add them afterwards."""

        file = self._write(_page(1, STAMP), Page([STAMP]))
        with patch.object(
            _pdf_ocr, "_recognize_pages",
            side_effect=lambda target, raw, clean, *_, **__: (
                [clean[0], "Text of the scan"], (),
            ),
        ) as recognize:
            source = sources_pdf.read_pdf_with_ocr(file, RELATIVE)
        _, raw, clean, *_ = recognize.call_args.args
        self.assertEqual((raw[1].strip(), clean[1].strip()), ("", ""))
        self.assertNotIn("Loan", raw[0] + clean[0])
        first, second = source.text.split("\f")
        self.assertTrue(first.endswith(LABEL.format("1 and 2")))
        self.assertEqual(second, "Text of the scan")

    def test_marks_are_written_like_other_text(self) -> None:
        """Replace signs that nobody can read or type in them as well."""

        for text in ("Text", "Text\n", "Text\n\n"):
            with self.subTest(text=text):
                self.assertEqual(
                    sources_pdf._with_marks(
                        [text, "More"], [Mark("O\ufb03ce \ud800", (1, 2))],
                    ),
                    ["Text\n\n[Stamp on pages 1 and 2: "
                     "Office \ufffd]", "More"],
                )

    def test_change_of_a_table_reads_the_files_again(self) -> None:
        for name, module in (("signs", pdf_signs), ("marks", pdf_marks)):
            with self.subTest(table=name):
                self.assertIn(f"{name} {module.FINGERPRINT}",
                              sources_pdf.PDF_TEXT_EXTRACTOR)


if __name__ == "__main__":
    unittest.main()
