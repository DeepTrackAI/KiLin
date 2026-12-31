"""Test the command that lists what stands around the text of a PDF."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.kilin.sources._pdf_support import Page, make_pdf

try:
    from kilin.sources.pdf_marks import __main__ as command
except ModuleNotFoundError as error:
    if error.name != "pdfminer":
        raise
    command = None


def _page(number: int, *more: tuple) -> Page:
    """Return a page with a head, a paragraph, its number and other words."""

    return Page([
        (72, 760, f"J. Tides {number} (2026)"),
        (72, 740, "Vol. 3") if number == 1 else (72, 740, "Low tide"),
        *((72, 680 - 12 * line, "The ferry left at noon, and the harbour "
           "was quiet until the evening of the day.") for line in range(12)),
        (300, 30, str(number)), *more,
    ])


_STAMP = (590, 600, "Loan copy (3) of the library", 8, 0, 270)
_NUMBER = (30, 300, "tides:2601.00001 1 Jan 2026", 10, 0, 90)
_DRAFT = (80, 150, "DRAFT OF A PAPER", 60, 0, 45)
_LABEL = (300, 300, "Height of the tide", 10, 0, 90)


def _listed(*pages: Page) -> str:
    """Return what the command writes about a small PDF."""

    output = StringIO()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "paper.pdf"
        path.write_bytes(make_pdf(*pages))
        with redirect_stdout(output):
            status = command.main([str(path)])
    assert status == 0
    return output.getvalue()


@unittest.skipIf(command is None, "Optional PDF reader unavailable")
class TestCommand(unittest.TestCase):

    def test_marks_and_other_lines_are_listed(self) -> None:
        text = _listed(
            _page(1, _STAMP, _NUMBER, _DRAFT, _LABEL),
            _page(2, _STAMP, _DRAFT), _page(3, _STAMP, _DRAFT),
        )
        self.assertEqual(text, "\n".join([
            "What KíLín takes out of the text, once for all pages:",
            "  [Stamp on pages 1 to 3: Loan copy (3) of the library]",
            "  [Watermark on pages 1 to 3: DRAFT OF A PAPER]",
            "",
            "What it leaves in the text:",
            "  beside the text of page 1: tides:2601.00001 1 Jan 2026",
            "  above the text of pages 1 to 3: J. Tides 1 (2026)",
            "  above the text of pages 2 and 3: Low tide",
            "",
            "Entries for the table, for those that are not by the authors:",
            r'Notice(r"tides:\d+\.\d+ \d+ Jan \d+",',
            '       "DOI, page 1", "the same with other names"),',
            r'Notice(r"J\. Tides \d+ \(\d+\)",',
            '       "DOI, page 1", "the same with other names"),',
            'Notice(r"Low tide",',
            '       "DOI, page 2", "the same with other names"),',
            "",
        ]))

    def test_entry_finds_the_line_on_every_page(self) -> None:
        text = _listed(*(_page(number) for number in (1, 2, 13)))
        [pattern] = re.findall(r'Notice\(r"(.*Tides.*)",', text)
        for number in (1, 2, 13):
            with self.subTest(number=number):
                self.assertRegex(f"J. Tides {number} (2026)",
                                 rf"\A{pattern}\Z")

    def test_nothing_to_list_is_said(self) -> None:
        self.assertEqual(_listed(Page([(72, 400, "Low tide")])), "\n".join([
            "What KíLín takes out of the text, once for all pages:",
            "  nothing", "", "What it leaves in the text:", "  nothing", "",
        ]))

    def test_file_that_is_no_pdf(self) -> None:
        output = StringIO()
        with TemporaryDirectory() as directory, redirect_stdout(output):
            path = Path(directory) / "notes.pdf"
            path.write_text("No PDF.", encoding="utf-8")
            self.assertEqual(command.main([str(path)]), 1)
        self.assertIn(f"Cannot read {path}: ", output.getvalue())

    def test_command_runs_from_a_checkout(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            path.write_bytes(make_pdf(_page(1, _STAMP), _page(2, _STAMP)))
            result = subprocess.run(
                [sys.executable, "-m", "kilin.sources.pdf_marks", str(path)],
                capture_output=True, check=False, encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "ascii"},
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("What KíLín takes out", result.stdout)
        self.assertIn("pages 1 and 2: Loan copy", result.stdout)


if __name__ == "__main__":
    unittest.main()
