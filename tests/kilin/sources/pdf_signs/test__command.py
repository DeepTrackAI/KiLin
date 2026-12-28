"""Test the command that lists the characters of a PDF that need a look."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.kilin.sources._pdf_support import Font, Page, make_pdf

try:
    from kilin.sources.pdf_signs import __main__ as command
except ModuleNotFoundError as error:
    if error.name != "pdfminer":
        raise
    command = None

_FONTS = [
    Font("ABCDEF+Journal"),
    Font("ABCDEF+NewSigns", {1: "H4711", 2: "minus"}),
    Font("ABCDEF+NewMath", encoding="Identity-H"),
]
_PAGES = [
    Page([(72, 700, "Nothing here")]),
    Page([
        (72, 700, "The mean was"), (140, 700, b"\1", 10, 1), (150, 700, "0.7"),
        (72, 680, "and"), (100, 680, b"\1", 10, 1), (106, 680, b"\2", 10, 1),
        (72, 660, "at 5"), (92, 660, b"\0\x57", 10, 2), (100, 660, "C"),
    ]),
]


def _listed(*arguments: str, pages: list[Page] | None = None) -> str:
    """Return what the command writes about a small PDF."""

    output = StringIO()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "paper.pdf"
        path.write_bytes(make_pdf(*pages or _PAGES, fonts=_FONTS))
        with redirect_stdout(output):
            status = command.main([str(path), *arguments])
    assert status == 0
    return output.getvalue()


@unittest.skipIf(command is None, "Optional PDF reader unavailable")
class TestCommand(unittest.TestCase):

    def test_characters_without_a_sign_are_listed(self) -> None:
        lines = _listed().splitlines()
        self.assertEqual([line.split() for line in lines], [
            ["Page", "Font", "The", "PDF", "says", "KíLín", "reads", "Times",
             "Text"],
            ["2", "NewMath", "'g87'", "'(cid:87)'", "1", "at",
             "5[(cid:87)]", "C"],
            ["2", "NewSigns", "'H4711'", "'(cid:1)'", "2", "The", "mean",
             "was", "[(cid:1)]", "0.7"],
            [],
            ["Lines", "for", "the", "table,", "with", "the", "signs", "that",
             "the", "page", "shows:"],
            ['Font("NewMath",', "{'g87':", '"?"},', '"DOI,', "page", '2"),'],
            ['Font("NewSigns",', "{'H4711':", '"?"},', '"DOI,', "page",
             '2"),'],
        ])
        # The columns stand below each other.
        place = lines[0].index("Text")
        self.assertEqual(lines[1].index("at 5"), place)
        self.assertEqual(lines[2].index("The mean"), place)

    def test_place_of_a_sign_is_listed(self) -> None:
        text = _listed("−")
        self.assertIn("2     NewSigns  '−'", text)
        self.assertIn("(cid:1)[−]", text)
        self.assertNotIn("H4711", text)

    def test_nothing_to_list_is_said(self) -> None:
        self.assertEqual(
            _listed(pages=_PAGES[:1]),
            "KíLín has a sign for every character.\n",
        )
        self.assertEqual(
            _listed("≤"), "KíLín does not read '≤' in this PDF.\n"
        )

    def test_unreadable_file_is_an_error(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            status = command.main(["there-is-no-such.pdf"])
        self.assertEqual(status, 1)
        self.assertTrue(
            output.getvalue().startswith("Cannot read there-is-no-such.pdf:")
        )

    def test_list_can_go_to_a_file_on_every_system(self) -> None:
        """Write signs even if the usual encoding does not have them."""

        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            path.write_bytes(make_pdf(*_PAGES, fonts=_FONTS))
            done = subprocess.run(
                [sys.executable, "-m", "kilin.sources.pdf_signs", path, "−"],
                env=os.environ | {"PYTHONIOENCODING": "cp1252"},
                capture_output=True, check=True,
            )
        self.assertIn("[−]", done.stdout.decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
