"""Unit tests for the function that reads the pages of all PDFs."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from tests.kilin.sources._pdf_support import Font, Page, make_pdf
from tests.kilin.sources._support import fixture_path

try:
    from pdfminer.high_level import extract_text
    from pdfminer.layout import (
        LAParams, LTLayoutContainer, LTTextBoxHorizontal, LTTextGroup,
    )
    from kilin.sources.extensions import _pdf_layout
except ModuleNotFoundError as error:
    if error.name != "pdfminer":
        raise
    _pdf_layout = None


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestReadPages(unittest.TestCase):

    def test_file_and_content_give_the_same_pages(self) -> None:
        data = make_pdf(
            Page([(72, 700, "Left"), (320, 700, "Right")]),
            Page(), Page([(72, 700, "Last")]),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "paper.pdf"
            path.write_bytes(data)
            texts = [
                [_pdf_layout.page_text(page)
                 for page in _pdf_layout.read_pages(file)]
                for file in (path, str(path), data)
            ]
        self.assertEqual(texts[0], ["Left\n\nRight\n\n", "", "Last\n\n"])
        self.assertEqual(texts, texts[:1] * 3)

    def test_boxes_at_equal_distances_keep_one_order(self) -> None:
        """Read a table of equal cells in the same order each time.

        The cells are made in another order each time, so that they lie at
        other places in the memory.

        """

        def read(chance: random.Random) -> list[int]:
            made, memory = list(range(9)), []
            chance.shuffle(made)
            cells = [None] * 9
            for number in made:
                memory.append(bytearray(chance.randrange(5000)))
                cells[number] = LTTextBoxHorizontal()
            for number, cell in enumerate(cells):
                row, column = divmod(number, 3)
                x, y = 30 * column, 80 - 20 * row
                cell.set_bbox((x, y, x + 20, y + 10))
            order = LTLayoutContainer((0, 0, 100, 100)).group_textboxes(
                LAParams(), cells,
            )
            while len(order) < len(cells):
                order = [part for item in order for part in (
                    item if isinstance(item, LTTextGroup) else [item]
                )]
            return [cells.index(cell) for cell in order]

        orders = [read(random.Random(seed)) for seed in range(40)]
        self.assertEqual(sorted(orders[0]), list(range(9)))
        self.assertEqual(orders, orders[:1] * 40)


def _read(text: bytes, font: Font) -> str:
    """Return what is read from a page with a line in a font."""

    page = Page([(72, 700, text, 10, 0)])
    [page] = _pdf_layout.read_pages(make_pdf(page, fonts=[font]))
    return _pdf_layout.page_text(page).rstrip("\n")


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestEncoding(unittest.TestCase):

    def test_encoding_in_the_file_of_a_font_counts(self) -> None:
        """Read the signs that a PDF only gives in the file of a font."""

        names = (b"dup 1 /minus put\ndup 65 /less put\ndup 66/greater put\n")
        for encoding, expected in (
            (b"StandardEncoding def", "– A fi"),
            (b"256 array\n" + names + b"readonly def", "− < (cid:174)"),
        ):
            file = (b"%!PS-AdobeFont-1.0: Journal\n/Encoding " + encoding
                    + b"\ncurrentfile eexec\n\x01/Encoding")
            text = b"\1 A \256" if names in file else b"\261 A \256"
            with self.subTest(encoding=encoding):
                font = Font("ABCDEF+Journal", encoding=None, file=file)
                self.assertEqual(
                    _read(text, font).replace("(cid:32)", " "), expected
                )
        with self.subTest("differences from it"):
            font = Font(
                "ABCDEF+Journal", {66: "plusminus"}, encoding=None, file=file,
            )
            self.assertEqual(_read(b"\1AB", font), "−<±")

    def test_unused_numbers_of_windows_show_a_bullet(self) -> None:
        for font, expected in (
            (Font(), "• First • Second"),
            (Font(names={129: "arrowright"}), "→ First • Second"),
            (Font(encoding="MacRomanEncoding"), "Å First (cid:127) Second"),
        ):
            with self.subTest(font=font):
                self.assertEqual(
                    _read(b"\201 First \177 Second", font), expected
                )


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestPrintedSigns(unittest.TestCase):

    def test_font_gets_the_signs_of_the_table(self) -> None:
        for font, text, expected in (
            # Numbers, names, and a table of characters.
            (Font("ABCDEF+AdvPi1", encoding=None), b"A 5 0", "A < 0"),
            (Font("ABCDEF+AdvPi1", {1: "five"}), b"A \1 0", "A < 0"),
            (Font("ABCDEF+AdvPi1", unicode={1: "5"}), b"A \1 0", "A < 0"),
            (Font("ABCDEF+Journal", {1: "H11021"}), b"A \1 0", "A < 0"),
            (Font("ABCDEF+Journal", {1: "H11021"}, {1: "≪"}), b"\1", "≪"),
            # The same for a large font, and one that only has numbers.
            (Font("ABCDEF+AdvPi1", encoding="Identity-H",
                  unicode={1: "A", 2: "5"}), b"\0\1\0\2", "A<"),
            (Font("ABCDEF+SymbolMT", encoding="Identity-H"),
             b"\0\x44\0\x57\0\1", "ατ(cid:1)"),
        ):
            with self.subTest(font=font):
                self.assertEqual(_read(text, font), expected)

    def test_font_keeps_what_the_pdf_says(self) -> None:
        """Look up what the PDF says, not a sign that was looked up before."""

        font = Font("AdvPS586B", unicode={1: ",", 2: "."})
        pages = [Page([(72, 700, b"\1\2", 10, 0)])] * 2
        texts = [
            _pdf_layout.page_text(page)
            for page in _pdf_layout.read_pages(make_pdf(*pages, fonts=[font]))
        ]
        self.assertEqual(texts, ["<>\n\n"] * 2)


    def test_sign_keeps_its_width(self) -> None:
        """Keep the letters after a sign in their place.

        A reader knows the widths of the usual fonts by itself, for each
        sign. It has none for "fi", so the word would fall apart behind it.

        """

        for name, code, said, read, end in (
            # Where "of" and the sign end, by the widths of Helvetica.
            ("fi", 0o256, "ﬁ", "fi", 85.34), ("fi", 1, "", "fi", 85.34),
            ("copyrightsans", 1, "", "©", 87.71),
        ):
            font = Font(names={code: name}, unicode={code: said} if said
                        else {}, encoding="StandardEncoding")
            page = Page([(72, 700, b"of" + bytes([code])), (end, 700, b"sh")])
            with self.subTest(name=name, code=code):
                [page] = _pdf_layout.read_pages(make_pdf(page, fonts=[font]))
                self.assertEqual(
                    _pdf_layout.page_text(page), f"of{read}sh\n\n",
                )


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestDepth(unittest.TestCase):

    def test_deep_font_does_not_leave_its_line(self) -> None:
        """Keep a sign in its line, whatever the depth of its font."""

        for lowest, highest, rise in (
            (-250, 750, 0), (-960, 775, 0), (-2463, 3117, 0),
            # Large signs begin at the top of the line and hang down.
            (-2959, 40, 8), (-600, 40, 8),
        ):
            font = Font("Signs", {1: "less"}, lowest=lowest, highest=highest)
            page = Page([
                (72, 700, "The value p"), (126, 700 + rise, b"\1", 10, 1),
                (133, 700, "0.05 is"), (72, 688, "in the text above"),
            ])
            with self.subTest(lowest=lowest, highest=highest):
                [page] = _pdf_layout.read_pages(
                    make_pdf(page, fonts=[Font(), font])
                )
                self.assertEqual(
                    _pdf_layout.page_text(page),
                    "The value p < 0.05 is\nin the text above\n\n",
                )


@unittest.skipIf(_pdf_layout is None, "Optional PDF reader unavailable")
class TestPageText(unittest.TestCase):

    def test_text_is_that_of_the_package(self) -> None:
        for name in ("sample.pdf", "ocr_mixed.pdf"):
            with self.subTest(name=name):
                data = fixture_path(name).read_bytes()
                self.assertEqual(
                    "".join(
                        _pdf_layout.page_text(page) + "\f"
                        for page in _pdf_layout.read_pages(data)
                    ),
                    extract_text(BytesIO(data), laparams=LAParams()),
                )


if __name__ == "__main__":
    unittest.main()
