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

from tests.kilin.sources._pdf_support import Page, make_pdf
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
