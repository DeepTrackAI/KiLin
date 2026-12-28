"""Check the record of a PDF page, and the signs that its text lacks."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import asdict, replace
import unittest

import kilin
from kilin.sources._extraction import (
    PdfPageExtraction, _page_from_data, _readable_signs,
)
from tests.kilin._ocr_support import OCR, _sample_source


class TestPdfPageExtraction(unittest.TestCase):

    def test_metadata_must_match_page_order_and_empty_text(self):
        source = _sample_source()
        for pages in (source.pdf_pages[:-1], tuple(reversed(source.pdf_pages)),
                      (PdfPageExtraction(1, "empty"), *source.pdf_pages[1:])):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                kilin.extract_source_units([replace(source, pdf_pages=pages)])

    def test_metadata_rejects_nonfinite_or_inconsistent_fields(self):
        for change in ({"confidence": float("nan")}, {"render_dpi": False},
                       {"render_dpi": 0}, {"page": True}, {"method": "native"},
                       {"engine_version": None}, {"confidence": 1.01}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                _page_from_data({**asdict(OCR), **change})

    def test_saved_record_has_seven_fields_and_returns(self):
        page = PdfPageExtraction(1, "empty", "OCR recognized no text.")
        data = asdict(page)
        self.assertEqual(set(data), {
            "page", "method", "diagnostic", "engine_version", "model_id",
            "render_dpi", "confidence",
        })
        self.assertEqual(_page_from_data(data), page)


class TestReadableSigns(unittest.TestCase):

    def test_lost_sign_is_marked_in_front_of_a_number(self):
        for text, expected in (
            ("r = (cid:2)0.39, p", "r = □0.39, p"),
            ("r = (cid:2) 0.39", "r = □ 0.39"),
            ("p \uf0a3(cid:1).05", "p □.05"),
            # It changes no number elsewhere.
            ("signi(cid:28)cant", "signicant"),
            ("1996(cid:1), and", "1996, and"),
            ("\uf0b7\n25 cells", "\n25 cells"),
            ("□ 5", "□ 5"),
        ):
            with self.subTest(text=text):
                self.assertEqual(_readable_signs(text), expected)

    def test_crossed_out_sign_is_one_character(self):
        for text, expected in (
            ("if i \u0338= j", "if i ≠ j"),
            ("if i\u0338∈N", "if i∉N"),
            # Unicode has no character for it, but writes the stroke behind.
            ("tau \u0338↑ or", "tau ↑\u0338 or"),
            # The stroke has its place already, or nothing to cross out.
            ("a =\u0338 b", "a =\u0338 b"),
            ("f(\u0338)", "f(\u0338)"),
        ):
            with self.subTest(text=text):
                self.assertEqual(_readable_signs(text), expected)


if __name__ == "__main__":
    unittest.main()
