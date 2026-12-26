"""Check the record of a PDF page and how it has to fit the text."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import asdict, replace
import unittest

import kilin
from kilin.sources._extraction import PdfPageExtraction, _page_from_data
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

    def test_historical_page_schema_is_unchanged(self):
        from dataclasses import asdict

        page = PdfPageExtraction(1, "empty", "OCR recognized no text.")
        data = asdict(page)
        self.assertEqual(set(data), {
            "page", "method", "diagnostic", "engine_version", "model_id",
            "render_dpi", "confidence",
        })
        self.assertEqual(_page_from_data(data), page)


if __name__ == "__main__":
    unittest.main()
