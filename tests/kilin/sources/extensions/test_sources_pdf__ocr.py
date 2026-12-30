"""Exercise the explicit OCR policy without requiring recognition models.

The mixed fixture contains native text, a blank page, a scan, a scan with a
selectable page number, and a short native title. Real recognition is tested
separately when all optional dependencies are installed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from importlib.util import find_spec
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin.sources.extensions import _pdf_ocr, sources_pdf

FIXTURE = Path(__file__).parent / "fixtures" / "ocr_mixed.pdf"
RELATIVE = Path("papers/mixed.pdf")
_HAS_RENDERER = all(find_spec(name) for name in ("pypdfium2", "PIL"))
_HAS_OCR = _HAS_RENDERER and all(
    find_spec(name) for name in ("rapidocr", "onnxruntime")
)


class TestOcrPolicy(unittest.TestCase):
    """Check how the reader combines native text with recognized pages."""

    def test_invalid_mode_is_rejected_before_io(self) -> None:
        with patch.object(sources_pdf, "PdfReader") as reader:
            with self.assertRaisesRegex(ValueError, "Invalid PDF OCR mode"):
                sources_pdf.read_pdf_with_ocr(
                    FIXTURE, RELATIVE, mode="invalid"
                )
        reader.assert_not_called()

    def test_form_feed_in_native_fallback_is_not_a_page_boundary(self) -> None:
        reader = SimpleNamespace(is_encrypted=False, pages=[
            SimpleNamespace(extract_text=lambda: "First\fline"),
            SimpleNamespace(extract_text=lambda: "Second page"),
        ])
        with (
            patch.object(sources_pdf, "PdfReader", return_value=reader),
            patch.object(sources_pdf, "_layout_pages", return_value=None),
        ):
            result = sources_pdf.read_pdf_with_ocr(
                FIXTURE, RELATIVE, mode="off"
            )
            native = sources_pdf.read_source_file(FIXTURE, RELATIVE)
        self.assertEqual(result.text, "First\nline\fSecond page")
        self.assertEqual(len(result.pdf_pages), 2)
        self.assertEqual(native.text, result.text)

    def test_missing_renderer_reports_auto_failure(self) -> None:
        with patch.dict(sys.modules, {"pypdfium2": None}):
            result = sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE)
            with self.assertRaisesRegex(ValueError, "OCR failed on page 1"):
                sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE, mode="force")
        self.assertEqual(
            result.text, sources_pdf.read_source_file(FIXTURE, RELATIVE).text,
        )
        self.assertIsNone(result.pdf_pages[0].diagnostic)
        self.assertIsNotNone(result.pdf_pages[2].diagnostic)

    def test_usable_native_text_requires_no_optional_packages(self) -> None:
        native = "A native scientific paragraph with ordinary text."
        with (
            patch.object(sources_pdf, "_read_native_pages", return_value=(
                [native], [native], [],
            )),
            patch.dict(sys.modules, {"pypdfium2": None, "rapidocr": None}),
        ):
            result = sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE)
        self.assertEqual(result.text, native)
        self.assertEqual(result.pdf_pages[0].method, "native")
        self.assertIsNone(result.pdf_pages[0].diagnostic)

    def test_off_reads_the_same_as_the_plain_reader(self) -> None:
        with patch.object(_pdf_ocr, "_make_engine") as engine:
            native = sources_pdf.read_source_file(FIXTURE, RELATIVE)
            result = sources_pdf.read_pdf_with_ocr(
                FIXTURE, RELATIVE, mode="off"
            )
        engine.assert_not_called()
        self.assertEqual((result.path, result.text),
                         (native.path, native.text))
        self.assertEqual([r.method for r in result.pdf_pages], [
            "native", "empty", "empty", "native", "native",
        ])


@unittest.skipUnless(_HAS_RENDERER, "Optional PDFium renderer unavailable")
class TestOcrRendering(unittest.TestCase):
    """Render actual mixed PDFs while mocking only the recognizer."""

    def test_auto_preserves_native_and_blank_pages(self) -> None:
        engine = Mock(return_value=SimpleNamespace(
            txts=("Recognized scan",), scores=(0.91,),
        ))
        before = FIXTURE.read_bytes()
        with patch.object(_pdf_ocr, "_make_engine", return_value=engine) as c:
            result = sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE)
        c.assert_called_once()
        self.assertEqual(engine.call_count, 2)
        self.assertEqual(FIXTURE.read_bytes(), before)
        self.assertEqual([r.page for r in result.pdf_pages], list(range(1, 6)))
        self.assertEqual([r.method for r in result.pdf_pages], [
            "native", "empty", "ocr", "ocr", "native",
        ])
        self.assertEqual(result.pdf_pages[2].confidence, 0.91)
        self.assertAlmostEqual(result.pdf_pages[2].render_dpi, 300.0)
        self.assertEqual(result.pdf_pages[2].engine_version, "3.10.0")
        self.assertTrue(result.pdf_pages[2].model_id)
        native = sources_pdf.read_source_file(FIXTURE, RELATIVE)
        pages = result.text.split("\f")
        self.assertEqual(pages[0], native.text.split("\f")[0])
        self.assertEqual(pages[4], native.text.split("\f")[4])
        self.assertEqual(pages[2:4], ["Recognized scan"] * 2)
        units = sources_pdf.extract_source_units(result)
        self.assertEqual([unit.section for unit in units], [
            "Page 1", "Page 3", "Page 4", "Page 5",
        ])

    def test_auto_missing_engine_keeps_native_and_reports_omission(
        self,
    ) -> None:
        with patch.object(
            _pdf_ocr, "_make_engine", side_effect=ImportError("missing OCR")
        ) as engine:
            result = sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE)
        engine.assert_called_once()
        self.assertEqual(
            result.text,
            sources_pdf.read_source_file(FIXTURE, RELATIVE).text,
        )
        self.assertIsNone(result.pdf_pages[1].diagnostic)
        self.assertIn("missing OCR", result.pdf_pages[2].diagnostic)
        self.assertIn("missing OCR", result.pdf_pages[3].diagnostic)

    def test_force_recognizes_every_page(self) -> None:
        engine = Mock(return_value=SimpleNamespace(
            txts=("OCR replacement",), scores=(0.8,),
        ))
        with (
            patch.object(_pdf_ocr, "_make_engine", return_value=engine),
            patch.object(sources_pdf, "_layout_pages") as native,
        ):
            result = sources_pdf.read_pdf_with_ocr(
                FIXTURE, RELATIVE, mode="force"
            )
        native.assert_not_called()
        self.assertEqual(engine.call_count, 5)
        self.assertEqual(result.text.split("\f"),
                         ["OCR replacement"] * 5)
        self.assertTrue(all(r.method == "ocr" for r in result.pdf_pages))

    def test_force_fails_instead_of_falling_back(self) -> None:
        with patch.object(
            _pdf_ocr, "_make_engine", side_effect=ImportError("missing OCR")
        ):
            with self.assertRaisesRegex(ValueError, "page 1.*missing OCR"):
                sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE, mode="force")

    def test_blank_recognition_does_not_replace_native_text(self) -> None:
        engine = Mock(return_value=SimpleNamespace(txts=None, scores=None))
        with patch.object(_pdf_ocr, "_make_engine", return_value=engine):
            result = sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE)
        self.assertEqual(result.pdf_pages[3].method, "native")
        self.assertEqual(result.pdf_pages[2].method, "empty")
        self.assertIn("no text", result.pdf_pages[2].diagnostic)

    def test_unreadable_scan_reports_missing_ocr(self) -> None:
        from pypdf import PdfReader, PdfWriter

        with TemporaryDirectory() as directory:
            target = Path(directory) / "scan.pdf"
            writer = PdfWriter()
            writer.add_page(PdfReader(FIXTURE).pages[2])
            with target.open("wb") as stream:
                writer.write(stream)
            with patch.object(
                _pdf_ocr, "_make_engine", side_effect=ImportError("no OCR")
            ):
                with self.assertRaisesRegex(ValueError, "no OCR"):
                    sources_pdf.read_pdf_with_ocr(target, RELATIVE)

    def test_encrypted_pdf_rejected_before_ocr(self) -> None:
        from pypdf import PdfWriter

        with TemporaryDirectory() as directory:
            target = Path(directory) / "encrypted.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=400, height=500)
            writer.encrypt("password")
            with target.open("wb") as stream:
                writer.write(stream)
            with patch.object(_pdf_ocr, "_make_engine") as engine:
                with self.assertRaisesRegex(ValueError, "Encrypted PDF"):
                    sources_pdf.read_pdf_with_ocr(target, RELATIVE)
            engine.assert_not_called()


@unittest.skipUnless(_HAS_OCR, "Optional local recognition unavailable")
class TestRealOcr(unittest.TestCase):
    """Check real CPU recognition and forbid upstream downloads."""

    def test_bundled_models_recognize_scan_offline(self) -> None:
        from rapidocr.utils.download_file import DownloadFile

        with patch.object(
            DownloadFile, "run", side_effect=AssertionError("OCR download")
        ) as download:
            result = sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE)
        download.assert_not_called()
        self.assertEqual(result.pdf_pages[2].method, "ocr")
        self.assertEqual(result.pdf_pages[3].method, "ocr")
        self.assertIn("SCANNED PAGE TEST", result.text.upper())
        self.assertIn("LOCAL OCR RECOGNITION", result.text.upper())


if __name__ == "__main__":
    unittest.main()
