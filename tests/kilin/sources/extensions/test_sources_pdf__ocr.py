"""Exercise the explicit OCR policy without requiring recognition models.

The mixed fixture contains native text, a blank page, a scan, a scan with a
selectable page number, and a short native title. Real recognition is tested
separately when all optional dependencies are installed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from hashlib import sha256
from importlib.util import find_spec
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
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
    """Verify native-text decisions and bounded rendering."""

    def test_quality_checks(self) -> None:
        self.assertTrue(_pdf_ocr._needs_assessment("", ""))
        self.assertTrue(_pdf_ocr._needs_assessment("4", "4"))
        self.assertTrue(_pdf_ocr._needs_assessment("Title", "Title"))
        good = "An ordinary scientific text with several words."
        self.assertFalse(_pdf_ocr._needs_assessment(good, good))
        raw = good + "(cid:123)" * 80
        self.assertTrue(_pdf_ocr._needs_assessment(raw, good))

    def test_invalid_mode_is_rejected_before_io(self) -> None:
        with patch.object(sources_pdf, "PdfReader") as reader:
            with self.assertRaisesRegex(ValueError, "Invalid PDF OCR mode"):
                sources_pdf.read_pdf_with_ocr(
                    FIXTURE, RELATIVE, mode="invalid"
                )
        reader.assert_not_called()

    def test_render_resolution_and_limits(self) -> None:
        self.assertAlmostEqual(_pdf_ocr._render_scale(400, 500), 300 / 72)
        for width, height in ((10000, 10000), (1e7, 100), (100, 1e7)):
            scale = _pdf_ocr._render_scale(width, height)
            w, h = math.ceil(width * scale), math.ceil(height * scale)
            self.assertLessEqual(max(w, h), _pdf_ocr._MAX_SIDE)
            self.assertLessEqual(w * h, _pdf_ocr._MAX_PIXELS)
        for width in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _pdf_ocr._render_scale(width, 10)

    def test_image_overlap_does_not_inflate_coverage(self) -> None:
        obj = Mock()
        obj.get_bounds.return_value = (0, 0, 50, 50)
        page = Mock()
        page.get_bbox.return_value = (0, 0, 100, 100)
        page.get_objects.return_value = iter([obj] * 10)
        self.assertFalse(_pdf_ocr._needs_ocr(page, "4", "4", 3))

    def test_recognition_output_and_confidence(self) -> None:
        engine = Mock(return_value=SimpleNamespace(
            txts=("First", " ", "Second\fline"), scores=(0.8, 0.9, 1.0),
        ))
        text, confidence = _pdf_ocr._recognize_image(engine, object())
        self.assertEqual(text, "First\nSecond\nline")
        self.assertAlmostEqual(confidence, 0.9)
        engine.return_value.scores = (0.8, 0.9, float("nan"))
        self.assertIsNone(_pdf_ocr._recognize_image(engine, object())[1])

    def test_missing_and_corrupt_local_models_fail_closed(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            dist = Mock(version=_pdf_ocr.RAPIDOCR_VERSION)
            dist.locate_file.return_value = path
            models = (("Rec", "model.onnx", sha256(b"good").hexdigest()),)
            with (
                patch.object(_pdf_ocr, "distribution", return_value=dist),
                patch.object(_pdf_ocr, "_MODEL_FILES", models),
            ):
                with self.assertRaisesRegex(ValueError, "model missing"):
                    _pdf_ocr._local_model_paths()
                path.write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    _pdf_ocr._local_model_paths()
                path.write_bytes(b"good")
                self.assertEqual(
                    _pdf_ocr._local_model_paths(), {"Rec": path}
                )

    def test_engine_uses_local_paths_and_cpu(self) -> None:
        paths = {
            stage: Path(f"{stage}.onnx") for stage in ("Det", "Cls", "Rec")
        }
        ort = ModuleType("onnxruntime")
        ort.SessionOptions = Mock(return_value=SimpleNamespace())
        ort.InferenceSession = Mock()
        session = ort.InferenceSession.return_value
        session.get_modelmeta.return_value = SimpleNamespace(
            custom_metadata_map={"character": "A\nB\nC"},
        )
        rapid = ModuleType("rapidocr")
        rapid.EngineType = SimpleNamespace(ONNXRUNTIME="onnxruntime")
        rapid.RapidOCR = Mock()
        with (
            patch.object(_pdf_ocr, "_local_model_paths", return_value=paths),
            patch.dict(sys.modules, {"onnxruntime": ort, "rapidocr": rapid}),
        ):
            self.assertIs(_pdf_ocr._make_engine(), rapid.RapidOCR.return_value)
        params = rapid.RapidOCR.call_args.kwargs["params"]
        for stage, path in paths.items():
            self.assertEqual(params[f"{stage}.model_path"], str(path))
            self.assertEqual(params[f"{stage}.engine_type"], "onnxruntime")
        for backend in ("cuda", "dml", "cann", "coreml"):
            self.assertFalse(params[f"EngineConfig.onnxruntime.use_{backend}"])
        self.assertEqual(ort.InferenceSession.call_args.kwargs["providers"],
                         ["CPUExecutionProvider"])

    def test_missing_dictionary_prevents_engine_initialization(self) -> None:
        ort = ModuleType("onnxruntime")
        ort.SessionOptions = Mock(return_value=SimpleNamespace())
        ort.InferenceSession = Mock()
        session = ort.InferenceSession.return_value
        session.get_modelmeta.return_value = SimpleNamespace(
            custom_metadata_map={},
        )
        rapid = ModuleType("rapidocr")
        rapid.RapidOCR = Mock()
        with (
            patch.object(_pdf_ocr, "_local_model_paths", return_value={
                "Rec": Path("recognizer.onnx"),
            }),
            patch.dict(sys.modules, {"onnxruntime": ort, "rapidocr": rapid}),
        ):
            with self.assertRaisesRegex(ValueError, "dictionary is missing"):
                _pdf_ocr._make_engine()
        rapid.RapidOCR.assert_not_called()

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
        self.assertEqual(result.source_file.text, "First\nline\fSecond page")
        self.assertEqual(len(result.pages), 2)

    def test_missing_renderer_reports_auto_failure(self) -> None:
        with patch.dict(sys.modules, {"pypdfium2": None}):
            result = sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE)
            with self.assertRaisesRegex(ValueError, "OCR failed on page 1"):
                sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE, mode="force")
        self.assertEqual(result.source_file,
                         sources_pdf.read_source_file(FIXTURE, RELATIVE))
        self.assertIsNone(result.pages[0].diagnostic)
        self.assertIsNotNone(result.pages[2].diagnostic)

    def test_usable_native_text_requires_no_optional_packages(self) -> None:
        native = "A native scientific paragraph with ordinary text."
        with (
            patch.object(sources_pdf, "_read_native_pages", return_value=(
                [native], [native],
            )),
            patch.dict(sys.modules, {"pypdfium2": None, "rapidocr": None}),
        ):
            result = sources_pdf.read_pdf_with_ocr(FIXTURE, RELATIVE)
        self.assertEqual(result.source_file.text, native)
        self.assertEqual(result.pages[0].method, "native")
        self.assertIsNone(result.pages[0].diagnostic)

    def test_off_matches_existing_reader(self) -> None:
        with patch.object(_pdf_ocr, "_make_engine") as engine:
            native = sources_pdf.read_source_file(FIXTURE, RELATIVE)
            result = sources_pdf.read_pdf_with_ocr(
                FIXTURE, RELATIVE, mode="off"
            )
        engine.assert_not_called()
        self.assertEqual(result.source_file, native)
        self.assertEqual([r.method for r in result.pages], [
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
        self.assertEqual([r.page for r in result.pages], list(range(1, 6)))
        self.assertEqual([r.method for r in result.pages], [
            "native", "empty", "ocr", "ocr", "native",
        ])
        self.assertEqual(result.pages[2].confidence, 0.91)
        self.assertAlmostEqual(result.pages[2].render_dpi, 300.0)
        self.assertEqual(result.pages[2].engine_version, "3.10.0")
        self.assertTrue(result.pages[2].model_id)
        native = sources_pdf.read_source_file(FIXTURE, RELATIVE)
        pages = result.source_file.text.split("\f")
        self.assertEqual(pages[0], native.text.split("\f")[0])
        self.assertEqual(pages[4], native.text.split("\f")[4])
        self.assertEqual(pages[2:4], ["Recognized scan"] * 2)
        units = sources_pdf.extract_source_units(result.source_file)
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
            result.source_file,
            sources_pdf.read_source_file(FIXTURE, RELATIVE),
        )
        self.assertIsNone(result.pages[1].diagnostic)
        self.assertIn("missing OCR", result.pages[2].diagnostic)
        self.assertIn("missing OCR", result.pages[3].diagnostic)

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
        self.assertEqual(result.source_file.text.split("\f"),
                         ["OCR replacement"] * 5)
        self.assertTrue(all(r.method == "ocr" for r in result.pages))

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
        self.assertEqual(result.pages[3].method, "native")
        self.assertEqual(result.pages[2].method, "empty")
        self.assertIn("no text", result.pages[2].diagnostic)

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
        self.assertEqual(result.pages[2].method, "ocr")
        self.assertEqual(result.pages[3].method, "ocr")
        self.assertIn("SCANNED PAGE TEST", result.source_file.text.upper())
        self.assertIn("LOCAL OCR RECOGNITION", result.source_file.text.upper())


if __name__ == "__main__":
    unittest.main()
