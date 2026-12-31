"""Check the choice and the recognition of pages, and one runtime per batch.

The batches read two temporary PDFs through the real repository reader, with
fixed replies instead of a recognition model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import builtins
from hashlib import sha256
from importlib.metadata import PackageNotFoundError
from importlib.util import find_spec
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from pypdf import PdfWriter

from kilin.sources import read_repository_files
from kilin.sources._text_cache import _source_extraction_report
from kilin.sources.extensions import _pdf_ocr, sources_pdf


class TestPageRecognition(unittest.TestCase):
    """Check which pages are recognized, how, and with which local files."""

    def test_quality_checks(self) -> None:
        self.assertTrue(_pdf_ocr._needs_assessment("", ""))
        self.assertTrue(_pdf_ocr._needs_assessment("4", "4"))
        self.assertTrue(_pdf_ocr._needs_assessment("Title", "Title"))
        good = "An ordinary scientific text with several words."
        self.assertFalse(_pdf_ocr._needs_assessment(good, good))
        raw = good + "(cid:123)" * 80
        self.assertTrue(_pdf_ocr._needs_assessment(raw, good))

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
        with self.assertRaisesRegex(ValueError, "exceed rendering limits"):
            _pdf_ocr._render_scale(1e200, 1e200)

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
        engine.return_value.scores = (0.8, 0.9)
        self.assertIsNone(_pdf_ocr._recognize_image(engine, object())[1])
        engine.return_value.txts = ("First", None)
        with self.assertRaisesRegex(ValueError, "Invalid OCR recognition"):
            _pdf_ocr._recognize_image(engine, object())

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

    def test_missing_packages_have_an_identity_of_their_own(self) -> None:
        def installed(name: str) -> SimpleNamespace:
            if name in missing:
                raise PackageNotFoundError(name)
            return SimpleNamespace(version=versions.get(name, "1.0"))

        missing, versions = set(), {}
        with (
            patch.object(_pdf_ocr, "distribution", side_effect=installed),
            patch.object(_pdf_ocr, "_local_model_paths") as models,
        ):
            complete = _pdf_ocr._ocr_environment_identity()
            self.assertTrue(complete["models_valid"])
            self.assertTrue(_pdf_ocr._ocr_available())
            versions["onnxruntime"] = "2.0"
            self.assertNotEqual(_pdf_ocr._ocr_environment_identity(),
                                complete)
            missing.add("pypdfium2")
            self.assertIsNone(_pdf_ocr._ocr_environment_identity()
                              ["packages"]["pypdfium2"])
            self.assertFalse(_pdf_ocr._ocr_available())
            missing.clear()
            models.side_effect = ValueError("Local OCR model missing: det")
            self.assertFalse(_pdf_ocr._ocr_available())

    def test_another_version_of_the_package_is_refused(self) -> None:
        with patch.object(_pdf_ocr, "distribution",
                          return_value=SimpleNamespace(version="3.9.0")):
            with self.assertRaisesRegex(ValueError, "3.10.0 is required"):
                _pdf_ocr._local_model_paths()


class TestPagesWithoutRecognition(unittest.TestCase):
    """Automatic mode keeps the native text and says why; forced mode stops."""

    def _recognize(self, mode, *, pages=2, opens=True, reply="Scan"):
        """Recognize two pages with a renderer and an engine of the test."""

        document = MagicMock()
        document.__enter__.return_value = document
        document.__len__.return_value = pages
        pdfium = Mock()
        pdfium.PdfDocument.side_effect = (
            None if opens else ValueError("damaged file")
        )
        pdfium.PdfDocument.return_value = document
        runtime = _pdf_ocr._OcrRuntime()
        runtime._renderer = (pdfium, 3)
        runtime._engine = Mock(return_value=SimpleNamespace(
            txts=(reply,), scores=(0.9,),
        ))
        with patch.object(_pdf_ocr, "_render_page",
                          return_value=(MagicMock(), 300.0)):
            return _pdf_ocr._recognize_pages(
                Path("paper.pdf"), ["", "7"], ["", "7"], mode, str,
                runtime=runtime,
            )

    def test_a_document_that_does_not_open_or_fit(self) -> None:
        for options, message in (({"opens": False}, "damaged file"),
                                 ({"pages": 3}, "page counts differ")):
            with self.subTest(message=message):
                pages, records = self._recognize("auto", **options)
                self.assertEqual(pages, ["", "7"])
                self.assertEqual([record.method for record in records],
                                 ["empty", "native"])
                for record in records:
                    self.assertIn(message, record.diagnostic)
                with self.assertRaisesRegex(ValueError, message):
                    self._recognize("force", **options)

    def test_one_page_that_cannot_be_judged_does_not_stop_the_others(self):
        with patch.object(_pdf_ocr, "_needs_ocr",
                          side_effect=(RuntimeError("broken page"), True)):
            pages, records = self._recognize("auto")
        self.assertEqual(pages, ["", "Scan"])
        self.assertEqual(records[0].diagnostic,
                         "OCR failed on page 1: broken page")
        self.assertEqual((records[1].method, records[1].diagnostic),
                         ("ocr", None))

    def test_forced_mode_never_keeps_native_text(self) -> None:
        pages, records = self._recognize("force", reply=" ")
        self.assertEqual(pages, ["", ""])
        self.assertEqual([record.method for record in records],
                         ["empty", "empty"])
        self.assertEqual(records[1].diagnostic, "OCR recognized no text.")


class TestBatchOcrRuntime(unittest.TestCase):

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name in ("a.pdf", "b.pdf"):
            writer = PdfWriter()
            for _ in range(2):
                writer.add_blank_page(width=72, height=72)
            with (self.root / name).open("wb") as stream:
                writer.write(stream)
        (self.root / "notes.txt").write_text("Native notes.", encoding="utf-8")
        self.report = {"repository": str(self.root),
                       "selected_files": ["a.pdf", "b.pdf", "notes.txt"]}

    def test_renderer_import_failure_attempted_once_per_batch(self):
        original = builtins.__import__
        attempts = []

        def importing(name, *args, **kwargs):
            if name == "pypdfium2":
                attempts.append(name)
                raise ModuleNotFoundError("No module named 'pypdfium2'")
            return original(name, *args, **kwargs)

        progress = Mock()
        with patch("builtins.__import__", side_effect=importing):
            for count in (1, 2):
                sources = read_repository_files(
                    self.report, pdf_ocr_mode="auto", allow_empty_pdfs=True,
                    ocr_progress_callback=progress,
                )
                self.assertEqual(len(attempts), count)
                self.assertEqual(sources[-1].text, "Native notes.")
                report = _source_extraction_report(sources)
                self.assertEqual(report["page_diagnostics"], [])
                self.assertEqual(report["environment_diagnostics"], [{
                    "message": "PDF renderer: No module named 'pypdfium2'",
                    "severity": "error", "page_count": 4, "sources": [
                        {"path": "a.pdf", "pages": [1, 2]},
                        {"path": "b.pdf", "pages": [1, 2]},
                    ],
                }])
            with self.assertRaisesRegex(ValueError, "OCR failed on page 1"):
                read_repository_files(self.report, pdf_ocr_mode="force")
        self.assertEqual(len(attempts), 3)
        progress.assert_not_called()

    def test_a_trial_needs_the_renderer_and_the_engine(self):
        no_renderer = patch.object(
            _pdf_ocr._OcrRuntime, "renderer",
            side_effect=_pdf_ocr._OcrUnavailable("No renderer"))
        renderer = patch.object(_pdf_ocr._OcrRuntime, "renderer")
        for drawing, engine, expected in (
            (renderer, None, True),
            (renderer, OSError("No system library"), False),
            (no_renderer, None, False),
        ):
            with (self.subTest(expected=expected, engine=engine), drawing,
                  patch.object(_pdf_ocr, "_make_engine", side_effect=engine)):
                self.assertEqual(_pdf_ocr._ocr_starts(), expected)

    def test_native_pages_never_initialize_runtime(self):
        native = "Native text sufficient to avoid visual assessment."
        with (
            patch.object(sources_pdf, "_read_native_pages", return_value=(
                [native, native], [native, native], [],
            )),
            patch.object(_pdf_ocr._OcrRuntime, "renderer") as renderer,
            patch.object(_pdf_ocr, "_make_engine") as recognizer,
        ):
            for mode in ("auto", "off"):
                sources = read_repository_files(self.report,
                                                pdf_ocr_mode=mode)
                self.assertEqual(sources[0].text, native + "\f" + native)
        renderer.assert_not_called()
        recognizer.assert_not_called()

    @unittest.skipUnless(find_spec("pypdfium2"), "PDFium not installed")
    def test_recognizer_failure_is_shared_but_next_batch_retries(self):
        progress = Mock()
        with (
            patch.object(_pdf_ocr, "_needs_ocr", return_value=True),
            patch.object(_pdf_ocr, "_make_engine", side_effect=ValueError(
                "invalid local model"
            )) as factory,
            patch.object(_pdf_ocr, "_render_page") as render,
        ):
            for count in (1, 2):
                sources = read_repository_files(
                    self.report, pdf_ocr_mode="auto", allow_empty_pdfs=True,
                    ocr_progress_callback=progress,
                )
                self.assertEqual(factory.call_count, count)
                self.assertEqual(progress.call_count, count)
                report = _source_extraction_report(sources)
                self.assertEqual(len(report["environment_diagnostics"]), 1)
                self.assertEqual(report["environment_diagnostics"][0]
                                 ["page_count"], 4)
                self.assertEqual(report["page_diagnostics"], [])
            render.assert_not_called()

    @unittest.skipUnless(find_spec("pypdfium2"), "PDFium not installed")
    def test_successful_recognizer_reused_and_page_failures_stay_local(self):
        engine = Mock(return_value=SimpleNamespace(
            txts=("Recognized words",), scores=(0.91,),
        ))
        original = _pdf_ocr._render_page
        attempts = []

        def render(page):
            attempts.append(page)
            if len(attempts) == 1:
                raise ValueError("Invalid page dimensions")
            return original(page)

        with (
            patch.object(_pdf_ocr, "_needs_ocr", return_value=True),
            patch.object(_pdf_ocr, "_make_engine", return_value=engine)
            as factory,
            patch.object(_pdf_ocr, "_render_page", side_effect=render),
        ):
            sources = read_repository_files(
                self.report, pdf_ocr_mode="auto", allow_empty_pdfs=True,
            )
        factory.assert_called_once()
        self.assertEqual(engine.call_count, 3)
        report = _source_extraction_report(sources)
        self.assertEqual(report["recognized_documents"], 2)
        self.assertEqual(report["recognized_pages"], 3)
        self.assertEqual(report["environment_diagnostics"], [])
        self.assertEqual(report["page_diagnostics"], [{
            "path": "a.pdf", "page": 1, "message": "Invalid page dimensions",
            "severity": "error",
        }])
        self.assertEqual(sources[0].pdf_pages[0].method, "empty")
        self.assertTrue(all(page.method == "ocr"
                            for page in sources[1].pdf_pages))


if __name__ == "__main__":
    unittest.main()
