"""Check shared OCR runtime failures and source-owned diagnostic reporting.

Use two temporary physical PDFs and deterministic recognition responses.
These checks preserve the raw page records and exercise the real repository
reader rather than a separate diagnostic-only ingestion path.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import builtins
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pypdf import PdfWriter

from kilin.sources import SourceFile, read_repository_files
from kilin.sources._extraction import PdfPageExtraction, _page_from_data
from kilin.sources._text_cache import _source_extraction_report
from kilin.sources.extensions import _pdf_ocr, sources_pdf


class TestOcrDiagnosticPolicy(unittest.TestCase):

    def test_legacy_missing_renderer_is_one_shared_failure(self):
        sources = []
        # The reported incident: 46 affected physical pages across nine PDFs.
        for name, count in zip("abcdefghi", (2, 1, 2, 5, 8, 2, 20, 3, 3)):
            records = tuple(PdfPageExtraction(
                page, "empty", diagnostic=(
                    f"OCR failed on page {page}: "
                    + ("OCR unavailable: PDF renderer: " if name == "i"
                       else "")
                    + "No module named 'pypdfium2'"
                ),
            ) for page in range(1, count + 1))
            sources.append(SourceFile(Path(name + ".pdf"),
                                      "\f" * (count - 1), records))
        report = _source_extraction_report(sources)
        self.assertEqual(len(report["diagnostics"]), 46)
        self.assertEqual(report["page_diagnostics"], [])
        groups = report["environment_diagnostics"]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0], {
            "message": "No module named 'pypdfium2'", "severity": "error",
            "page_count": 46, "sources": [
                {"path": source.path.as_posix(),
                 "pages": [record.page for record in source.pdf_pages]}
                for source in sources
            ],
        })
        self.assertEqual(report["recognized_pages"], 0)

    def test_page_outcomes_remain_distinct_from_runtime_failures(self):
        source = SourceFile(Path("paper.pdf"), "Text\f\f\f\f", (
            PdfPageExtraction(1, "native"),
            PdfPageExtraction(2, "empty", "OCR recognized no text."),
            PdfPageExtraction(3, "empty", "OCR failed on page 3: bad PDF"),
            PdfPageExtraction(4, "empty", "OCR failed on page 4: "
                              "OCR unavailable: Recognition engine: error"),
            PdfPageExtraction(5, "empty", "OCR recognized no text; "
                              "native text may be corrupted."),
        ))
        empty = SourceFile(Path("scan.pdf"), "", (
            PdfPageExtraction(1, "empty", "OCR recognized no text."),
        ))
        report = _source_extraction_report((source, empty))
        self.assertEqual(len(report["diagnostics"]), 5)
        self.assertEqual(report["page_diagnostics"], [
            {"path": "paper.pdf", "page": 2, "severity": "info",
             "message": "OCR recognized no text."},
            {"path": "paper.pdf", "page": 3, "severity": "error",
             "message": "bad PDF"},
            {"path": "paper.pdf", "page": 5, "severity": "warning",
             "message": "OCR recognized no text; native text may be "
                        "corrupted."},
            {"path": "scan.pdf", "page": 1, "severity": "warning",
             "message": "OCR recognized no text."},
        ])
        self.assertEqual(report["environment_diagnostics"], [{
            "message": "Recognition engine: error", "severity": "error",
            "page_count": 1, "sources": [{"path": "paper.pdf", "pages": [4]}],
        }])
        self.assertEqual(source.pdf_pages[2].diagnostic,
                         "OCR failed on page 3: bad PDF")

    def test_historical_page_schema_is_unchanged(self):
        from dataclasses import asdict

        page = PdfPageExtraction(1, "empty", "OCR recognized no text.")
        data = asdict(page)
        self.assertEqual(set(data), {
            "page", "method", "diagnostic", "engine_version", "model_id",
            "render_dpi", "confidence",
        })
        self.assertEqual(_page_from_data(data), page)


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
                    "message": "No module named 'pypdfium2'",
                    "severity": "error", "page_count": 4, "sources": [
                        {"path": "a.pdf", "pages": [1, 2]},
                        {"path": "b.pdf", "pages": [1, 2]},
                    ],
                }])
            with self.assertRaisesRegex(ValueError, "OCR failed on page 1"):
                read_repository_files(self.report, pdf_ocr_mode="force")
        self.assertEqual(len(attempts), 3)
        progress.assert_not_called()

    def test_native_pages_never_initialize_runtime(self):
        native = "Native text sufficient to avoid visual assessment."
        with (
            patch.object(sources_pdf, "_read_native_pages", return_value=(
                [native, native], [native, native],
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
