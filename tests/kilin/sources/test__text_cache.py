"""Check the cache of the extracted text, and the report of what was read.

The manifest is built from physical bytes, not a synthetic scan report.
Questions about text that was read before never start recognition.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import rag
from kilin.repository import build_repository_manifest
from kilin.sources import SourceFile
from kilin.sources._extraction import PdfPageExtraction
from kilin.sources import _text_cache as cache
from kilin.sources._text_cache import _source_extraction_report
from kilin.source_views import SourceViewConflict
from tests.kilin._ocr_support import _sample_source
from tests.kilin._rag_support import _session
from tests.kilin.tools._shared._support import chunk


class TestPdfTextCache(unittest.TestCase):

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.session = _session(self.root)
        self.indexes = self.session.project.indexes
        self.identity = "accepted-local-resources"
        self.settings = {"pdf_ocr_identity": self.identity}
        self.session._prepared_index_metadata = self.settings
        self.pdf = SourceFile(Path("paper.PDF"), "first\fsecond\f", (
            PdfPageExtraction(1, "native"),
            PdfPageExtraction(2, "ocr", engine_version="3.10.0",
                              model_id="test", render_dpi=300.0),
            PdfPageExtraction(3, "empty", diagnostic="No recognized text."),
        ))
        names = ["paper.PDF", "missing.pdf", "notes.txt"]
        for name in names:
            (self.root / name).write_bytes(name.encode())
        self.manifest = build_repository_manifest({
            "repository": str(self.root), "complete": True,
            "selected_files": names,
        })
        self.session._current_index_source_state = self.manifest
        self.digest = self.manifest["files"]["paper.PDF"]["sha256"]
        self.entries = {
            "paper.PDF": cache._source_text_cache_entry(
                self.pdf, self.digest, self.identity,
            ),
            "removed.pdf": cache._source_text_cache_entry(
                replace(self.pdf, path=Path("removed.pdf")),
                self.digest, self.identity,
            ),
        }
        cache._write_text_cache(self.indexes, self.entries)

    def test_summary_reads_actual_accepted_manifest(self):
        self.assertNotIn("selected_files", self.manifest)
        with patch.object(cache, "_ocr_environment_identity",
                          side_effect=AssertionError("resource inspection")):
            self.assertEqual(self.session._pdf_ocr_summary(), {
                "selected_pdf_count": 2, "recognized_documents": 1,
                "recognized_pages": 1, "missing_cache_count": 1,
                "diagnostics": [{"path": "paper.PDF", "page": 3,
                                 "message": "No recognized text."}],
                "page_diagnostics": [{
                    "path": "paper.PDF", "page": 3,
                    "message": "No recognized text.", "severity": "warning",
                }],
                "environment_diagnostics": [],
            })
            self.assertEqual(self.session._cached_pdf_source(
                self.pdf.path, self.digest,
            ), self.pdf)
        self.assertFalse(cache._pdf_cache_current(
            self.indexes, self.manifest, self.identity,
        ))

    def test_native_only_settings_do_not_reuse_older_ocr(self):
        self.session._prepared_index_metadata = {}
        self.assertEqual(self.session._pdf_ocr_summary(), {
            "selected_pdf_count": 2, "recognized_documents": 0,
            "recognized_pages": 0, "missing_cache_count": 0,
            "diagnostics": [], "page_diagnostics": [],
            "environment_diagnostics": [],
        })
        self.assertIsNone(self.session._cached_pdf_source(
            self.pdf.path, self.digest,
        ))

    def test_stale_and_malformed_records_are_not_counted(self):
        for field, value in (("pdf_identity", "different"),
                             ("sha256", "different"),
                             ("pdf_pages", [])):
            with self.subTest(field=field):
                entries = dict(self.entries)
                entries["paper.PDF"] = dict(entries["paper.PDF"],
                                            **{field: value})
                cache._write_text_cache(self.indexes, entries)
                summary = self.session._pdf_ocr_summary()
                self.assertEqual(summary["recognized_pages"], 0)
                self.assertEqual(summary["missing_cache_count"], 2)
                self.assertEqual(summary["diagnostics"], [])
                with self.assertRaises(SourceViewConflict):
                    self.session._cached_pdf_source(
                        self.pdf.path, self.digest,
                    )

    def test_cache_identity_and_representation_are_preserved(self):
        with patch.object(rag, "_ocr_environment_identity",
                          return_value={"available": True}):
            identity = rag._pdf_text_cache_identity("auto")
        self.assertEqual(identity, cache._pdf_text_cache_identity(
            "auto", environment_identity=lambda: {"available": True},
        ))
        settings = cache._pdf_index_metadata(
            (".txt",), "auto", ("paper.PDF",),
            identity_for=lambda mode: identity,
        )
        self.assertEqual(settings["pdf_ocr_identity"], identity)
        self.assertEqual(cache._pdf_index_metadata((".txt",), "auto"), {})
        self.assertTrue(cache._extraction_only_change(
            {"backend": "mlx"}, {"backend": "mlx", **settings},
        ))
        self.assertFalse(cache._extraction_only_change(
            {"backend": "mlx"}, {"backend": "torch", **settings},
        ))
        item = chunk("a", "Text", path="paper.PDF")
        hashes = cache._extraction_hashes((item.path, Path("notes.txt")),
                                         {item.path: [item]})
        self.assertEqual(set(hashes), {item.path})
        self.assertNotEqual(hashes, cache._extraction_hashes(
            (item.path,), {},
        ))

    def test_cache_invalid_metadata_is_discarded(self):
        entry = rag._source_text_cache_entry(_sample_source(), "hash", "id")
        self.assertEqual(rag._source_from_text_cache(Path("paper.pdf"), entry),
                         _sample_source())
        entry["pdf_pages"][2]["method"] = "native"
        with TemporaryDirectory() as folder:
            indexes = Path(folder)
            rag._write_text_cache(indexes, {
                "paper.pdf": entry, "notes.txt": {"sha256": "h", "text": "x"},
            })
            self.assertEqual(set(rag._read_text_cache(indexes)), {"notes.txt"})

    def test_a_damaged_file_loses_only_its_damaged_entries(self):
        good = {"sha256": "h", "text": "x"}
        path = self.indexes / "source_text.json"
        path.write_text(json.dumps({
            "good.txt": good, "list.txt": ["h", "x"], "null.txt": None,
            "no text.txt": {"sha256": "h"},
            "number.txt": {"sha256": "h", "text": 1},
            "no hash.txt": {"text": "x"},
        }), encoding="utf-8")
        self.assertEqual(cache._read_text_cache(self.indexes),
                         {"good.txt": good})
        for text in ("[]", '"text"', '{"good.txt": {"sha256"', ""):
            with self.subTest(text=text):
                path.write_text(text, encoding="utf-8")
                self.assertEqual(cache._read_text_cache(self.indexes), {})
        path.unlink()
        self.assertEqual(cache._read_text_cache(self.indexes), {})

    def test_only_forced_recognition_needs_its_packages(self):
        for mode, available, works in (("force", False, False),
                                       ("force", True, True),
                                       ("auto", False, True)):
            with self.subTest(mode=mode, available=available), patch.object(
                cache, "_ocr_available", return_value=available,
            ):
                if works:
                    settings = cache._pdf_index_metadata(
                        (".pdf",), mode, identity_for=str.upper,
                    )
                    self.assertEqual(settings["pdf_ocr_mode"], mode)
                    self.assertEqual(settings["pdf_ocr_identity"],
                                     mode.upper())
                else:
                    with self.assertRaisesRegex(ValueError, "requires local"):
                        cache._pdf_index_metadata(
                            (".pdf",), mode, identity_for=str.upper,
                        )
        with self.assertRaisesRegex(ValueError, "Invalid PDF OCR mode"):
            cache._pdf_text_cache_identity("always")

    def test_projects_without_pdfs_need_no_recognized_text(self):
        notes = {"files": {"notes.txt": {"sha256": "h"}}}
        for manifest, identity in ((notes, self.identity),
                                   (self.manifest, None)):
            with self.subTest(identity=identity):
                self.assertTrue(cache._pdf_cache_current(
                    self.indexes, manifest, identity,
                ))


class TestSourceExtractionReport(unittest.TestCase):

    def test_legacy_missing_renderer_is_one_shared_failure(self):
        sources = []
        # 46 pages of nine PDFs, all without the package that draws pages.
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


if __name__ == "__main__":
    unittest.main()
