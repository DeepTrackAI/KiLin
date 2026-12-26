"""Verify page progress and cached OCR status without loading language models.

The optional PDFium renderer reads the mixed physical PDF fixture. A mocked
recognizer makes page order, callback behavior and cache reuse deterministic.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import kilin
from kilin import rag
from kilin.gui.engine import ChatEngine
from kilin.sources.extensions import _pdf_ocr
from tests.kilin._ocr_support import FIXTURE, _sample_source
from tests.kilin._rag_support import _session, _source_project
from tests.kilin.retrievals._support import FakeEmbeddings


@unittest.skipUnless(all(find_spec(name) for name in ("pypdfium2", "PIL")),
                     "PDFium and Pillow are required for real rendering")
class TestOcrProgress(unittest.TestCase):

    def test_candidate_progress_and_callback_errors(self):
        report = {"repository": str(FIXTURE.parent),
                  "selected_files": [FIXTURE.name]}
        progress = Mock()
        engine = Mock(return_value=SimpleNamespace(
            txts=("Recognized scan",), scores=(0.91,),
        ))
        with patch.object(_pdf_ocr, "_make_engine", return_value=engine):
            kilin.read_repository_files(report, pdf_ocr_mode="auto",
                                       ocr_progress_callback=progress)
            self.assertEqual([call.args for call in progress.call_args_list], [
                (Path(FIXTURE.name), 3, 5), (Path(FIXTURE.name), 4, 5),
            ])
            self.assertEqual(engine.call_count, 2)
            progress.reset_mock()
            engine.reset_mock()
            progress.side_effect = RuntimeError("Stopped")
            with self.assertRaisesRegex(RuntimeError, "Stopped"):
                kilin.read_repository_files(report, pdf_ocr_mode="auto",
                                           ocr_progress_callback=progress)
            engine.assert_not_called()
        with self.assertRaises(ValueError):
            kilin.read_repository_files(report, ocr_progress_callback=1)

    def test_index_progress_is_not_replayed_when_cache_is_reused(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            session = _session(root)
            session.project = _source_project(root)
            session.project.source.mkdir()
            session.project.indexes.mkdir()
            copyfile(FIXTURE, session.project.source / "paper.pdf")
            report = {"repository": str(session.project.source),
                      "selected_files": ["paper.pdf"]}
            embedding = SimpleNamespace(count_tokens=lambda text: len(
                text.split()
            ))
            received = []
            session.progress_callback = received.append
            engine = Mock(return_value=SimpleNamespace(
                txts=("Recognized scan",), scores=(0.91,),
            ))
            with patch.object(_pdf_ocr, "_make_engine", return_value=engine):
                session._prepare_source(embedding, report,
                                        pdf_ocr_mode="auto")
                messages = [event.message for event in received
                            if event.stage == "recognizing_pdf"]
                self.assertEqual(len(messages), 2)
                self.assertIn("paper.pdf", messages[0])
                self.assertIn("Page 3 of 5", messages[0])
                self.assertIn("Page 4 of 5", messages[1])
                received.clear()
                session._prepare_source(embedding, report,
                                        pdf_ocr_mode="auto")
                self.assertFalse(any(event.stage == "recognizing_pdf"
                                     for event in received))
                self.assertEqual(engine.call_count, 2)


    def test_unreadable_scan_is_reported_without_recognition(self):
        from pypdf import PdfReader, PdfWriter

        with TemporaryDirectory() as folder:
            root = Path(folder)
            session = _session(root)
            project = _source_project(root)
            project.source.mkdir()
            project.indexes.mkdir()
            writer = PdfWriter()
            writer.add_page(PdfReader(FIXTURE).pages[2])
            target = project.source / "scan.pdf"
            with target.open("wb") as handle:
                writer.write(handle)
            session.project = project
            embedding = SimpleNamespace(count_tokens=lambda text: len(
                text.split()
            ))
            with patch.object(_pdf_ocr, "_make_engine", side_effect=ValueError(
                "local OCR dependencies unavailable"
            )):
                chunks, _ = session._prepare_source(
                    embedding, {"repository": str(project.source),
                                "selected_files": ["scan.pdf"]},
                    pdf_ocr_mode="auto",
                )
            self.assertEqual(chunks, [])
            entry = rag._read_text_cache(project.indexes)["scan.pdf"]
            session._prepared_index_metadata = {
                "pdf_ocr_identity": entry["pdf_identity"],
            }
            session._current_index_source_state = {
                "selected_files": ["scan.pdf"],
                "files": {"scan.pdf": {
                    "sha256": sha256(target.read_bytes()).hexdigest(),
                }},
            }
            summary = session._pdf_ocr_summary()
            self.assertEqual(summary["selected_pdf_count"], 1)
            self.assertEqual(summary["recognized_pages"], 0)
            self.assertEqual(summary["missing_cache_count"], 0)
            self.assertEqual(len(summary["diagnostics"]), 1)
            self.assertEqual(summary["diagnostics"][0]["page"], 1)
            self.assertEqual(summary["page_diagnostics"], [])
            self.assertEqual(summary["environment_diagnostics"], [{
                "message": "Recognition engine: local OCR dependencies "
                           "unavailable",
                "severity": "error", "page_count": 1,
                "sources": [{"path": "scan.pdf", "pages": [1]}],
            }])

    @unittest.skipUnless(
        all(find_spec(name) for name in ("rapidocr", "onnxruntime")),
        "The optional OCR engine is required for actual recognition",
    )
    def test_actual_project_recognition_offline(self):
        from rapidocr.utils.download_file import DownloadFile

        with TemporaryDirectory() as folder:
            root = Path(folder)
            session = _session(root)
            project = _source_project(root)
            project.source.mkdir()
            project.indexes.mkdir()
            copyfile(FIXTURE, project.source / "paper.pdf")
            models = root / "model"
            models.mkdir()
            (models / "model.safetensors").write_bytes(b"weights")
            embedding = FakeEmbeddings()
            embedding.model_id = str(models)
            embedding.model_source = str(models)
            embedding.count_tokens = lambda text: len(text.split())
            session.project = replace(project, profile=replace(
                project.profile, extensions=(".pdf",),
                max_file_bytes=1000000, ocr_mode="auto",
            ))
            with patch.object(
                rag, "open_project", return_value=session.project,
            ), patch.object(
                DownloadFile, "run",
                side_effect=AssertionError("OCR download"),
            ) as download:
                chunks, _, status, _ = session._prepare_retrieval(embedding)
                self.assertEqual(status, "rebuilt")
                recognized = "\n".join(c.text for c in chunks if (
                    c.pdf_extraction and c.pdf_extraction.method == "ocr"
                )).upper()
                self.assertIn("SCANNED PAGE TEST", recognized)
                self.assertIn("LOCAL OCR RECOGNITION", recognized)
                self.assertEqual(
                    session._pdf_ocr_summary()["recognized_pages"], 2,
                )
                self.assertEqual(session._prepare_retrieval(embedding)[2],
                                 "reused")
                download.assert_not_called()


class TestOcrSummary(unittest.TestCase):

    def test_accepted_generation_only_and_missing_cache_report(self):
        with TemporaryDirectory() as folder:
            session = _session(Path(folder))
            source = _sample_source()
            digest = sha256(b"original PDF").hexdigest()
            session._prepared_index_metadata = {"pdf_ocr_identity": "local"}
            session._current_index_source_state = {
                "selected_files": ["paper.pdf", "native.txt", "missing.pdf"],
                "files": {"paper.pdf": {"sha256": digest},
                          "missing.pdf": {"sha256": digest}},
            }
            rag._write_text_cache(session.project.indexes, {
                "paper.pdf": rag._source_text_cache_entry(
                    source, digest, "local",
                ),
                "old.pdf": rag._source_text_cache_entry(
                    source, digest, "local",
                ),
            })
            summary = session._pdf_ocr_summary()
            self.assertEqual(summary, {
                "selected_pdf_count": 2, "recognized_documents": 1,
                "recognized_pages": 1, "diagnostics": [],
                "page_diagnostics": [], "environment_diagnostics": [],
                "missing_cache_count": 1,
            })
            with patch("kilin.gui.engine._ocr_available", return_value=True):
                self.assertEqual(ChatEngine._pdf_ocr_status(session),
                                 {**summary, "available": True})
            session._prepared_index_metadata = {}
            self.assertEqual(session._pdf_ocr_summary(), {
                "selected_pdf_count": 2, "recognized_documents": 0,
                "recognized_pages": 0, "diagnostics": [],
                "page_diagnostics": [], "environment_diagnostics": [],
                "missing_cache_count": 0,
            })
            with patch("kilin.gui.engine._ocr_available", return_value=False):
                status = ChatEngine._pdf_ocr_status()
                self.assertFalse(status["available"])
                self.assertEqual(status["selected_pdf_count"], 0)


if __name__ == "__main__":
    unittest.main()
