"""Exercise automatic project PDF extraction and its downstream consumers.

The fixture combines native, blank, scanned, and short native pages. Real
PDF rendering and deterministic recognition isolate the index lifecycle
from model downloads and optional LLM backends.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from configparser import ConfigParser
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin import rag
from kilin.project import configure_project, initialize_project, open_project
from kilin.retrievals.source_cards import (
    CARD_STATUS_FAILED, CARD_STATUS_NOT_APPLICABLE, SourceCardRegistry,
    SourceCardResult,
)
from kilin.retrievals.source_cards.index import (
    IndexedSourceCard, SourceCardIndex, plan_source_card_updates,
)
from kilin.sources.extensions import _pdf_ocr
from kilin.tools._shared import references
from kilin.tools.writing_check._document import _read_pdf_document
from kilin.tools.writing_check.tool import _paragraph_evidence, _source_text
from tests.kilin._ocr_support import FIXTURE, OCR, _sample_source
from tests.kilin._rag_support import _session, _source_project
from tests.kilin.retrievals._support import FakeEmbeddings
from tests.kilin.retrievals.source_cards._support import (
    HASH, _ExampleCardKind, _fixture,
)


class TestProjectOcrPolicy(unittest.TestCase):

    def test_profiles_without_a_mode_read_scans(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "project"
            project = initialize_project(root, "code")
            self.assertEqual(project.profile.ocr_mode, "auto")
            parser = ConfigParser()
            path = root / "profile.ini"
            parser.read(path, encoding="utf-8")
            self.assertEqual(parser.get("pdf", "ocr_mode"), "auto")
            parser.remove_section("pdf")
            with path.open("w", encoding="utf-8") as handle:
                parser.write(handle)
            before = path.read_bytes()
            self.assertEqual(open_project(root).profile.ocr_mode, "auto")
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(configure_project(root, {
                "ocr_mode": "off",
            }).profile.ocr_mode, "off")
            before = path.read_bytes()
            for mode in ("invalid", False):
                with self.assertRaises(ValueError):
                    configure_project(root, {"ocr_mode": mode})
                self.assertEqual(path.read_bytes(), before)

    def test_force_requires_available_resources_when_pdfs_are_accepted(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "project"
            initialize_project(root, "code")
            configure_project(root, {"extensions": [".txt"]})
            with patch("kilin.project._ocr_available", return_value=False):
                configure_project(root, {"ocr_mode": "force"})
                path = root / "profile.ini"
                before = path.read_bytes()
                with self.assertRaises(ValueError):
                    configure_project(root, {"extensions": [".pdf"]})
                self.assertEqual(path.read_bytes(), before)
            with patch("kilin.project._ocr_available", return_value=True):
                self.assertEqual(configure_project(root, {
                    "extensions": [".pdf"],
                }).profile.ocr_mode, "force")


@unittest.skipUnless(all(find_spec(name) for name in ("pypdfium2", "PIL")),
                     "PDFium and Pillow are required for real rendering")
class TestProjectOcrIndex(unittest.TestCase):

    def test_automatic_reuse_mode_change_and_missing_cache_repair(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            session = _session(root)
            project = _source_project(root)
            project.source.mkdir()
            project.indexes.mkdir()
            copyfile(FIXTURE, project.source / "paper.pdf")
            (project.source / "notes.txt").write_text("Ordinary notes.")
            models = root / "model"
            models.mkdir()
            (models / "model.safetensors").write_bytes(b"weights")
            embedding = FakeEmbeddings()
            embedding.model_id = str(models)
            embedding.model_source = str(models)
            embedding.count_tokens = lambda text: len(text.split())
            profile = replace(project.profile, extensions=(".pdf", ".txt"),
                              ocr_mode="off", max_file_bytes=1000000)
            session.project = replace(project, profile=profile)
            recognized = Mock(return_value=SimpleNamespace(
                txts=("Recognized scan",), scores=(0.91,),
            ))
            with (
                patch.object(
                    _pdf_ocr, "_make_engine", return_value=recognized,
                ),
                patch.object(rag, "_ocr_environment_identity",
                             return_value={"available": True}) as environment,
                patch.object(rag, "open_project",
                             side_effect=lambda root: session.project),
            ):
                native, _, status, _ = session._prepare_retrieval(embedding)
                self.assertEqual(status, "rebuilt")
                recognized.assert_not_called()
                self.assertFalse(any(c.pdf_extraction for c in native))
                embedding.calls.clear()
                session.project = replace(project, profile=replace(
                    profile, ocr_mode="auto",
                ))
                fresh, _, status, _ = session._prepare_retrieval(embedding)
                self.assertEqual(status, "rebuilt")
                self.assertEqual(recognized.call_count, 2)
                self.assertTrue(any(c.pdf_extraction and
                                    c.pdf_extraction.method == "ocr"
                                    for c in fresh))
                self.assertFalse(any("Ordinary notes." in text
                                     for batch in embedding.calls
                                     for text in batch))
                digest = sha256(FIXTURE.read_bytes()).hexdigest()
                cached = session._cached_pdf_source(Path("paper.pdf"), digest)
                self.assertEqual(len(cached.pdf_pages), 5)
                embedding.calls.clear()
                self.assertEqual(session._prepare_retrieval(embedding)[2],
                                 "reused")
                self.assertEqual(embedding.calls, [])
                self.assertEqual(recognized.call_count, 2)
                (project.indexes / "source_text.json").unlink()
                self.assertEqual(session._prepare_retrieval(embedding)[2],
                                 "rebuilt")
                self.assertEqual(recognized.call_count, 4)
                environment.return_value = {"available": "changed"}
                self.assertEqual(session._prepare_retrieval(embedding)[2],
                                 "rebuilt")
                self.assertEqual(recognized.call_count, 6)
                session.project = replace(project, profile=profile)
                restored, _, _, _ = session._prepare_retrieval(embedding)
                self.assertEqual(restored, native)
                self.assertIsNone(session._cached_pdf_source(
                    Path("paper.pdf"), digest,
                ))


    def test_pages_are_read_again_as_soon_as_the_recognition_starts(self):
        """With the same versions and models, as after the repair of a system
        library, which their identity does not show."""

        with TemporaryDirectory() as folder:
            root = Path(folder)
            session = _session(root)
            project = _source_project(root)
            project.source.mkdir()
            project.indexes.mkdir()
            copyfile(FIXTURE, project.source / "paper.pdf")
            (project.source / "notes.txt").write_text("Ordinary notes.")
            (root / "model.safetensors").write_bytes(b"weights")
            embedding = FakeEmbeddings()
            embedding.model_id = embedding.model_source = str(root)
            embedding.count_tokens = lambda text: len(text.split())
            session.project = replace(project, profile=replace(
                project.profile, extensions=(".pdf", ".txt"),
                ocr_mode="auto", max_file_bytes=1000000,
            ))

            def prepare() -> tuple[str, int, int, int]:
                """Return the status, how many pages were recognized and not,
                and how many passages were embedded."""

                embedding.calls.clear()
                status = session._prepare_retrieval(embedding)[2]
                summary = session._pdf_ocr_summary()
                return (status, summary["recognized_pages"], sum(
                    failure["page_count"]
                    for failure in summary["environment_diagnostics"]
                ), sum(map(len, embedding.calls)))

            with (
                patch.object(_pdf_ocr, "_make_engine",
                             side_effect=ImportError("No system library")
                             ) as start,
                patch.object(rag, "_ocr_environment_identity",
                             return_value={"available": True}),
                patch.object(rag, "open_project",
                             side_effect=lambda root: session.project),
            ):
                status, recognized, failed, _ = prepare()
                self.assertEqual((status, recognized), ("rebuilt", 0))
                self.assertGreater(failed, 0)
                # It is tried again, but nothing is read as long as it fails.
                start.reset_mock()
                with patch.object(rag, "read_repository_files",
                                  side_effect=AssertionError("read again")):
                    self.assertEqual(prepare(), ("reused", 0, failed, 0))
                start.assert_called_once_with()
                start.side_effect = None
                start.return_value = Mock(return_value=SimpleNamespace(
                    txts=("Recognized scan",), scores=(0.91,),
                ))
                status, recognized, _, embedded = prepare()
                self.assertEqual((status, recognized), ("rebuilt", failed))
                self.assertEqual(session._pdf_ocr_summary()[
                    "environment_diagnostics"], [])
                # Only the passages of the recognized pages are new.
                self.assertEqual(embedded, failed)
                start.reset_mock()
                self.assertEqual(prepare(), ("reused", failed, 0, 0))
                start.assert_not_called()

    def test_missing_ocr_does_not_discard_native_or_other_sources(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            session = _session(root)
            project = _source_project(root)
            project.source.mkdir()
            project.indexes.mkdir()
            copyfile(FIXTURE, project.source / "paper.pdf")
            (project.source / "notes.txt").write_text("Ordinary notes.")
            session.project = project
            report = {"repository": str(project.source),
                      "selected_files": ["paper.pdf", "notes.txt"]}
            embedding = SimpleNamespace(count_tokens=lambda text: len(
                text.split()
            ))
            with patch.object(_pdf_ocr, "_make_engine", side_effect=ValueError(
                "local OCR dependencies unavailable"
            )):
                chunks, _ = session._prepare_source(
                    embedding, report, pdf_ocr_mode="auto",
                )
            self.assertTrue(any(c.path == Path("notes.txt") for c in chunks))
            self.assertTrue(any(c.pdf_extraction is not None
                                and c.pdf_extraction.method == "native"
                                for c in chunks))
            entry = rag._read_text_cache(project.indexes)["paper.pdf"]
            source = rag._source_from_text_cache(Path("paper.pdf"), entry)
            self.assertEqual(len(source.pdf_pages), 5)
            self.assertTrue(any(p.diagnostic for p in source.pdf_pages))
            self.assertFalse(any(p.method == "ocr" for p in source.pdf_pages))


class TestOcrConsumers(unittest.TestCase):

    def test_writing_evidence_uses_physical_page_coordinates(self):
        source = _sample_source()
        document = _read_pdf_document(source)
        self.assertEqual(len(document.paragraphs), 2)
        native, recognized = document.paragraphs
        self.assertLess(native.end_line, recognized.start_line)
        evidence = _paragraph_evidence(document, recognized, 1)
        self.assertEqual(evidence["page"], 3)
        self.assertEqual(evidence["start_line"], 1)
        self.assertEqual(evidence["end_line"], 1)
        self.assertEqual(evidence["pdf_extraction"], OCR)
        self.assertEqual(evidence["text"].strip(), "Recognized words.")
        services = SimpleNamespace(
            read_pdf_text=Mock(return_value=source),
            view=SimpleNamespace(unavailable=()),
        )
        with patch(
            "kilin.tools.writing_check.tool.optional_source_bytes",
        ) as raw:
            self.assertEqual(_source_text(source.path, services),
                             (source.text, Path("paper.txt"), source))
            raw.assert_not_called()

    def test_reference_layout_never_recovers_unrecognized_page_text(self):
        source = replace(_sample_source(), text=(
            "Introduction.\f\fReferences\n1. A recognized reference."
        ))
        with patch.object(references, "pdf_text", return_value=(
            "Native column order.\fDo not recover this.\fOther text."
        )):
            text = references._source_text((), b"pdf", cached_pdf=source)
        self.assertIn("Native column order.", text)
        self.assertIn("References\n1. A recognized reference.", text)
        self.assertNotIn("Do not recover this.", text)
        self.assertNotIn("Other text.", text)
        self.assertIsNotNone(
            references._PAPERS.REFERENCES_HEADING.search(text))

    def test_card_failures_and_exclusions_depend_on_extracted_text(self):
        _, source, chunk = _fixture()
        registry = SourceCardRegistry((_ExampleCardKind(),))
        path = source.path
        old = sha256(b"native").hexdigest()
        new = sha256(b"recognized").hexdigest()
        for status in (CARD_STATUS_FAILED, CARD_STATUS_NOT_APPLICABLE):
            record = IndexedSourceCard(
                SourceCardResult(path, "example", status, reason="test"),
                HASH, 1, 1, extraction_sha256=old,
            )
            args = (SourceCardIndex((record,)), {path: source},
                    {path: HASH}, {path: "example"}, (chunk,), registry)
            self.assertEqual(plan_source_card_updates(
                *args, extraction_hashes={path: old},
            ).reused, (record,))
            self.assertEqual(plan_source_card_updates(
                *args, extraction_hashes={path: new},
            ).pending, (record.key,))


if __name__ == "__main__":
    unittest.main()
