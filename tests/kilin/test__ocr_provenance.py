"""Verify OCR provenance across extraction, caching and saved evidence.

The tests exercise the opt-in repository reader and source preparation
without changing the normal project indexing policy. PDFium renders the
mixed PDF fixture; the recognizer is mocked for deterministic text.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import asdict, replace
from importlib.util import find_spec
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import kilin
from kilin import rag
from kilin._evidence_provenance import (
    _chunk_evidence, _exact_evidence_identity, _source_location,
)
from kilin.gui._reference_preview import (
    _ReferencePreviewCache, _preview_saved_evidence,
)
from kilin.project import initialize_project
from kilin.retrievals import persistence
from kilin.retrievals.code_graph import CodeGraph
from kilin.retrievals.strategies.retrieval_lexical import build_lexical_index
from kilin.retrievals.strategies.retrieval_semantic import SemanticIndex
from kilin.sources.extensions import _pdf_ocr
from kilin.sources.extensions._pdf_ocr import PdfPageExtraction
from kilin.tools._shared.mentions import _units
from kilin.tools.show_source.tool import _window
from tests.kilin._rag_support import _session, _source_project, _turn

FIXTURE = (Path(__file__).parent / "sources/extensions/fixtures/ocr_mixed.pdf")
_HAS_RENDERER = all(find_spec(name) for name in ("pypdfium2", "PIL"))
OCR = PdfPageExtraction(
    3, "ocr", engine_version="3.10.0", model_id="test-model",
    render_dpi=300.0, confidence=0.91,
)


def _sample_source() -> kilin.SourceFile:
    """Return a mixed extracted representation, including an empty page."""
    return kilin.SourceFile(
        Path("paper.pdf"), "Native passage.\f\fRecognized words.\n",
        (PdfPageExtraction(1, "native"), PdfPageExtraction(2, "empty"), OCR),
    )


def _chunks(source: kilin.SourceFile | None = None) -> list[kilin.Chunk]:
    """Chunk a representative source with the ordinary tokenizer contract."""
    return kilin.chunk_source_units(
        kilin.extract_source_units([source or _sample_source()]),
        count_tokens=len, target_tokens=20, max_tokens=25, overlap_tokens=0,
    )


class TestOcrProvenance(unittest.TestCase):

    def test_page_metadata_is_not_part_of_text(self):
        units = kilin.extract_source_units([_sample_source()])
        self.assertEqual(
            [unit.section for unit in units], ["Page 1", "Page 3"]
        )
        self.assertEqual(units[1].pdf_extraction, OCR)
        self.assertEqual(units[1].text, "Recognized words.\n")
        chunk = _chunks()[1]
        self.assertEqual(chunk.pdf_extraction, OCR)
        self.assertEqual(chunk.text, units[1].text)
        self.assertIn("OCR", _source_location(chunk))
        self.assertNotIn("OCR", chunk.text)

    def test_long_line_splits_keep_original_page(self):
        source = replace(_sample_source(), text="Native\f\f" + "x" * 120)
        chunks = _chunks(source)
        recognized = [chunk for chunk in chunks if chunk.section == "Page 3"]
        self.assertGreater(len(recognized), 1)
        self.assertTrue(all(chunk.pdf_extraction == OCR
                            for chunk in recognized))
        self.assertTrue(all(chunk.start_line == 1 for chunk in recognized))

    def test_extraction_changes_identity_even_for_equal_text(self):
        source = _sample_source()
        original = _chunks(source)[1]
        native = _chunks(replace(source, pdf_pages=()))[1]
        self.assertEqual(original.text, native.text)
        self.assertNotEqual(original.identifier, native.identifier)
        self.assertNotEqual(_exact_evidence_identity(original),
                            _exact_evidence_identity(native))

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
                _pdf_ocr._page_from_data({**asdict(OCR), **change})

    def test_persistent_index_preserves_metadata(self):
        chunks = _chunks()
        semantic = SemanticIndex(tuple(chunks), ((1.0, 0.0),) * len(chunks))
        bundle = persistence.prepare_persistent_indexes(
            semantic, build_lexical_index(chunks), CodeGraph((), ()),
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "retrieval.json"
            persistence.save_indexes(bundle, path)
            restored = persistence.load_indexes(path)
        self.assertEqual(restored, bundle)
        self.assertEqual(restored.semantic.chunks[1].pdf_extraction, OCR)

    def test_old_chunk_serialization_has_no_new_field(self):
        chunk = replace(_chunks()[1], pdf_extraction=None)
        encoded = persistence._chunk_to_data(chunk)
        self.assertNotIn("pdf_extraction", encoded)
        self.assertEqual(persistence._chunk_from_data(encoded), chunk)

    def test_chunk_metadata_must_match_coordinates(self):
        record = persistence._chunk_to_data(_chunks()[1])
        record["section"] = "Page 4"
        with self.assertRaises(ValueError):
            persistence._chunk_from_data(record)

    def test_conversation_round_trip_and_old_record(self):
        item = rag.Evidence(**_chunk_evidence(_chunks()[1], 1))
        old = replace(item, citation=2, pdf_extraction=None)
        data = rag._turn_to_data(_turn(evidence=(item, old)))
        self.assertEqual(data["evidence"][0]["pdf_extraction"], asdict(OCR))
        self.assertNotIn("pdf_extraction", data["evidence"][1])
        restored = rag._turn_from_data(json.loads(json.dumps(data)))
        self.assertEqual(restored.evidence, (item, old))
        data["evidence"][0]["pdf_extraction"]["page"] = 4
        with self.assertRaises(ValueError):
            rag._turn_from_data(data)

    def test_preview_retains_page_and_never_rereads_ocr(self):
        item = rag.Evidence(**_chunk_evidence(_chunks()[1], 1))
        reader = Mock(side_effect=AssertionError("Must not reread PDF"))
        with TemporaryDirectory() as folder:
            project = initialize_project(Path(folder) / "project", "code")
            preview = _preview_saved_evidence(
                _ReferencePreviewCache(), project.root, item, reader=reader,
            )
        reader.assert_not_called()
        self.assertEqual(preview["page"], 3)
        self.assertIn("Page 3", preview["location"])
        self.assertIn("OCR", preview["note"])

    def test_show_source_does_not_match_a_native_representation(self):
        chunk = replace(
            _chunks()[1],
            text="The recognized scientific text contains a full sentence.",
        )
        native = replace(chunk, pdf_extraction=None)
        args = (chunk.path, chunk.start_line, chunk.text, {"recognized"}, 1)
        _, _, matched = _window(
            [native], *args, page=3, kind="pdf_page", section="Page 3",
            pdf_extraction=OCR,
        )
        self.assertFalse(matched)
        _, _, matched = _window(
            [chunk], *args, page=3, kind="pdf_page", section="Page 3",
            pdf_extraction=OCR,
        )
        self.assertTrue(matched)

    def test_mention_reassembly_keeps_page_metadata(self):
        units = _units(_chunks())
        self.assertEqual(units[1].pdf_extraction, OCR)
        import re
        mention = units[1].mention(
            "Recognized", re.search("Recognized", units[1].text), 0,
        )
        self.assertEqual(mention.evidence(1)["pdf_extraction"], OCR)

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


@unittest.skipUnless(_HAS_RENDERER, "Optional PDFium renderer unavailable")
class TestOcrSourceCache(unittest.TestCase):

    def test_explicit_repository_read_preserves_provenance(self):
        report = {"repository": str(FIXTURE.parent),
                  "selected_files": [FIXTURE.name]}
        engine = Mock(return_value=SimpleNamespace(
            txts=("Recognized scan",), scores=(0.91,),
        ))
        with patch.object(_pdf_ocr, "_make_engine", return_value=engine):
            source, = kilin.read_repository_files(report, pdf_ocr_mode="auto")
        self.assertEqual([record.method for record in source.pdf_pages],
                         ["native", "empty", "ocr", "ocr", "native"])
        self.assertEqual(engine.call_count, 2)
        self.assertEqual(kilin.read_repository_files(report)[0].pdf_pages, ())

    def test_cache_mode_and_resources_invalidate_only_pdf(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            session = _session(root)
            session.project = _source_project(root)
            session.project.source.mkdir()
            session.project.indexes.mkdir()
            copyfile(FIXTURE, session.project.source / "paper.pdf")
            (session.project.source / "notes.txt").write_text("Notes.")
            report = {"repository": str(session.project.source),
                      "selected_files": ["paper.pdf", "notes.txt"]}
            embedding = SimpleNamespace(count_tokens=lambda text: len(
                text.split()
            ))
            native, _ = session._prepare_source(embedding, report)
            engine = Mock(return_value=SimpleNamespace(
                txts=("Recognized scan",), scores=(0.91,),
            ))
            with (
                patch.object(_pdf_ocr, "_make_engine", return_value=engine),
                patch.object(rag, "_ocr_environment_identity",
                             return_value={"available": True}) as environment,
                patch.object(rag, "read_repository_files",
                             wraps=rag.read_repository_files) as reader,
            ):
                fresh, _ = session._prepare_source(
                    embedding, report, pdf_ocr_mode="auto",
                )
                self.assertEqual(reader.call_args.args[0]["selected_files"],
                                 ["paper.pdf"])
                self.assertEqual(engine.call_count, 2)
                reader.reset_mock()
                cached, _ = session._prepare_source(
                    embedding, report, pdf_ocr_mode="auto",
                )
                reader.assert_not_called()
                self.assertEqual(cached, fresh)
                self.assertEqual(engine.call_count, 2)
                environment.return_value = {"available": "changed"}
                session._prepare_source(
                    embedding, report, pdf_ocr_mode="auto",
                )
                self.assertEqual(reader.call_args.args[0]["selected_files"],
                                 ["paper.pdf"])
            restored, _ = session._prepare_source(embedding, report)
            self.assertEqual(restored, native)
