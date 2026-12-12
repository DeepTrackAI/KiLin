"""Check structural provenance across answering, tools and GUI payloads.

Use synthetic sources and model doubles; no model downloads or live
inference are required. Page and cell identifiers remain distinct from
citation numbers, while headings and reading modes survive serialization.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin import rag
from kilin._evidence_provenance import (
    _chunk_evidence, _coordinate_identity, _exact_evidence_identity,
    _html_as_code, _located_text, _source_location,
)
from kilin.chunking import Chunk
from kilin.gui.engine import _turn_payloads
from kilin.gui._reference_preview import (
    _ReferencePreviewCache, _preview_saved_evidence, _reference_context,
)
from kilin.project import initialize_project
from kilin.retrievals.evidence_budget import evidence_block, evidence_tokens
from kilin.tools._shared.document_notes import plan_parts, take_notes
from kilin.tools._shared.mentions import _units, mention_location
from kilin.tools.show_source.tool import _window
from kilin.tools.writing_check._document import Document, Paragraph, Section
from kilin.tools.writing_check.tool import _paragraph_evidence
from tests.kilin._rag_support import _turn


def _chunk(
    path: str = "notes.md", kind: str = "markdown_section",
    section: str | None = "Methods", *, cell: int | None = None,
    symbol: str | None = None,
) -> Chunk:
    """Return a passage with explicit structural coordinates."""

    return Chunk(
        identifier=f"{path}-{kind}-{section}-{cell}", path=Path(path),
        text="The experiment produced a reproducible result.",
        start_line=2, end_line=2, kind=kind, symbol=symbol,
        section=section, cell=cell,
    )


class TestStructuralLocations(unittest.TestCase):

    def test_locations_cover_builtin_coordinate_systems(self):
        examples = (
            (_chunk("article.pdf", "pdf_page", "Page 7"),
             "article.pdf | Page 7 | Lines 2-2"),
            (_chunk("notes.ipynb", "notebook_markdown", "Training", cell=4),
             "notes.ipynb | Cell 4 | Section: Training | Lines 2-2"),
            (_chunk("proposal.docx"),
             "proposal.docx | Section: Methods | Extracted lines 2-2"),
            (_chunk("old.doc", "markdown_preamble", None),
             "old.doc | Extracted lines 2-2"),
            (_chunk(), "notes.md | Section: Methods | Lines 2-2"),
            (_chunk("paper.tex", "latex_section"),
             "paper.tex | Section: Methods | Lines 2-2"),
            (_chunk("site.html"),
             "site.html | Section: Methods | Extracted lines 2-2"),
            (_chunk("site.html", "html_element", "main"),
             "site.html | Element: main | Source lines 2-2"),
            (_chunk("settings.json", "json_key", '"MODELS"'),
             'settings.json | Key: "MODELS" | Lines 2-2'),
            (_chunk("code.py", "python_method", None, symbol="A.run"),
             "code.py:2-2 (A.run)"),
            (_chunk("model.m", "matlab_function", None, symbol="run"),
             "model.m:2-2 (run)"),
            (_chunk("model.r", "r_function", None, symbol="run"),
             "model.r:2-2 (run)"),
            (_chunk("model.js", "js_function", None, symbol="run"),
             "model.js:2-2 (run)"),
            (_chunk("refs.bib", "bib_entry", "article", symbol="key"),
             "refs.bib | Entry type: article | Lines 2-2 (key)"),
            (_chunk("refs.bbl", "bbl_entry", "Bibliography", symbol="key"),
             "refs.bbl | Section: Bibliography | Lines 2-2 (key)"),
            (_chunk("notes.txt", "text_paragraph", None), "notes.txt:2-2"),
        )
        for chunk, expected in examples:
            with self.subTest(path=chunk.path, kind=chunk.kind):
                evidence = rag.Evidence(**_chunk_evidence(chunk, 1))
                self.assertEqual(evidence.kind, chunk.kind)
                self.assertEqual(evidence.section, chunk.section)
                self.assertEqual(evidence.text, chunk.text)
                self.assertEqual(_source_location(chunk), expected)
                self.assertEqual(_source_location(evidence), expected)
                self.assertEqual(evidence_block(evidence, 1),
                                 f"[1] {expected}\n{chunk.text}")

    def test_sections_and_citation_ids_are_not_pdf_pages(self):
        heading = _chunk(section="Page 7")
        item = rag.Evidence(**_chunk_evidence(heading, 9))
        self.assertIsNone(item.page)
        self.assertIn("Section: Page 7", evidence_block(item, 9))
        pdf = rag.Evidence(**_chunk_evidence(
            _chunk("paper.pdf", "pdf_page", "Page 7"), 9,
        ))
        self.assertEqual(_source_location(pdf).count("Page 7"), 1)
        self.assertNotIn("Page 7", _source_location(replace(pdf, page=None)))
        self.assertIn("Page unknown",
                      _source_location(replace(pdf, page=None)))

    def test_document_evidence_prompt_budget_and_gui_agree(self):
        original = _chunk()
        item, = rag._document_evidence(SimpleNamespace(chunks=(original,)))
        turn = _turn(evidence=(item,))
        label = _source_location(item)
        prompt = rag._answer_prompt("Where?", (item,), None)
        self.assertIn(evidence_block(item, 1), prompt)
        payload = _turn_payloads([turn])[0]["evidence"][0]
        self.assertEqual(payload["location"], label)
        self.assertEqual(payload["section"], original.section)
        self.assertEqual(payload["kind"], original.kind)
        self.assertNotIn("location", rag._turn_to_data(turn)["evidence"][0])
        longer = replace(item, section="Many words " * 100)
        self.assertGreater(evidence_tokens((longer,)),
                           evidence_tokens((item,)))

    def test_symbol_alias_is_not_repeated(self):
        item = rag.Evidence(**_chunk_evidence(_chunk(), 1))
        alias = replace(item, symbol=item.section)
        self.assertEqual(_source_location(alias), _source_location(item))


class TestStructuralPersistence(unittest.TestCase):

    def test_legacy_and_new_records_round_trip_without_rewriting(self):
        item = rag.Evidence(**_chunk_evidence(_chunk(), 1))
        old = replace(item, citation=2, kind=None, section=None)
        data = rag._turn_to_data(_turn(evidence=(item, old)))
        self.assertEqual(data["evidence"][0]["kind"], "markdown_section")
        self.assertEqual(data["evidence"][0]["section"], "Methods")
        self.assertNotIn("kind", data["evidence"][1])
        self.assertNotIn("section", data["evidence"][1])
        restored = rag._turn_from_data(data)
        self.assertEqual(restored.evidence, (item, old))
        self.assertEqual(rag._turn_to_data(restored), data)

    def test_invalid_metadata_is_rejected(self):
        item = rag.Evidence(**_chunk_evidence(_chunk(), 1))
        for field in ("kind", "section"):
            for invalid in (False, 1, [], {}):
                with self.subTest(field=field, invalid=invalid):
                    data = rag._turn_to_data(_turn(evidence=(item,)))
                    data["evidence"][0][field] = invalid
                    with self.assertRaises(ValueError):
                        rag._turn_from_data(data)
        pdf = rag.Evidence(**_chunk_evidence(
            _chunk("paper.pdf", "pdf_page", "Page 7"), 1,
        ))
        data = rag._turn_to_data(_turn(evidence=(pdf,)))
        data["evidence"][0]["section"] = "Page 8"
        with self.assertRaises(ValueError):
            rag._turn_from_data(data)

    def test_exact_identity_requires_recorded_metadata(self):
        first = _chunk(section="Methods")
        other = _chunk(section="Results")
        item = rag.Evidence(**_chunk_evidence(first, 1))
        identity = _exact_evidence_identity(item)
        self.assertEqual(identity, _exact_evidence_identity(first))
        self.assertNotEqual(identity, _exact_evidence_identity(other))
        for fields in ({"kind": None}, {"section": None},
                       {"kind": None, "section": None}):
            with self.subTest(fields=fields):
                incomplete = replace(item, **fields)
                self.assertNotEqual(_exact_evidence_identity(incomplete),
                                    identity)
        # Citation renumbering does not change passage identity.
        self.assertEqual(_exact_evidence_identity(replace(item, citation=9)),
                         identity)
        pdf = rag.Evidence(**_chunk_evidence(
            _chunk("paper.pdf", "pdf_page", "Page 7"), 1,
        ))
        self.assertNotEqual(_exact_evidence_identity(replace(pdf, page=None)),
                            _exact_evidence_identity(pdf))

    def test_html_reading_mode_is_not_inferred_from_current_index(self):
        markup = _chunk("site.html", "html_element", "main")
        extracted = _chunk("site.html", "markdown_section", "main")
        raw = rag.Evidence(**_chunk_evidence(markup, 1))
        visible = rag.Evidence(**_chunk_evidence(extracted, 2))
        self.assertIs(_html_as_code(raw.kind), True)
        self.assertIs(_html_as_code(visible.kind), False)
        self.assertIsNone(_html_as_code(None))
        self.assertNotEqual(_coordinate_identity(raw),
                            _coordinate_identity(visible))
        self.assertNotEqual(_exact_evidence_identity(raw),
                            _exact_evidence_identity(extracted))
        old = replace(raw, kind=None, section=None)
        self.assertNotEqual(_exact_evidence_identity(old),
                            _exact_evidence_identity(markup))


class TestStructuralTools(unittest.TestCase):

    def test_mention_evidence_keeps_original_anchor_kind_and_section(self):
        chunk = _chunk("proposal.docx")
        unit, = _units((chunk,))
        match = re.search("experiment", unit.text)
        mention = unit.mention("experiment", match, 0)
        item = mention.evidence(1)
        self.assertEqual(item["kind"], chunk.kind)
        self.assertEqual(item["section"], chunk.section)
        self.assertEqual(item["text"], chunk.text)
        self.assertIn("Extracted lines", mention_location(mention, "doc"))

    def test_notes_preserve_locations_separately_from_source_text(self):
        original = _chunk()
        model = Mock(return_value="- Reproducible result [1]")
        ctx = SimpleNamespace(ask_model=model, progress=Mock(), trace=Mock(),
                              trace_turn_id=None)
        notes = take_notes("What happened?", "notes.md", [original.text],
                           [[0]], ctx, passages=[original])
        self.assertIn(_located_text(original), model.call_args.args[1])
        self.assertIn(_source_location(original), notes[0][1][0])
        self.assertIn("Reproducible result [1]", notes[0][1][0])
        self.assertEqual(original.text, _chunk().text)
        self.assertEqual(plan_parts((original, original), 1), [[0], [1]])

    def test_writing_evidence_does_not_invent_pdf_pagination(self):
        paragraph = Paragraph(None, 1, 25, 26, "Some\ntext", "Some text")
        document = Document(Path("paper.pdf"), (), (paragraph,))
        item = rag.Evidence(**_paragraph_evidence(document, paragraph, 1))
        self.assertIsNone(item.page)
        self.assertEqual(item.kind, "extracted_text")
        self.assertEqual(_source_location(item),
                         "paper.pdf | Extracted lines 25-26")
        paragraph = replace(paragraph, section=0)
        section = Section("Methods", "", 1, 1, 30)
        document = Document(Path("proposal.docx"), (section,), (paragraph,))
        item = rag.Evidence(**_paragraph_evidence(document, paragraph, 1))
        self.assertEqual(item.section, "Methods")
        self.assertIn("Section: Methods | Extracted lines",
                      _source_location(item))

    def test_source_window_does_not_reinterpret_unknown_html(self):
        chunk = _chunk("site.html")
        args = ([chunk], chunk.path, chunk.start_line, chunk.text,
                {"experiment"}, 0)
        self.assertFalse(_window(*args)[2])
        self.assertTrue(_window(*args, kind=chunk.kind,
                                section=chunk.section)[2])
        self.assertFalse(_window(*args, kind="html_element")[2])


class TestStructuralPreviews(unittest.TestCase):

    def test_extracted_file_lines_are_not_relocated(self):
        text = "Repeated\nSecond line\nChanged"
        preview = _reference_context(text, "Repeated", 3, 3, False,
                                     exact_lines=True)
        self.assertEqual(preview["start_line"], 3)
        self.assertEqual(preview["lines"][0]["text"], "Repeated")
        self.assertIn("could not be verified", preview["note"])
        preview = _reference_context(text, "Second line", 2, 2, False,
                                     exact_lines=True)
        self.assertFalse(preview["note"])

    def test_html_preview_uses_saved_mode_not_current_profile(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            (project.source / "site.html").write_text("<main>x</main>")
            chunk = _chunk("site.html")
            item = rag.Evidence(**_chunk_evidence(chunk, 1))
            cache = _ReferencePreviewCache()
            reader = Mock(return_value=[
                SimpleNamespace(text="Before\n" + chunk.text),
            ])
            preview = _preview_saved_evidence(
                cache, project.root, item, reader=reader,
            )
            self.assertIs(reader.call_args.kwargs["as_code"], False)
            self.assertEqual(preview["location"], _source_location(item))
            self.assertFalse(preview["note"])
            reader.reset_mock()
            unknown = replace(item, kind=None, section=None)
            preview = _preview_saved_evidence(
                cache, project.root, unknown, reader=reader,
            )
            reader.assert_not_called()
            self.assertIn("reading mode unknown", preview["note"])
