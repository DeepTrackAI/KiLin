"""Exercise bounded GUI preview reuse and original source coordinates.

No model, Qt application, or external source is required. Mock readers count
expensive extractions; notebook readers exercise physical cell positions.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from kilin.gui._reference_preview import _ReferencePreviewCache
from kilin.gui.engine import ChatEngine, _reference_context
from kilin.project import initialize_project
from kilin.rag import Evidence
from kilin.sources import SourceFile, read_repository_files


def _notebook_text() -> str:
    """Make cells with repeated text, empty positions and stored output."""

    return json.dumps({"cells": [
        {"cell_type": "code", "source": ["first\n", "target\n", "after"],
         "outputs": [{"text": "not cell source"}]},
        {"cell_type": "raw", "source": "ignored"},
        {"cell_type": "markdown", "source": "  "},
        {"cell_type": "markdown", "source": "# Heading\ntarget\nlast"},
    ]})


class TestReferencePreviewCache(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "project"
        self.source = self.root / "sources"
        self.source.mkdir(parents=True)
        self.cache = _ReferencePreviewCache()
        self.reader = Mock(side_effect=self._read_source)

    @staticmethod
    def _read_source(report: dict, *, as_code: bool) -> list[SourceFile]:
        """Represent an expensive deterministic source extraction."""

        path = Path(report["selected_files"][0])
        text = (Path(report["repository"]) / path).read_text()
        return [SourceFile(path, text if as_code else text.upper())]

    def _write(self, name: str, text: str) -> Path:
        """Write a source and return its relative path."""

        path = Path(name)
        (self.source / path).write_text(text, encoding="utf-8")
        return path

    def _read(self, path: Path, *, as_code: bool = False):
        """Read with the counting reader through the real cache."""

        return self.cache.read(self.root, self.source, path,
                               as_code=as_code, reader=self.reader)

    def test_pdf_reuse_retains_empty_pages(self):
        path = self._write("a.pdf", "first\f\flast")
        first = self._read(path)
        second = self._read(path)
        self.assertIs(first, second)
        self.assertEqual(second.pages, ("FIRST", "", "LAST"))
        self.assertEqual(second.text, "FIRST\f\fLAST")
        self.reader.assert_called_once()

    def test_same_size_and_mtime_edit_invalidates_cache(self):
        path = self._write("a.pdf", "old")
        target = self.source / path
        self.assertEqual(self._read(path).text, "OLD")
        stamp = target.stat()
        target.write_text("new", encoding="utf-8")
        os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(target.stat().st_size, stamp.st_size)
        self.assertEqual(target.stat().st_mtime_ns, stamp.st_mtime_ns)
        self.assertEqual(self._read(path).text, "NEW")
        self.assertEqual(self.reader.call_count, 2)

    def test_delete_or_link_replacement_cannot_hit_old_cache(self):
        path = self._write("a.pdf", "old")
        target = self.source / path
        self._read(path)
        target.unlink()
        with self.assertRaises(ValueError):
            self._read(path)
        outside = self.root / "outside.pdf"
        outside.write_text("old", encoding="utf-8")
        try:
            target.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links unavailable")
        with self.assertRaises(ValueError):
            self._read(path)
        self.reader.assert_called_once()

    def test_invalid_relative_path_never_reaches_reader(self):
        for path in (Path("../outside.pdf"), self.root / "outside.pdf"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self._read(path)
        self.reader.assert_not_called()

    def test_change_during_extraction_is_rejected(self):
        path = self._write("a.pdf", "old")

        def changed(report, *, as_code):
            result = self._read_source(report, as_code=as_code)
            (self.source / path).write_text("new", encoding="utf-8")
            return result

        self.reader.side_effect = changed
        with self.assertRaisesRegex(ValueError, "changed during extraction"):
            self._read(path)
        self.reader.side_effect = self._read_source
        self.assertEqual(self._read(path).text, "NEW")
        self.assertEqual(self.reader.call_count, 2)

    def test_failed_new_extraction_does_not_restore_stale_entry(self):
        path = self._write("a.pdf", "old")
        first = self._read(path)
        self._write("a.pdf", "new")
        self.reader.side_effect = ValueError("Bad source")
        with self.assertRaises(ValueError):
            self._read(path)
        self._write("a.pdf", "old")
        self.reader.side_effect = self._read_source
        self.assertIsNot(self._read(path), first)
        self.assertEqual(self.reader.call_count, 3)

    def test_lru_retains_most_recently_used_sources(self):
        self.cache = _ReferencePreviewCache(max_entries=2)
        a, b, c = [self._write(f"{name}.pdf", name) for name in "abc"]
        first = self._read(a)
        self._read(b)
        self.assertIs(self._read(a), first)
        self._read(c)
        self.assertIs(self._read(a), first)
        self._read(b)
        self.assertEqual(self.reader.call_count, 4)

    def test_oversized_source_is_not_retained(self):
        self.cache = _ReferencePreviewCache(max_bytes=1)
        path = self._write("a.pdf", "large enough")
        self.assertEqual(self._read(path).text, "LARGE ENOUGH")
        self._read(path)
        self.assertEqual(self.reader.call_count, 2)
        self.assertEqual(self.cache._bytes, 0)

    def test_byte_budget_evicts_even_before_entry_limit(self):
        a = self._write("a.pdf", "one")
        b = self._write("b.pdf", "two")
        self._read(a)
        limit = self.cache._bytes
        self.cache = _ReferencePreviewCache(max_bytes=limit)
        self.reader.reset_mock()
        self._read(a)
        self._read(b)
        self.assertLessEqual(self.cache._bytes, limit)
        self._read(a)
        self.assertEqual(self.reader.call_count, 3)

    def test_project_identity_is_part_of_cache_key(self):
        path = self._write("a.pdf", "same")
        first = self._read(path)
        other = self.root.parent / "other"
        (other / "sources").mkdir(parents=True)
        (other / "sources" / path).write_text("same", encoding="utf-8")
        second = self.cache.read(other, other / "sources", path,
                                 as_code=False, reader=self.reader)
        self.assertIsNot(first, second)
        self.reader.assert_has_calls([
            call({"repository": str(self.source),
                                "selected_files": ["a.pdf"]}, as_code=False),
            call({"repository": str(other / "sources"),
                                "selected_files": ["a.pdf"]}, as_code=False),
        ])
        self.assertEqual(self.reader.call_count, 2)

    def test_clear_releases_extraction(self):
        path = self._write("a.docx", "one")
        first = self._read(path)
        self.cache.clear()
        self.assertEqual(self.cache._bytes, 0)
        self.assertIsNot(self._read(path), first)
        self.assertEqual(self.reader.call_count, 2)

    def test_converted_html_and_raw_markup_never_share_text(self):
        path = self._write("a.html", "<main>hello</main>")
        visible = self._read(path)
        raw = self._read(path, as_code=True)
        self.assertEqual(visible.text, "<MAIN>HELLO</MAIN>")
        self.assertEqual(raw.text, "<main>hello</main>")
        self.assertIs(self._read(path), visible)
        self._read(path, as_code=True)
        self.assertEqual(self.reader.call_count, 3)

    def test_plain_text_is_read_without_cache(self):
        path = self._write("a.txt", "one")
        self._read(path)
        self._read(path)
        self.assertEqual(self.reader.call_count, 2)
        self.assertEqual(self.cache._bytes, 0)

    def test_notebook_lookup_uses_original_physical_cells(self):
        path = self._write("a.ipynb", _notebook_text())
        reader = Mock(wraps=read_repository_files)
        first = self.cache.read(self.root, self.source, path, as_code=False,
                                notebook_cells=True, reader=reader)
        second = self.cache.read(self.root, self.source, path, as_code=False,
                                 notebook_cells=True, reader=reader)
        self.assertIs(first, second)
        self.assertEqual(first.text, "")
        self.assertEqual(set(first.cells), {1, 4})
        self.assertEqual(first.cells[1].text, "first\ntarget\nafter")
        self.assertEqual(first.cells[4].section, "Heading")
        self.assertNotIn("not cell source", repr(first))
        reader.assert_called_once()


class TestReferencePreviewCoordinates(unittest.TestCase):

    def test_cached_pdf_pages_are_equivalent_to_uncached_extraction(self):
        text = "Before\nrepeat\f\fSecond\nrepeat\nLast"
        pages = tuple(text.split("\f"))
        for page in (None, 1, 2, 3, 4):
            with self.subTest(page=page):
                expected = _reference_context(text, "repeat", 2, 2, True,
                                              page=page)
                actual = _reference_context(text, "repeat", 2, 2, True,
                                            page=page, pages=pages)
                self.assertEqual(actual, expected)
        preview = _reference_context(text, "repeat", 2, 2, True,
                                     page=3, pages=pages)
        self.assertEqual(preview["page"], 3)
        self.assertEqual(preview["lines"][0]["text"], "Second")

    def test_continuous_extracted_pdf_lines_ignore_page_lookup(self):
        text = "Before\nA\fSecond\nB"
        expected = _reference_context(text, "Second", 3, 3, False,
                                      exact_lines=True)
        actual = _reference_context(text, "Second", 3, 3, False,
                                    exact_lines=True,
                                    pages=tuple(text.split("\f")))
        self.assertEqual(actual, expected)
        self.assertIsNone(actual["page"])

    def test_notebook_preview_never_relocates_to_another_line(self):
        preview = _reference_context("raw JSON", "target", 2, 2, False,
                                     cell=4, cell_text="target\nchanged")
        self.assertEqual(preview["start_line"], 2)
        self.assertEqual(preview["lines"][0]["text"], "target")
        self.assertIn("could not be verified", preview["note"])

    def test_known_notebook_cell_gets_neighboring_lines(self):
        preview = _reference_context("raw JSON", "target", 2, 2, False,
                                     cell=4, cell_text="first\ntarget\nlast")
        self.assertEqual([line["text"] for line in preview["lines"]],
                         ["first", "target", "last"])
        self.assertEqual([line["number"] for line in preview["lines"]
                          if line["highlighted"]], [2])
        self.assertIsNone(preview["page"])


class TestEngineReferencePreviewCache(unittest.TestCase):

    def test_two_pdf_references_share_reader_but_verify_each_page(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            path = project.source / "a.pdf"
            path.write_bytes(b"first PDF bytes")
            first = Evidence(1, Path("a.pdf"), 2, 2, None, "repeat",
                             page=1, kind="pdf_page", section="Page 1")
            second = replace(first, citation=2, page=3, section="Page 3")
            events = []
            engine = ChatEngine(project.source, events.append)
            engine.session = SimpleNamespace(
                project=project,
                turns=[SimpleNamespace(evidence=(first, second))],
                _reads_as_code=lambda: False,
            )
            reader = Mock(return_value=[SourceFile(
                Path("a.pdf"), "first\nrepeat\f\fthird\nrepeat",
            )])
            with patch("kilin.gui.engine.read_repository_files", reader):
                engine.preview_reference(0, 1)
                self.assertEqual(events[-1]["page"], 1)
                engine.preview_reference(0, 2)
                self.assertEqual(events[-1]["page"], 3)
                self.assertEqual(events[-1]["lines"][0]["text"], "third")
                reader.assert_called_once()
                path.write_bytes(b"changed PDF bytes")
                reader.return_value = [SourceFile(Path("a.pdf"), "new")]
                engine.preview_reference(0, 2)
                self.assertEqual(events[-1]["page"], 3)
                self.assertIn("could not be verified", events[-1]["note"])
                self.assertEqual(reader.call_count, 2)
                path.unlink()
                engine.preview_reference(0, 2)
                self.assertIn("saved passage", events[-1]["note"])
                self.assertEqual(reader.call_count, 2)
                engine.preview_reference(0, 99)
                self.assertEqual(events[-1]["event"], "reference_error")
                self.assertEqual(reader.call_count, 2)

    def test_notebook_engine_checks_cell_kind_heading_and_saved_range(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            path = project.source / "a.ipynb"
            path.write_text(_notebook_text(), encoding="utf-8")
            item = Evidence(1, Path("a.ipynb"), 2, 2, None, "target",
                            cell=4, kind="notebook_markdown",
                            section="Heading")
            events = []
            engine = ChatEngine(project.source, events.append)
            engine.session = SimpleNamespace(
                project=project,
                turns=[SimpleNamespace(evidence=(item,))],
                _reads_as_code=lambda: False,
            )
            engine.preview_reference(0, 1)
            self.assertIn("Cell 4", events[-1]["location"])
            self.assertEqual(events[-1]["lines"][0]["text"], "# Heading")
            self.assertEqual(events[-1]["lines"][-1]["text"], "last")
            engine.session.turns[0].evidence = (
                replace(item, section="Different heading"),
            )
            engine.preview_reference(0, 1)
            self.assertIn("could not be verified", events[-1]["note"])
            data = json.loads(_notebook_text())
            data["cells"][3]["source"] = "# Heading\nchanged\nlast"
            path.write_text(json.dumps(data), encoding="utf-8")
            engine.session.turns[0].evidence = (item,)
            engine.preview_reference(0, 1)
            self.assertIn("could not be verified", events[-1]["note"])
            self.assertEqual(events[-1]["lines"][0]["text"], "target")

    def test_unknown_notebook_cell_does_not_read_raw_json(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            (project.source / "a.ipynb").write_text(_notebook_text())
            item = Evidence(1, Path("a.ipynb"), 2, 2, None, "target")
            events = []
            engine = ChatEngine(project.source, events.append)
            engine.session = SimpleNamespace(
                project=project,
                turns=[SimpleNamespace(evidence=(item,))],
                _reads_as_code=lambda: True,
            )
            with patch("kilin.gui.engine.read_repository_files") as reader:
                engine.preview_reference(0, 1)
                self.assertIn("cell unknown", events[-1]["note"])
                self.assertEqual(events[-1]["lines"][0]["text"], "target")
                reader.assert_not_called()
