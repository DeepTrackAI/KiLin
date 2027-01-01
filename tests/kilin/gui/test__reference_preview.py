"""Exercise GUI preview authorization, reuse and source coordinates.

No model, Qt application, or external source is required. Mock readers count
expensive extractions; notebook readers exercise physical cell positions.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from configparser import ConfigParser
from dataclasses import asdict, replace
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from kilin.gui._reference_preview import (
    _PreviewTurns, _ReferencePreviewCache, _preview_saved_evidence,
    _reference_context, _source_digest,
)
from kilin.project import initialize_project
from kilin.rag import Evidence
from kilin.sources import SourceFile, read_repository_files


def _turn(identifier: str, *items: Evidence) -> dict:
    """Return the serialized identity and evidence of one committed turn."""

    return {
        "conversation_turn_uuid": identifier * 32,
        "evidence": [dict(asdict(item), path=item.path.as_posix())
                     for item in items],
    }


def _notebook_text() -> str:
    """Make cells with repeated text, empty positions and stored output."""

    return json.dumps({"cells": [
        {"cell_type": "code", "source": ["first\n", "target\n", "after"],
         "outputs": [{"output_type": "stream", "name": "stdout",
                      "text": "printed\n"}]},
        {"cell_type": "raw", "source": "ignored"},
        {"cell_type": "markdown", "source": "  "},
        {"cell_type": "markdown", "source": "# Heading\ntarget\nlast"},
    ]})


class TestSourceDigest(unittest.TestCase):
    """Verify consistent file-descriptor metadata during hashing."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "source.pdf"
        self.path.write_bytes(b"unchanged")
        self.state = SimpleNamespace(
            st_dev=1, st_ino=2, st_size=9,
            st_mtime_ns=100, st_ctime_ns=200,
        )

    def test_path_and_descriptor_ctime_can_differ(self):
        target = Mock(wraps=self.path)
        target.stat.return_value = SimpleNamespace(
            **dict(vars(self.state), st_ctime_ns=50),
        )
        with (
            patch("kilin.gui._reference_preview.os.fstat",
                  return_value=self.state) as fstat,
            patch("kilin.gui._reference_preview.file_digest",
                  wraps=file_digest) as digest,
        ):
            self.assertEqual(_source_digest(target),
                             sha256(b"unchanged").hexdigest())

        target.stat.assert_not_called()
        target.open.assert_has_calls([call("rb"), call("rb")])
        self.assertEqual(target.open.call_count, 2)
        self.assertEqual(fstat.call_count, 3)
        digest.assert_called_once()

    def test_all_detectable_state_changes_are_rejected(self):
        for field, value in vars(self.state).items():
            changed = SimpleNamespace(
                **dict(vars(self.state), **{field: value + 1}),
            )
            for states in (
                (self.state, changed, changed),
                (self.state, self.state, changed),
            ):
                with (
                    self.subTest(field=field, states=states),
                    patch("kilin.gui._reference_preview.os.fstat",
                          side_effect=states),
                    self.assertRaisesRegex(ValueError,
                                           "changed during preview"),
                ):
                    _source_digest(self.path)

    def test_current_path_must_still_be_available(self):
        target = Mock(wraps=self.path)
        with self.path.open("rb") as stream:
            target.open.side_effect = [
                stream, FileNotFoundError("Source removed"),
            ]
            with self.assertRaisesRegex(FileNotFoundError, "Source removed"):
                _source_digest(target)
            self.assertTrue(stream.closed)

    def test_reopened_path_must_identify_the_hashed_file(self):
        replacement = self.path.with_name("replacement.pdf")
        replacement.write_bytes(b"different length")
        target = Mock(wraps=self.path)
        with self.path.open("rb") as original:
            def open_current(mode):
                """Model replacement while the original handle is open."""

                if target.open.call_count == 1:
                    return original
                self.assertFalse(original.closed)
                return replacement.open(mode)

            # Avoid relying on platform-specific sharing or rename behavior.
            target.open.side_effect = open_current
            with self.assertRaisesRegex(ValueError, "changed during preview"):
                _source_digest(target)
            self.assertTrue(original.closed)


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

    def test_cache_replacement_releases_extraction(self):
        path = self._write("a.docx", "one")
        first = self._read(path)
        self.cache = _ReferencePreviewCache()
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
        self.assertEqual(first.cells[1].text,
                         "first\ntarget\nafter\nOutput:\nprinted")
        self.assertEqual(first.cells[4].section, "Heading")
        reader.assert_called_once()


class TestReferencePreview(unittest.TestCase):
    """Source previews use saved evidence and show nearby lines."""

    def test_text_preview_highlights_only_the_cited_lines(self) -> None:
        """Highlight exactly the cited lines in a text preview."""
        preview = _reference_context(
            "first\nbefore\nmemory\ncapacity\nafter\n",
            "memory\ncapacity",
            3,
            4,
            False,
        )

        self.assertEqual(preview["start_line"], 3)
        self.assertEqual(preview["end_line"], 4)
        self.assertEqual(
            [
                line["number"]
                for line in preview["lines"]
                if line["highlighted"]
            ],
            [3, 4],
        )
        self.assertEqual(preview["lines"][1]["text"], "before")

    def test_pdf_preview_uses_the_recorded_page(self) -> None:
        """Keep saved PDF page and line highlighting together."""
        preview = _reference_context(
            "First page\n\fSecond page\nmemory\ncapacity\nlast\n",
            "memory\ncapacity",
            2,
            3,
            True,
            page=2,
        )

        self.assertEqual(preview["page"], 2)
        self.assertEqual(
            [
                line["number"]
                for line in preview["lines"]
                if line["highlighted"]
            ],
            [2, 3],
        )

    def test_preview_opens_only_saved_evidence(self) -> None:
        """Reject unknown citations and fall back to saved evidence."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            project = initialize_project(root / "project", "code")
            source = project.source
            file = source / "notes.md"
            file.write_text(
                "before\nmemory\ncapacity\nafter\n", encoding="utf-8"
            )
            evidence = Evidence(
                1,
                Path("notes.md"),
                2,
                3,
                None,
                "memory\ncapacity",
            )
            turns = _PreviewTurns()
            turns.set_active("chat", [{
                "conversation_turn_uuid": "a" * 32,
                "evidence": [dict(asdict(evidence), path="notes.md")],
            }])
            cache = _ReferencePreviewCache()
            item = turns.evidence("chat", "a" * 32, 0, 1)
            preview = _preview_saved_evidence(cache, project.root, item)
            self.assertEqual(preview["path"], "notes.md")
            self.assertEqual(preview["lines"][0]["text"], "before")
            with self.assertRaises(ValueError):
                turns.evidence("chat", "a" * 32, 0, 2)

            file.unlink()
            preview = _preview_saved_evidence(cache, project.root, item)
            self.assertIn("saved passage", preview["note"])
            self.assertTrue(
                all(line["highlighted"] for line in preview["lines"])
            )

    def test_invalid_source_root_uses_saved_passage_without_reading(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            project = initialize_project(root / "project", "code")
            outside = root / "outside"
            outside.mkdir()
            (outside / "notes.md").write_text("unrelated", encoding="utf-8")
            evidence = Evidence(1, Path("notes.md"), 1, 1, None, "saved")
            cache = _ReferencePreviewCache()
            original = project.source.with_name("original_sources")
            project.source.rename(original)
            project.source.symlink_to(outside, target_is_directory=True)
            for changed_profile in (False, True):
                with self.subTest(changed_profile=changed_profile):
                    if changed_profile:
                        project.source.unlink()
                        original.rename(project.source)
                        profile = project.root / "profile.ini"
                        config = ConfigParser()
                        config.read(profile, encoding="utf-8")
                        config.set("project", "source", str(outside))
                        with profile.open("w", encoding="utf-8") as stream:
                            config.write(stream)
                    with patch.object(cache, "read",
                                      side_effect=AssertionError(
                                          "Unexpected read")) as reader:
                        preview = _preview_saved_evidence(
                            cache, project.root, evidence,
                        )
                    reader.assert_not_called()
                    self.assertIn("saved passage", preview["note"])
                    self.assertEqual(preview["lines"][0]["text"], "saved")


class TestReferencePreviewCoordinates(unittest.TestCase):

    def test_repeated_text_uses_recorded_lines(self):
        text = "repeat\nbetween\nrepeat\nafter"
        preview = _reference_context(text, "repeat", 3, 3, False)
        self.assertEqual(preview["start_line"], 3)
        self.assertEqual(preview["end_line"], 3)
        self.assertFalse(preview["note"])
        self.assertEqual([line["text"] for line in preview["lines"]],
                         text.splitlines())
        self.assertEqual([line["number"] for line in preview["lines"]
                          if line["highlighted"]], [3])

    def test_other_text_at_the_lines_gives_the_saved_passage(self):
        """Also when the text stands somewhere else now."""

        for text in ("before\nchanged\nafter", "before\nchanged\noriginal"):
            with self.subTest(text=text):
                preview = _reference_context(text, "original", 2, 2, False)
                self.assertEqual(preview["start_line"], 2)
                self.assertEqual(preview["end_line"], 2)
                self.assertIn("could not be verified", preview["note"])
                self.assertEqual(preview["lines"], [
                    {"number": 2, "text": "original", "highlighted": True},
                ])

    def test_partial_line_excerpt_keeps_its_recorded_coordinates(self):
        text = "value = 100 + 200\nvalue = 300 + 200"
        preview = _reference_context(text, "+ 200", 2, 2, False)
        self.assertFalse(preview["note"])
        self.assertEqual(preview["start_line"], 2)
        self.assertEqual(preview["end_line"], 2)
        self.assertEqual(preview["lines"], [
            {"number": 1, "text": "value = 100 + 200", "highlighted": False},
            {"number": 2, "text": "value = 300 + 200", "highlighted": True},
        ])

    def test_equivalent_line_endings_verify_in_all_coordinate_systems(self):
        for source_ending in ("\n", "\r\n", "\r"):
            text = source_ending.join(("before", "first", "second", "after"))
            for excerpt_ending in ("\n", "\r\n", "\r"):
                excerpt = excerpt_ending.join(("first", "second"))
                for pdf, kwargs in (
                    (False, {}),
                    (True, {"page": 2, "pages": ("page one", text)}),
                    (False, {"cell": 3, "cell_text": text}),
                ):
                    with self.subTest(source_ending=source_ending,
                                      excerpt_ending=excerpt_ending,
                                      pdf=pdf, kwargs=kwargs):
                        preview = _reference_context(
                            text, excerpt, 2, 3, pdf, **kwargs,
                        )
                        self.assertNotIn("saved passage", preview["note"])
                        self.assertEqual(preview["start_line"], 2)
                        self.assertEqual(preview["end_line"], 3)
                        self.assertEqual(
                            [line["text"] for line in preview["lines"]],
                            ["before", "first", "second", "after"],
                        )
                        self.assertEqual(
                            [line["number"] for line in preview["lines"]
                             if line["highlighted"]], [2, 3],
                        )

    def test_empty_excerpt_or_invalid_range_uses_saved_passage(self):
        for excerpt, start, end in (("", 2, 2), ("target", 3, 3),
                                    ("target", 2, 1)):
            with self.subTest(excerpt=excerpt, start=start, end=end):
                preview = _reference_context("before\ntarget", excerpt,
                                             start, end, False)
                self.assertIn("could not be verified", preview["note"])
                self.assertEqual(preview["lines"], [
                    {"number": start, "text": excerpt, "highlighted": True},
                ])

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
        expected = _reference_context(text, "Second", 3, 3, False)
        actual = _reference_context(text, "Second", 3, 3, False,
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


class TestSavedReferencePreviewCache(unittest.TestCase):

    def test_plain_text_and_code_verify_saved_coordinates_after_edits(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            cache = _ReferencePreviewCache()
            for name in ("notes.md", "module.py"):
                with self.subTest(name=name):
                    path = project.source / name
                    path.write_text("x = 1\n# before\nx = 1\n# after\n",
                                    encoding="utf-8")
                    evidence = Evidence(1, Path(name), 3, 3, None, "x = 1")
                    preview = _preview_saved_evidence(
                        cache, project.root, evidence,
                    )
                    self.assertFalse(preview["note"])
                    self.assertEqual(preview["start_line"], 3)
                    self.assertEqual(preview["end_line"], 3)
                    self.assertEqual(
                        [line["text"] for line in preview["lines"]],
                        ["x = 1", "# before", "x = 1", "# after"],
                    )
                    self.assertEqual(
                        [line["number"] for line in preview["lines"]
                         if line["highlighted"]], [3],
                    )
                    location = preview["location"]

                    # The other occurrence remains, but cannot authorize
                    # current context for the original cited line.
                    path.write_text("x = 1\n# before\nx = 2\n# after\n",
                                    encoding="utf-8")
                    preview = _preview_saved_evidence(
                        cache, project.root, evidence,
                    )
                    self.assertIn("could not be verified", preview["note"])
                    self.assertEqual(preview["location"], location)
                    self.assertEqual(preview["lines"], [
                        {"number": 3, "text": "x = 1", "highlighted": True},
                    ])

    def test_two_pdf_references_share_reader_but_verify_each_page(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            path = project.source / "a.pdf"
            path.write_bytes(b"first PDF bytes")
            first = Evidence(1, Path("a.pdf"), 2, 2, None, "repeat",
                             page=1, kind="pdf_page", section="Page 1")
            second = replace(first, citation=2, page=3, section="Page 3")
            cache = _ReferencePreviewCache()
            turns = _PreviewTurns()
            turns.set_active("chat", [_turn("a", first, second)])
            reader = Mock(return_value=[SourceFile(
                Path("a.pdf"), "first\nrepeat\f\fthird\nrepeat",
            )])

            def preview(citation):
                item = turns.evidence("chat", "a" * 32, 0, citation)
                return _preview_saved_evidence(
                    cache, project.root, item, reader=reader,
                )

            self.assertEqual(preview(1)["page"], 1)
            result = preview(2)
            self.assertEqual(result["page"], 3)
            self.assertEqual(result["lines"][0]["text"], "third")
            reader.assert_called_once()
            path.write_bytes(b"changed PDF bytes")
            reader.return_value = [SourceFile(Path("a.pdf"), "new")]
            result = preview(2)
            self.assertEqual(result["page"], 3)
            self.assertIn("could not be verified", result["note"])
            self.assertEqual(reader.call_count, 2)
            path.unlink()
            self.assertIn("saved passage", preview(2)["note"])
            self.assertEqual(reader.call_count, 2)
            with self.assertRaises(ValueError):
                preview(99)
            self.assertEqual(reader.call_count, 2)

    def test_unknown_pdf_page_does_not_read_current_source(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            (project.source / "a.pdf").write_bytes(b"PDF bytes")
            item = Evidence(1, Path("a.pdf"), 2, 2, None, "repeat")
            cache = _ReferencePreviewCache()
            reader = Mock(return_value=[SourceFile(
                Path("a.pdf"), "first\frepeat\nlast",
            )])
            for kind, section in ((None, None), ("pdf_page", None),
                                  ("pdf_page", "Page 7")):
                with self.subTest(kind=kind, section=section):
                    preview = _preview_saved_evidence(
                        cache, project.root,
                        replace(item, kind=kind, section=section),
                        reader=reader,
                    )
                    self.assertIsNone(preview["page"])
                    self.assertIn("Page unknown", preview["location"])
                    self.assertIn("Physical page not recorded",
                                  preview["note"])
                    self.assertEqual(preview["lines"], [
                        {"number": 2, "text": "repeat", "highlighted": True},
                    ])
            reader.assert_not_called()

    def test_continuous_pdf_evidence_without_page_still_reads_source(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            (project.source / "a.pdf").write_bytes(b"PDF bytes")
            item = Evidence(1, Path("a.pdf"), 3, 3, None, "Second",
                            kind="extracted_text")
            reader = Mock(return_value=[SourceFile(
                Path("a.pdf"), "Before\nA\fSecond\nB",
            )])
            preview = _preview_saved_evidence(
                _ReferencePreviewCache(), project.root, item, reader=reader,
            )
            reader.assert_called_once()
            self.assertIsNone(preview["page"])
            self.assertIn("Extracted lines", preview["location"])
            self.assertFalse(preview["note"])
            self.assertEqual([line["text"] for line in preview["lines"]],
                             ["Before", "A", "Second", "B"])
            self.assertEqual([line["number"] for line in preview["lines"]
                              if line["highlighted"]], [3])

    def test_notebook_checks_cell_kind_heading_and_saved_range(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            path = project.source / "a.ipynb"
            path.write_text(_notebook_text(), encoding="utf-8")
            item = Evidence(1, Path("a.ipynb"), 2, 2, None, "target",
                            cell=4, kind="notebook_markdown",
                            section="Heading")
            cache = _ReferencePreviewCache()
            preview = _preview_saved_evidence(cache, project.root, item)
            self.assertIn("Cell 4", preview["location"])
            self.assertEqual(preview["lines"][0]["text"], "# Heading")
            self.assertEqual(preview["lines"][-1]["text"], "last")
            preview = _preview_saved_evidence(
                cache, project.root,
                replace(item, section="Different heading"),
            )
            self.assertIn("could not be verified", preview["note"])
            data = json.loads(_notebook_text())
            data["cells"][3]["source"] = "# Heading\nchanged\nlast"
            path.write_text(json.dumps(data), encoding="utf-8")
            preview = _preview_saved_evidence(cache, project.root, item)
            self.assertIn("could not be verified", preview["note"])
            self.assertEqual(preview["lines"][0]["text"], "target")

    def test_notebook_opens_at_code_and_at_what_it_printed(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            (project.source / "a.ipynb").write_text(_notebook_text())
            for start, end, text in (
                # Saved before the output of a cell was read.
                (1, 3, "first\ntarget\nafter"),
                (1, 5, "first\ntarget\nafter\nOutput:\nprinted"),
                (4, 5, "Output:\nprinted"),
            ):
                with self.subTest(text=text):
                    preview = _preview_saved_evidence(
                        _ReferencePreviewCache(), project.root,
                        Evidence(1, Path("a.ipynb"), start, end, None, text,
                                 cell=1, kind="notebook_code"),
                    )
                    self.assertNotIn("could not be verified", preview["note"])
                    self.assertEqual(
                        [line["text"] for line in preview["lines"]],
                        ["first", "target", "after", "Output:", "printed"],
                    )
                    self.assertEqual(
                        [line["number"] for line in preview["lines"]
                         if line["highlighted"]], [*range(start, end + 1)],
                    )

    def test_unknown_notebook_cell_does_not_read_raw_json(self):
        with TemporaryDirectory() as temporary:
            project = initialize_project(Path(temporary) / "project", "code")
            (project.source / "a.ipynb").write_text(_notebook_text())
            item = Evidence(1, Path("a.ipynb"), 2, 2, None, "target")
            reader = Mock()
            preview = _preview_saved_evidence(
                _ReferencePreviewCache(), project.root, item, reader=reader,
            )
            self.assertIn("cell unknown", preview["note"])
            self.assertEqual(preview["lines"][0]["text"], "target")
            reader.assert_not_called()


class TestPreviewTurns(unittest.TestCase):

    def setUp(self):
        self.turns = _PreviewTurns()
        self.a = Evidence(1, Path("a.pdf"), 2, 2, None, "A", page=2,
                          kind="pdf_page", section="Page 2")
        self.b = Evidence(1, Path("b.pdf"), 2, 2, None, "B", page=7,
                          kind="pdf_page", section="Page 7")
        self.turns.set_active("active", [_turn("a", self.a)])
        self.turns.set_viewed("viewed", [_turn("b", self.b)])

    def test_same_citation_and_turn_index_in_two_chats(self):
        self.assertEqual(self.turns.evidence("active", "a" * 32, 0, 1),
                         self.a)
        self.assertEqual(self.turns.evidence("viewed", "b" * 32, 0, 1),
                         self.b)
        for chat, uuid, index, citation in (
            ("active", "b", 0, 1), ("viewed", "a", 0, 1),
            ("unknown", "a", 0, 1), ("active", "a", 1, 1),
            ("viewed", "b", 0, 2), ("active", "a", -1, 1),
        ):
            with self.subTest(chat=chat, uuid=uuid, index=index):
                with self.assertRaises(ValueError):
                    self.turns.evidence(chat, uuid * 32, index, citation)

    def test_completion_updates_active_not_viewed_chat(self):
        self.turns.append_active(_turn("c", self.b))
        self.assertEqual(self.turns.evidence("active", "c" * 32, 1, 1),
                         self.b)
        self.assertEqual(self.turns.evidence("viewed", "b" * 32, 0, 1),
                         self.b)
        with self.assertRaises(ValueError):
            self.turns.evidence("viewed", "c" * 32, 1, 1)

    def test_new_view_replaces_old_snapshot_and_formats_locations(self):
        saved = _turn("c", self.b)
        self.turns.set_viewed("third", [saved])
        self.assertIn("Page 7", saved["evidence"][0]["location"])
        self.assertEqual(self.turns.evidence("third", "c" * 32, 0, 1),
                         self.b)
        with self.assertRaises(ValueError):
            self.turns.evidence("viewed", "b" * 32, 0, 1)
        self.turns.set_active("third", [saved])
        with self.assertRaises(ValueError):
            self.turns.evidence("active", "a" * 32, 0, 1)

    def test_missing_metadata_is_displayed_without_inventing_a_page(self):
        record = _turn("c", replace(self.b, page=None, kind=None,
                                    section=None))
        for name in ("page", "kind", "section"):
            record["evidence"][0].pop(name)
        self.turns.set_viewed("old", [record])
        self.assertIn("Page unknown", record["evidence"][0]["location"])
        self.assertIsNone(self.turns.evidence("old", "c" * 32, 0, 1).page)

    def test_duplicate_citations_are_not_authorized(self):
        self.turns.set_viewed("third", [_turn("c", self.a, self.b)])
        with self.assertRaises(ValueError):
            self.turns.evidence("third", "c" * 32, 0, 1)
