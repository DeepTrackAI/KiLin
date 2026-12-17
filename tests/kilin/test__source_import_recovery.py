"""Exercise partial source indexing, recovery and strict reader boundaries.

The tests use real workspace and index persistence with a deterministic
embedding adapter, without loading language models or running OCR.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import errno
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pypdf import PdfWriter

from kilin import rag
from kilin.project import configure_project, initialize_project
from kilin.repository import build_repository_manifest, scan_repository
from kilin.source_manifest import refresh_source_manifest
from kilin.sources.sources import read_repository_files
from kilin.workspace import add_project_sources, preview_project_sources
from tests.kilin._rag_support import _session
from tests.kilin.retrievals._support import FakeEmbeddings


class TestSourceImportRecovery(unittest.TestCase):
    """Keep usable evidence when one managed document cannot be read."""

    def setUp(self):
        """Prepare a real project with isolated embedding resources."""
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        project = initialize_project(self.root / "project", "code")
        self.project = configure_project(project.root, {
            "extensions": [".txt", ".pdf", ".docx", ".ipynb"],
            "ocr_mode": "off", "max_file_bytes": 10000000,
        })
        self.session = _session(self.project.root)
        self.session.project = self.project
        self.embedding = FakeEmbeddings()
        self.embedding.model_id = "test-embedding"
        self.embedding.model_source = "test-embedding-source"
        self.embedding._retrieval_model_identity = "test-identity"
        self.embedding.count_tokens = lambda text: max(1, len(text.split()))
        self.good = self.project.source / "good.txt"
        self.good.write_text("A useful observation about cells.")

    def _index(self):
        """Publish the prepared generation and return its indexed names."""
        refresh_source_manifest(self.project)
        session = self.session
        (session.chunks, session.indexes, session.index_status,
         session.source_changes) = session._prepare_retrieval(self.embedding)
        return {chunk.path.as_posix() for chunk in session.chunks}

    def _encrypted(self, path):
        """Create a real encrypted PDF in the selected workspace."""
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.encrypt("secret")
        writer.write(path)

    def test_bad_document_does_not_block_later_imports(self):
        """Reject invalid PDFs, Word documents and notebook structures."""
        bad = self.project.source / "bad.pdf"
        self._encrypted(bad)
        (self.project.source / "bad.docx").write_bytes(b"not a zip")
        (self.project.source / "bad.ipynb").write_text("not JSON")
        self.assertEqual(self._index(), {"good.txt"})
        failures = self.session.source_read_failures
        self.assertEqual({row["path"] for row in failures}, {
            "bad.pdf", "bad.docx", "bad.ipynb",
        })
        self.assertTrue(bad.is_file())
        original = self.root / "later.txt"
        original.write_text("Another useful observation.")
        add_project_sources(self.project.root, [original])
        self.embedding.calls.clear()
        self.assertEqual(self._index(), {"good.txt", "later.txt"})
        self.assertFalse(any("observation about cells" in text
                             for batch in self.embedding.calls
                             for text in batch))
        for name in ("source_text.json", "index_source_state.json"):
            data = (self.project.indexes / name).read_text()
            self.assertNotIn("bad.pdf", data)
            self.assertNotIn("bad.ipynb", data)
        states = self.session.source_view().operation.inventory.files
        for state in states:
            if state.path.name.startswith("bad."):
                self.assertFalse(state.indexed)
                self.assertIsNone(state.sha256)

    def test_failed_previously_indexed_pdf_retries_after_repair(self):
        """Never retain old PDF text, then accept the repaired document."""
        fixture = (Path(__file__).parent / "sources" / "extensions"
                   / "fixtures" / "ocr_mixed.pdf")
        path = self.project.source / "paper.pdf"
        copyfile(fixture, path)
        self.assertEqual(self._index(), {"good.txt", "paper.pdf"})
        self._encrypted(path)
        self.assertEqual(self._index(), {"good.txt"})
        self.assertEqual(self.session.source_read_failures[0]["path"],
                         "paper.pdf")
        self.assertNotIn("paper.pdf", (
            self.project.indexes / "source_text.json").read_text())
        copyfile(fixture, path)
        self.assertEqual(self._index(), {"good.txt", "paper.pdf"})
        self.assertEqual(self.session.source_read_failures, ())

    def test_access_error_omits_file_but_resource_error_propagates(self):
        """Skip permission failures, not descriptor exhaustion."""
        blocked = self.project.source / "blocked.txt"
        blocked.write_text("Temporarily unreadable evidence.")
        self.assertEqual(self._index(), {"good.txt", "blocked.txt"})
        original_open = Path.open
        failure = PermissionError(errno.EACCES, "denied", str(blocked))

        def opening(path, *args, **kwargs):
            if path == blocked:
                raise failure
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", opening):
            self.assertEqual(self._index(), {"good.txt"})
            self.assertEqual(self.session.source_read_failures[0]["path"],
                             "blocked.txt")
            report = scan_repository(self.project.source,
                                     extensions=[".txt"])
            with self.assertRaises(PermissionError):
                build_repository_manifest(report)
            with self.assertRaises(PermissionError):
                read_repository_files(report)
            failure = OSError(errno.EMFILE, "too many open files")
            with self.assertRaises(OSError):
                self._index()
        self.assertEqual(self._index(), {"good.txt", "blocked.txt"})
        self.assertEqual(self.session.source_read_failures, ())

    def test_mixed_preview_preserves_strict_public_default(self):
        """The GUI can drop missing paths without relaxing core validation."""
        missing = self.root / "missing.txt"
        valid = self.root / "valid.txt"
        valid.write_text("A valid source.")
        with self.assertRaises(FileNotFoundError):
            preview_project_sources(self.project, [missing, valid])
        plan = preview_project_sources(
            self.project, [missing, valid], _skip_unreadable=True,
        )
        self.assertEqual(plan["sources"], [str(valid)])
        self.assertEqual(plan["unreadable"], [str(missing)])
        self.assertIn("reason", plan["files"][0])

    def test_unexpected_extraction_error_is_not_a_file_failure(self):
        """Do not interpret programming errors as bad source content."""
        with patch.object(rag, "read_repository_files",
                          side_effect=ValueError("unexpected")):
            with self.assertRaisesRegex(ValueError, "unexpected"):
                self._index()


if __name__ == "__main__":
    unittest.main()
