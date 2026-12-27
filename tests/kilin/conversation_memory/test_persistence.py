"""Test the file of the memory index: what is read, ignored and refused."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.conversation_memory import persistence
from kilin.conversation_memory.persistence import (
    memory_index_path, read_memory_index, write_memory_index,
)

_DATA = {
    "model_identity": "model-A", "manifest": [["conversation_1.json", 9, 1]],
    "policy_digest": "p", "feedback_revision": "f",
    "records": [{"text": "Fjällräv"}], "vectors": {"a": [0.5]},
}


class TestMemoryIndexFile(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.path = memory_index_path(self.root)

    def test_index_is_read_as_it_was_written(self):
        self.assertEqual(self.path,
                         self.root / "indexes" / "conversation_memory.json")
        self.assertIsNone(read_memory_index(self.path))
        self.assertFalse(self.path.parent.exists())
        write_memory_index(self.path, _DATA)
        self.assertEqual(read_memory_index(self.path), {
            "format": "conversation-memory-index", **_DATA,
        })
        self.assertIn("Fjällräv", self.path.read_text(encoding="utf-8"))

    def test_damaged_index_is_ignored(self):
        """The caller builds it again."""
        write_memory_index(self.path, _DATA)
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        without = {key: value for key, value in saved.items()
                   if key != "checksum"}
        for name, content in (
            ("empty", b""), ("not text", b"\xff"), ("not JSON", b"{"),
            ("not an object", b"[]"), ("no fields", b"{}"),
            ("no checksum", json.dumps(without).encode()),
            ("changed text", json.dumps({
                **saved, "model_identity": "model-B",
            }).encode()),
            ("not a number", json.dumps({
                **saved, "vectors": {"a": [float("nan")]},
            }).encode()),
        ):
            with self.subTest(name=name):
                self.path.write_bytes(content)
                self.assertIsNone(read_memory_index(self.path))
        with self.assertRaises(ValueError):
            write_memory_index(self.path, {"vectors": [float("nan")]})
        for name, data in (
            ("other format", {**_DATA, "format": "other"}),
            ("more fields", {**_DATA, "more": 1}),
            ("fewer fields", {"records": []}),
        ):
            with self.subTest(name=name):
                write_memory_index(self.path, data)
                self.assertIsNone(read_memory_index(self.path))
        self.path.unlink()
        self.path.mkdir()
        self.assertIsNone(read_memory_index(self.path))

    def test_too_large_index_is_neither_written_nor_read(self):
        write_memory_index(self.path, _DATA)
        saved = self.path.read_bytes()
        with patch.object(persistence, "_MAX_BYTES", len(saved)):
            self.assertIsNotNone(read_memory_index(self.path))
            write_memory_index(self.path, _DATA)
        with patch.object(persistence, "_MAX_BYTES", len(saved) - 1):
            self.assertIsNone(read_memory_index(self.path))
            with self.assertRaisesRegex(ValueError, "too large"):
                write_memory_index(self.path, _DATA)
        self.assertEqual(self.path.read_bytes(), saved)

    def test_links_and_other_files_are_refused(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        folder = self.path.parent

        def refused(message):
            for action in (lambda: read_memory_index(self.path),
                           lambda: write_memory_index(self.path, _DATA)):
                with self.assertRaisesRegex(ValueError, message):
                    action()

        folder.write_text("A file", encoding="utf-8")
        refused("directory is invalid")
        self.assertEqual(folder.read_text(encoding="utf-8"), "A file")
        folder.unlink()
        try:
            folder.symlink_to(elsewhere, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links are not available: {error}")
        refused("directory is invalid")
        folder.unlink()
        folder.mkdir()
        self.path.symlink_to(elsewhere / "index.json")
        refused("cannot be a link")
        self.assertEqual(list(elsewhere.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
