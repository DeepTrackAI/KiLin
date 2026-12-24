"""Test the saved decisions about the chats of a project.

The files are real; no model and no index is needed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.conversation_memory import remembered
from kilin.conversation_memory.remembered import (
    RememberedConflictError, RememberedSnapshot, RememberedStore,
)
from kilin.conversation_ownership import (
    ConversationFileLock, ConversationLockedError,
)
from kilin.conversations import ConversationStore


class TestRememberedStore(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.chats = ConversationStore(self.root)
        self.one = self.chats.create().conversation_id
        self.two = self.chats.create().conversation_id
        self.store = RememberedStore(self.root)

    def test_reading_creates_nothing(self) -> None:
        self.assertEqual(self.store.load(), RememberedSnapshot())
        self.assertEqual(len(self.store.load().revision), 64)
        self.assertFalse((self.root / "memory").exists())

    def test_chat_is_kept_out_and_taken_back_in(self) -> None:
        first = self.store.keep_out(self.one)
        self.assertEqual(first.kept_out, {self.one})
        self.assertEqual(self.store.load(), first)
        self.assertEqual(json.loads(self.store.path.read_text("utf-8")), {
            "format": "conversation-memory-remembered",
            "kept_out": [self.one]})
        both = self.store.keep_out(
            self.two, expected_revision=first.revision)
        self.assertEqual(both.kept_out, {self.one, self.two})
        # The same decision again changes nothing.
        self.assertEqual(self.store.keep_out(self.two), both)
        back = self.store.keep_out(self.one, False)
        self.assertEqual(back.kept_out, {self.two})
        self.assertEqual(
            self.store.keep_out(self.two, False).kept_out, frozenset())

    def test_only_chats_of_the_project(self) -> None:
        with self.assertRaisesRegex(ValueError, "belong to the project"):
            self.store.keep_out("conversation_other")
        self.chats.archive(self.one)
        with self.assertRaisesRegex(ValueError, "belong to the project"):
            self.store.keep_out(self.one)
        with self.assertRaisesRegex(ValueError, "True or False"):
            self.store.keep_out(self.two, 1)
        self.assertFalse(self.store.path.exists())

    def test_decision_about_a_deleted_chat_stays(self) -> None:
        """Its file can be moved back by hand."""

        self.store.keep_out(self.one)
        self.chats.archive(self.one)
        self.assertEqual(
            self.store.keep_out(self.two).kept_out, {self.one, self.two})

    def test_stale_and_parallel_changes(self) -> None:
        first = self.store.keep_out(self.one)
        self.store.keep_out(self.two)
        with self.assertRaises(RememberedConflictError):
            self.store.keep_out(
                self.one, False, expected_revision=first.revision)
        with ConversationFileLock(self.store.path):
            with self.assertRaises(ConversationLockedError):
                self.store.keep_out(self.one, False)
        self.assertEqual(
            self.store.load().kept_out, {self.one, self.two})

    def test_invalid_files_are_refused(self) -> None:
        self.store.path.parent.mkdir()
        valid = {"format": "conversation-memory-remembered", "kept_out": []}
        for content in (
            b"{", b"\xff", b"[]", json.dumps({**valid, "more": 1}).encode(),
            json.dumps({**valid, "format": "other"}).encode(),
            json.dumps({**valid, "kept_out": {}}).encode(),
            json.dumps({**valid, "kept_out": [1]}).encode(),
            json.dumps({**valid, "kept_out": [""]}).encode(),
        ):
            with self.subTest(content=content):
                self.store.path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, "are invalid"):
                    self.store.load()
                with self.assertRaisesRegex(ValueError, "are invalid"):
                    self.store.keep_out(self.one)
                self.assertEqual(self.store.path.read_bytes(), content)
        self.store.path.write_text(json.dumps(valid), encoding="utf-8")
        self.assertEqual(self.store.load().kept_out, frozenset())
        with patch.object(remembered, "_MAX_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "are invalid"):
                self.store.load()

    def test_links_are_refused(self) -> None:
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        memory = self.root / "memory"
        try:
            memory.symlink_to(elsewhere, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links are not available: {error}")
        with self.assertRaisesRegex(ValueError, "memory folder is invalid"):
            self.store.keep_out(self.one)
        memory.unlink()
        memory.mkdir()
        self.store.path.symlink_to(elsewhere / "target.json")
        with self.assertRaisesRegex(ValueError, "are invalid"):
            self.store.load()
        self.assertEqual(list(elsewhere.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
