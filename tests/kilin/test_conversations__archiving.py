"""Test deleting conversations, which moves their files aside.

Cover which conversation is chosen next, equal file names, lock files, and
files that are moved back by hand.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from datetime import datetime, timezone
import subprocess
import sys
import unittest
from unittest.mock import patch

from kilin import conversations as module
from kilin.conversation_ownership import (
    ConversationFileLock, ConversationLockedError,
)

from tests.kilin._conversation_store_support import ConversationStoreFixture


class TestStoreArchiving(ConversationStoreFixture):
    """Preserve deleted records without losing the active conversation."""

    def test_archive_last_conversation_creates_new_empty_active(self):
        old = self.store.ensure()
        old_path = self.store.state_path(old)
        active, archived = self.store.archive(old.conversation_id)
        self.assertEqual(archived.parent.name, ".deleted")
        self.assertEqual(archived.name, old_path.name)
        self.assertTrue(archived.is_file())
        self.assertEqual(self.store.state_path(active).parent,
                         old_path.parent)
        self.assertEqual(self.store.active(), active)
        self.assertNotEqual(old.conversation_id, active.conversation_id)
        self.assertTrue(self.store.is_empty(active.conversation_id))
        self.assertEqual(len(self.store.conversations()), 1)
        self.assertIn(old.conversation_id,
                      archived.read_text(encoding="utf-8"))

    def test_archive_last_borrowed_owner_reserves_original_filename(self):
        """Create a replacement without colliding with an owned sidecar."""

        when = datetime(2026, 11, 5, 9, 10, 11, tzinfo=timezone.utc)
        with patch.object(module, "datetime") as clock:
            clock.now.return_value = when
            old = self.store.create()
            path = self.store.state_path(old)
            with ConversationFileLock(path) as owner:
                active, archived = self.store.archive(
                    old.conversation_id, ownership=owner
                )
                replacement = self.store.state_path(active)
                self.assertTrue(owner.holds(path))
                self.assertTrue(archived.is_file())
                self.assertFalse(path.exists())
                self.assertNotEqual(replacement, path)
                self.assertTrue(replacement.is_file())
                self.assertTrue(owner.lock_path.is_file())
                self.assertNotEqual(
                    ConversationFileLock(replacement).lock_path,
                    owner.lock_path,
                )

    def test_new_conversation_skips_archived_lock_companion(self):
        """Preserve a restorable name even if no JSON exists at that path."""

        when = datetime(2026, 11, 5, 9, 10, 11, tzinfo=timezone.utc)
        old_path = self.store.root / "conversation_2026-11-05T09-10-11.json"
        with ConversationFileLock(old_path) as old:
            with patch.object(module, "datetime") as clock:
                clock.now.return_value = when
                item = self.store.create()
                self.assertNotEqual(self.store.state_path(item), old_path)
                self.assertTrue(old.holds(old_path))
                self.assertTrue(self.store.state_path(item).is_file())

    def test_archive_active_selects_latest_remaining(self):
        first = self.store.create()
        second = self.store.create()
        third = self.store.create()
        with patch("kilin.conversations._utc_timestamp",
                   return_value="2099-01-01T00:00:00Z"):
            self.store.touch(first.conversation_id)
        self.store.select(third.conversation_id)
        active, archived = self.store.archive(third.conversation_id)
        self.assertEqual(active.conversation_id, first.conversation_id)
        self.assertEqual(self.store.active().conversation_id,
                         first.conversation_id)
        self.assertTrue(archived.is_file())
        self.assertIn(second, self.store.conversations())

    def test_archive_nonactive_keeps_current_selection(self):
        first = self.store.create()
        second = self.store.create()
        active, archived = self.store.archive(first.conversation_id)
        self.assertEqual(active, second)
        self.assertEqual(self.store.active(), second)
        self.assertTrue(archived.is_file())
        with self.assertRaisesRegex(ValueError, "not found"):
            self.store.state_path(first.conversation_id)

    def test_archive_collision_appends_number_without_overwrite(self):
        item = self.store.create()
        path = self.store.state_path(item)
        folder = self.store.root / ".deleted"
        folder.mkdir()
        existing = folder / path.name
        existing.write_text("original archive", encoding="utf-8")
        active, archived = self.store.archive(item.conversation_id)
        self.assertEqual(
            existing.read_text(encoding="utf-8"), "original archive"
        )
        self.assertEqual(archived.name,
                         f"{path.stem}_2{path.suffix}")
        self.assertTrue(archived.exists())
        self.assertNotEqual(active.conversation_id,
                            item.conversation_id)

    def test_archive_keeps_hidden_lock_companion_at_original_path(self):
        """Keep the lock inode stable while the JSON moves to .deleted."""

        # Another conversation stays, so no replacement takes the name.
        self.store.create()
        item = self.store.create()
        path = self.store.state_path(item)
        lock = ConversationFileLock(path).lock_path
        lock.write_text("", encoding="utf-8")
        before = lock.stat()
        _, archived = self.store.archive(item.conversation_id)
        self.assertTrue(archived.is_file())
        self.assertTrue(lock.is_file())
        self.assertEqual((lock.stat().st_dev, lock.stat().st_ino),
                         (before.st_dev, before.st_ino))
        self.assertFalse(
            ConversationFileLock(archived).lock_path.exists()
        )

    def test_restored_conversation_reuses_hidden_lock_when_opened(self):
        """A manually restored JSON reuses the original stable companion."""

        kept = self.store.create()
        item = self.store.create()
        path = self.store.state_path(item)
        lock = ConversationFileLock(path).lock_path
        _, archived = self.store.archive(item.conversation_id)
        before = lock.stat()
        archived.rename(path)
        reopened = module.ConversationStore(self.project)
        reopened.ensure()
        self.assertIn(
            item.conversation_id,
            [x.conversation_id for x in reopened.conversations()],
        )
        with module.conversation_write_ownership(path):
            self.assertTrue(lock.is_file())
        self.assertEqual((lock.stat().st_dev, lock.stat().st_ino),
                         (before.st_dev, before.st_ino))
        self.assertFalse(
            ConversationFileLock(archived).lock_path.exists()
        )
        self.assertIn(
            kept.conversation_id,
            [x.conversation_id for x in reopened.conversations()],
        )

    def test_archive_while_borrowed_blocks_independent_process(self):
        """Retain the same OS lock during archival of an active trace."""

        self.store.create()
        item = self.store.create()
        path = self.store.state_path(item)
        command = [
            sys.executable, "-c",
            "import sys; from kilin.conversation_ownership import "
            "ConversationFileLock; "
            "owner = ConversationFileLock(sys.argv[1]); "
            "owner.acquire(); owner.release()",
            str(path),
        ]
        with ConversationFileLock(path) as owner:
            before = owner.lock_path.stat()
            _, archived = self.store.archive(
                item.conversation_id, ownership=owner
            )
            self.assertTrue(archived.is_file())
            self.assertFalse(path.exists())
            self.assertTrue(owner.holds(path))
            self.assertTrue(owner.lock_path.is_file())
            self.assertEqual(
                (owner.lock_path.stat().st_dev,
                 owner.lock_path.stat().st_ino),
                (before.st_dev, before.st_ino),
            )
            rejected = subprocess.run(
                command, capture_output=True, text=True,
                timeout=15, check=False,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("ConversationLockedError", rejected.stderr)
        accepted = subprocess.run(
            command, capture_output=True, text=True,
            timeout=15, check=False,
        )
        self.assertEqual(accepted.returncode, 0, accepted.stderr)

    def test_archive_refuses_an_unborrowed_active_lock(self):
        """Reject deletion while another owner holds the conversation."""

        item = self.store.create()
        path = self.store.state_path(item)
        before = path.read_bytes()
        with ConversationFileLock(path):
            with self.assertRaises(ConversationLockedError):
                self.store.archive(item.conversation_id)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(self.store.active(), item)
        self.assertTrue(path.is_file())

    def test_repeated_archive_restore_keeps_single_companion(self):
        """Never create a second sidecar during repeated manual recovery."""

        self.store.create()
        item = self.store.create()
        path = self.store.state_path(item)
        lock = ConversationFileLock(path).lock_path
        with ConversationFileLock(path):
            pass
        before = lock.stat()
        for _ in range(3):
            _, archived = self.store.archive(item.conversation_id)
            self.assertTrue(lock.is_file())
            self.assertFalse(
                ConversationFileLock(archived).lock_path.exists()
            )
            archived.rename(path)
            self.store = module.ConversationStore(self.project)
            self.store.ensure()
            with module.conversation_write_ownership(path):
                pass
            self.assertEqual(
                (lock.stat().st_dev, lock.stat().st_ino),
                (before.st_dev, before.st_ino),
            )

    def test_manually_restored_path_respects_existing_ownership(self):
        """Reject another lease even when archived JSON is moved back."""

        self.store.create()
        item = self.store.create()
        path = self.store.state_path(item)
        with ConversationFileLock(path) as owner:
            _, archived = self.store.archive(
                item.conversation_id, ownership=owner
            )
            archived.rename(path)
            with self.assertRaises(ConversationLockedError):
                ConversationFileLock(path).acquire()
        with ConversationFileLock(path):
            pass

    def test_archive_collision_skips_multiple_reserved_names(self):
        item = self.store.create()
        path = self.store.state_path(item)
        folder = self.store.root / ".deleted"
        folder.mkdir()
        (folder / path.name).write_text("1", encoding="utf-8")
        (folder / f"{path.stem}_2.json").write_text("2", encoding="utf-8")
        _, archived = self.store.archive(item.conversation_id)
        self.assertEqual(archived.name, f"{path.stem}_3.json")

    def test_archived_files_not_rediscovered(self):
        item = self.store.create()
        self.store.archive(item.conversation_id)
        reopened = module.ConversationStore(self.project)
        reopened.ensure()
        self.assertNotIn(item.conversation_id,
                         [x.conversation_id for x in reopened.conversations()])

    def test_symlinked_deleted_folder_is_rejected(self):
        item = self.store.create()
        outside = self.base / "outside"
        outside.mkdir()
        try:
            (self.store.root / ".deleted").symlink_to(
                outside, target_is_directory=True
            )
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links unavailable: {error}")
        with self.assertRaisesRegex(ValueError, "must not be a link"):
            self.store.archive(item.conversation_id)
        self.assertTrue(self.store.state_path(item).is_file())
        self.assertEqual(list(outside.iterdir()), [])

    def test_archive_unknown_id_does_not_create_deleted_directory(self):
        item = self.store.create()
        with self.assertRaisesRegex(ValueError, "not found"):
            self.store.archive("not-there")
        self.assertFalse((self.store.root / ".deleted").exists())
        self.assertEqual(self.store.active(), item)

    def test_missing_source_archive_does_not_change_registry(self):
        item = self.store.create()
        self.store.state_path(item).unlink()
        with self.assertRaises(OSError):
            self.store.archive(item.conversation_id)
        self.assertEqual(self.store.active(), item)

    def test_a_chat_without_a_number_can_be_archived(self):
        """Chats of beta 3 have none; the numbers of the others go on."""

        self._candidate("conversation_unnumbered.json")
        self.store.ensure()
        first = self.store.create()
        self.assertEqual(first.number, 1)
        self.store.archive("conversation_unnumbered")
        self.store.archive(first.conversation_id)
        self.assertEqual(self.store.create().number, 3)


if __name__ == "__main__":
    unittest.main()
