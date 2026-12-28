"""Test the store of conversations: construction, creation, and selection.

Use real JSON files in isolated temporary directories without loading models.
The other modules of this name cover discovery, branches, changes, and
deletion.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict
from datetime import datetime, timezone
import json
import unittest
from unittest.mock import patch

from kilin import conversations as module
from kilin.conversation_format import CONVERSATION_SESSION_KEY

from tests.kilin._conversation_store_support import (
    ConversationStoreFixture, _identified,
)
from tests.kilin._conversation_support import resumable_state


class TestStoreConstruction(ConversationStoreFixture):
    """Verify initialization and immutable metadata before filesystem I/O."""

    def test_constructor_does_not_create_project_or_traces(self):
        self.assertFalse(self.project.exists())
        self.assertEqual(self.store.project_directory, self.project)
        self.assertEqual(self.store.root, self.project / "logs/traces")
        self.assertFalse(self.store.root.exists())

    def test_project_path_is_expanded_and_resolved(self):
        absolute = self.project / ".." / "project"
        store = module.ConversationStore(absolute)
        self.assertEqual(store.project_directory, self.project)

    def test_active_without_ensure_or_create_fails(self):
        with self.assertRaisesRegex(RuntimeError, "No active"):
            self.store.active()

    def test_empty_registry_and_immutable_metadata(self):
        self.assertEqual(self.store.conversations(), [])
        self.assertEqual(
            module.__all__, ["ConversationInfo", "ConversationStore"]
        )
        item = self.store.create()
        with self.assertRaises(FrozenInstanceError):
            item.name = "changed"

    def test_direct_metadata_requires_explicit_origin_turn_count(self):
        item = self.store.create()
        settings = asdict(item)
        self.assertIsNone(settings.pop("origin_turn_count"))
        self.assertIsNone(self._state(item)["origin_turn_count"])
        with self.assertRaisesRegex(TypeError, "origin_turn_count"):
            module.ConversationInfo(**settings)
        for count in (None, 0, 2):
            with self.subTest(count=count):
                metadata = module.ConversationInfo(
                    **settings, origin_turn_count=count,
                )
                self.assertEqual(metadata.origin_turn_count, count)


class TestStoreSelectionAndCreation(ConversationStoreFixture):
    """Test independent creation, selection, and name/path collisions."""

    def test_create_without_ensure_initializes_storage(self):
        item = self.store.create()
        self.assertTrue(self.store.state_path(item).is_file())
        self.assertEqual(self.store.active(), item)
        self.assertEqual(self.store.conversations(), [item])

    def test_create_twice_sets_active_and_allocates_second_name(self):
        first = self.store.create()
        second = self.store.create()
        self.assertNotEqual(first.conversation_id, second.conversation_id)
        self.assertNotEqual(self.store.state_path(first),
                            self.store.state_path(second))
        self.assertEqual((first.name, second.name),
                         ("Conversation 1", "Conversation 2"))
        self.assertEqual(self.store.active(), second)

    def test_create_writes_unicode_metadata_without_ascii_escaping(self):
        item = self.store.create()
        renamed = self.store.rename(item.conversation_id, "Fråga 日本語")
        raw = self.store.state_path(renamed).read_text(encoding="utf-8")
        self.assertIn("Fråga 日本語", raw)
        self.assertTrue(raw.endswith("\n"))
        self.assertEqual(self._state(renamed)["name"], "Fråga 日本語")

    def test_select_existing_and_unknown_does_not_change_active(self):
        first = self.store.create()
        second = self.store.create()
        self.assertEqual(self.store.select(first.conversation_id), first)
        self.assertEqual(self.store.active(), first)
        for invalid in ("missing", "", None, 5, []):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "not found"):
                    self.store.select(invalid)
                self.assertEqual(self.store.active(), first)
        self.assertEqual(len(self.store.conversations()), 2)
        self.assertIn(second, self.store.conversations())

    def test_state_path_resolves_metadata_or_id(self):
        item = self.store.create()
        self.assertEqual(self.store.state_path(item),
                         self.store.state_path(item.conversation_id))
        with self.assertRaisesRegex(ValueError, "not found"):
            self.store.state_path("not-registered")

    def test_new_path_suffixes_timestamp_collision(self):
        self.store.root.mkdir(parents=True)
        with patch("kilin.conversations.datetime") as clock:
            clock.now.return_value.strftime.return_value = "same-time"
            first = self.store._new_path()
            first.touch()
            second = self.store._new_path()
            second.touch()
            third = self.store._new_path()
        self.assertEqual(first.name, "conversation_same-time.json")
        self.assertEqual(second.name, "conversation_same-time_2.json")
        self.assertEqual(third.name, "conversation_same-time_3.json")

    def test_create_does_not_replace_an_existing_file_on_collision(self):
        self.store.root.mkdir(parents=True)
        with patch("kilin.conversations.datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(
                2026, 10, 12, 12, 0, tzinfo=timezone.utc
            )
            existing = (
                self.store.root / "conversation_2026-10-12T12-00-00.json"
            )
            existing.write_text("do not replace", encoding="utf-8")
            item = self.store.create()
        self.assertEqual(
            existing.read_text(encoding="utf-8"), "do not replace"
        )
        self.assertEqual(self.store.state_path(item).name,
                         "conversation_2026-10-12T12-00-00_2.json")

    def test_timestamp_has_expected_utc_format(self):
        self.assertRegex(
            module._utc_timestamp(),
            r"^\d{4}-\d{2}-\d{2}T\d\d:\d\d:\d\d\.\d{3}Z$",
        )

    def test_temporary_file_symlink_cannot_overwrite_external_file(self):
        """A malicious predictable .json.tmp link must not be followed."""
        self.store.root.mkdir(parents=True)
        target = self.base / "unrelated.txt"
        target.write_text("Do not change", encoding="utf-8")
        path = self.store.root / "conversation_fixed.json"
        temporary = path.with_suffix(".json.tmp")
        try:
            temporary.symlink_to(target)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links unavailable: {error}")
        with patch.object(self.store, "_new_path", return_value=path):
            self.store.create()
        self.assertEqual(target.read_text(encoding="utf-8"), "Do not change")
        self.assertTrue(temporary.is_symlink())
        self.assertTrue(path.is_file())
        self.assertEqual(
            list(self.store.root.glob(f".{path.name}.*.tmp")), []
        )

    def test_a_new_name_is_never_in_use(self):
        """After a deletion, count on to the next name that is free."""

        first = self.store.ensure()
        second = self.store.create()
        third = self.store.create()
        self.assertEqual([first.name, second.name, third.name],
                         [f"Conversation {number}" for number in (1, 2, 3)])
        self.store.archive(second.conversation_id)
        self.assertEqual(self.store.create().name, "Conversation 4")
        self.store.rename(first.conversation_id, "Conversation 5")
        self.assertEqual(self.store.create().name, "Conversation 6")
        # A name that is free again can be used; a number is never repeated.
        newest = self.store.active()
        self.store.archive(newest.conversation_id)
        again = self.store.create()
        self.assertEqual(again.name, newest.name)
        self.assertEqual(again.number, newest.number + 1)

    def test_a_name_that_is_taken_in_between_is_not_overwritten(self):
        """Look again after the file is locked, and register nothing."""

        first = self.store.ensure()
        path = self.store.root / "conversation_taken.json"
        path.write_text("mine", encoding="utf-8")
        with patch.object(self.store, "_new_path", return_value=path):
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                self.store.create()
        self.assertEqual(path.read_text(encoding="utf-8"), "mine")
        self.assertEqual(self.store.active(), first)
        self.assertEqual(self.store.conversations(), [first])


class TestStoreEmptyState(ConversationStoreFixture):
    """Classify missing, populated, and corrupt turn state."""

    def test_new_grouped_conversation_is_empty(self):
        item = self.store.ensure()
        self.assertTrue(self.store.is_empty(item.conversation_id))

    def test_missing_turn_field_counts_as_empty(self):
        item = self.store.create()
        data = self._saved(self.store.state_path(item))
        state = data["sessions"][CONVERSATION_SESSION_KEY]["resume_state"]
        state.pop("turns", None)
        self.store.state_path(item).write_text(
            json.dumps(data), encoding="utf-8"
        )
        self.assertTrue(self.store.is_empty(item.conversation_id))

    def test_saved_turns_are_not_empty(self):
        item = self.store.create()
        self._persist(item, resumable_state(
            _identified([{"question": "Hello"}]),
        ))
        self.assertFalse(self.store.is_empty(item.conversation_id))
        self._persist(item, resumable_state([]))
        self.assertTrue(self.store.is_empty(item.conversation_id))

    def test_non_list_turns_are_rejected(self):
        item = self.store.create()
        for invalid in ({}, "hello", None, 2, False):
            with self.subTest(invalid=invalid):
                self._persist(item, {
                    **resumable_state(), "turns": invalid,
                })
                with self.assertRaisesRegex(ValueError, "invalid"):
                    self.store.is_empty(item.conversation_id)

    def test_invalid_or_missing_saved_file_fails(self):
        item = self.store.create()
        path = self.store.state_path(item)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.store.is_empty(item.conversation_id)
        with self.assertRaisesRegex(ValueError, "not found"):
            self.store.is_empty("missing")


if __name__ == "__main__":
    unittest.main()
