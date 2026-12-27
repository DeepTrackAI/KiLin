"""Test finding saved conversations and refusing damaged ones.

Cover the order of the conversations, invalid and equal records, links, and
the reading and writing of one JSON file.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from functools import partial
import json
import unittest
from uuid import uuid4

from kilin import conversations as module
from kilin.conversation_ownership import ConversationFileLock
from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY, conversation_state, new_conversation_session,
)

from tests.kilin._conversation_store_support import (
    ConversationStoreFixture, _identified,
)
from tests.kilin._conversation_support import (
    checkpoint_state, resumable_state, saved_turn,
)


class TestStoreDiscovery(ConversationStoreFixture):
    """Discover the saved chats and skip invalid files."""

    def test_ensure_creates_an_empty_grouped_record(self):
        item = self.store.ensure()
        self.assertEqual(self.store.active(), item)
        self.assertEqual(self.store.conversations(), [item])
        self.assertTrue(item.conversation_id.startswith("conversation_"))
        self.assertEqual(item.name, "Conversation 1")
        self.assertIsNone(item.parent_conversation_id)
        self.assertIsNone(item.origin_checkpoint_id)
        self.assertTrue(item.created_at_utc.endswith("Z"))
        self.assertEqual(item.created_at_utc, item.updated_at_utc)
        path = self.store.state_path(item)
        self.assertTrue(path.name.startswith("conversation_"))
        self.assertTrue(path.is_file())
        self.assertEqual(self._state(item)["conversation_id"],
                         item.conversation_id)
        self.assertTrue(self.store.is_empty(item.conversation_id))

    def test_ensure_existing_store_is_idempotent(self):
        first = self.store.ensure()
        name = self.store.state_path(first)
        second = self.store.ensure()
        self.assertEqual(second, first)
        self.assertEqual(self.store.state_path(second), name)
        self.assertEqual(len(self.store.conversations()), 1)

    def test_latest_updated_record_becomes_active(self):
        self._candidate(
            "conversation_first.json",
            updated_at_utc="2026-10-10T11:00:00Z",
            created_at_utc="2026-10-10T01:00:00Z",
        )
        self._candidate(
            "conversation_second.json",
            updated_at_utc="2026-10-11T11:00:00Z",
            created_at_utc="2026-10-10T00:00:00Z",
        )
        self.assertEqual(self.store.ensure().conversation_id,
                         "conversation_second")
        self.assertEqual(
            [item.conversation_id for item in self.store.conversations()],
            ["conversation_second", "conversation_first"],
        )

    def test_active_tie_breaks_by_identifier(self):
        self._candidate("conversation_a.json")
        self._candidate("conversation_b.json")
        self.assertEqual(self.store.ensure().conversation_id,
                         "conversation_b")

    def test_conversation_sort_ties_by_identifier(self):
        self._candidate("conversation_b.json")
        self._candidate("conversation_a.json")
        self.store.ensure()
        self.assertEqual(
            [item.conversation_id for item in self.store.conversations()],
            ["conversation_a", "conversation_b"],
        )

    def test_select_free_leaves_out_what_another_session_has_open(self):
        """A notebook can have the latest ones open."""

        paths = [self._candidate(
            f"conversation_{number}.json",
            updated_at_utc=f"2026-10-10T1{number}:00:00Z",
        ) for number in range(3)]
        self.store.ensure()

        def selected():
            item = self.store.select_free()
            self.assertEqual(self.store.active(), item)
            return item.conversation_id

        self.assertEqual(selected(), "conversation_2")
        with ConversationFileLock(paths[2]):
            self.assertEqual(selected(), "conversation_1")
            with ConversationFileLock(paths[1]), \
                    ConversationFileLock(paths[0]):
                new = selected()
                self.assertNotIn(new, [path.stem for path in paths])
                self.assertTrue(self.store.is_empty(new))
        self.store.archive(new)
        self.assertEqual(selected(), "conversation_2")

    def test_scan_skips_invalid_paths_and_json(self):
        valid = self._candidate("conversation_valid.json")
        (self.store.root / "conversation_folder.json").mkdir()
        (self.store.root / "conversation_bad.json").write_text(
            "{", encoding="utf-8"
        )
        (self.store.root / "conversation_list.json").write_text(
            "[]", encoding="utf-8"
        )
        (self.store.root / "unrelated.json").write_text("{", encoding="utf-8")
        (self.store.root / "conversation_missing.json").write_text(
            json.dumps({"sessions": {}}), encoding="utf-8"
        )
        (self.store.root / "conversation_incomplete.json").write_text(
            json.dumps({"conversation": {"name": "Incomplete"}}),
            encoding="utf-8",
        )
        self.assertEqual(self.store.ensure().conversation_id,
                         "conversation_valid")
        self.assertEqual(self.store.state_path("conversation_valid"), valid)
        self.assertEqual(len(self.store.conversations()), 1)
        # A folder is no chat, so there is nothing to report about it.
        self.assertEqual(
            {path.stem for path in self.store.discovery_errors()},
            {"conversation_bad", "conversation_list", "conversation_missing",
             "conversation_incomplete"},
        )

    def test_discovery_ignores_file_symlinks(self):
        outside = self.base / "outside.json"
        outside.write_text(json.dumps({"conversation": {
            "conversation_id": "outside", "name": "Outside",
            "parent_conversation_id": None, "origin_checkpoint_id": None,
            "created_at_utc": "2026-10-10T00:00:00Z",
            "updated_at_utc": "2026-10-10T00:00:00Z",
        }}), encoding="utf-8")
        self.store.root.mkdir(parents=True)
        link = self.store.root / "conversation_link.json"
        try:
            link.symlink_to(outside)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links unavailable: {error}")
        self.assertEqual(len(self.store.conversations()), 0)
        first = self.store.ensure()
        self.assertNotEqual(first.conversation_id, "outside")

    def test_discovery_rejects_symlinked_traces_directory(self):
        outside = self.base / "elsewhere"
        outside.mkdir()
        self.store.root.parent.mkdir(parents=True)
        try:
            self.store.root.symlink_to(outside, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links unavailable: {error}")
        with self.assertRaisesRegex(ValueError, "must not be a link"):
            self.store.ensure()
        self.assertEqual(list(outside.iterdir()), [])

    def test_duplicate_ids_keep_first_sorted_file(self):
        earlier = self._candidate(
            "conversation_01.json", conversation_id="shared"
        )
        self._candidate("conversation_02.json", conversation_id="shared")
        self.store.ensure()
        self.assertEqual(self.store.state_path("shared"), earlier)
        self.assertEqual(len(self.store.conversations()), 1)

    def test_ensure_rebuilds_registry_after_external_removal(self):
        older = self.store.ensure()
        self.store.state_path(older).unlink()
        replacement = self.store.ensure()
        self.assertNotEqual(replacement.conversation_id,
                            older.conversation_id)
        self.assertEqual(len(self.store.conversations()), 1)

    def test_saved_turns_are_read_without_changing_the_registry(self):
        first = self.store.create()
        self._persist(first, resumable_state(
            _identified([{"question": "Q1"}])))
        self._candidate("conversation_other.json")
        self._candidate("conversation_same.json",
                        conversation_id="conversation_other")
        (self.store.root / "conversation_bad.json").write_text(
            "{", encoding="utf-8")
        (self.store.root / ".deleted").mkdir()
        (self.store.root / "conversation_other.json").rename(
            self.store.root / "conversation_another.json")
        (self.store.root / ".deleted" / "conversation_gone.json").write_text(
            "{}", encoding="utf-8")
        reader = module.ConversationStore(self.store.project_directory)
        saved = {item.conversation_id: [turn["question"] for turn in turns]
                 for item, turns in reader.saved_turns()}
        self.assertEqual(saved, {
            first.conversation_id: ["Q1"], "conversation_other": []})
        self.assertEqual(reader.conversations(), [])
        self.assertEqual(reader.discovery_errors(), {})
        self.assertEqual(self.store.active(), first)
        missing = module.ConversationStore(self.store.root / "nothing")
        self.assertEqual(list(missing.saved_turns()), [])
        self.assertFalse(missing.project_directory.exists())

    def test_saved_turns_refuse_a_linked_folder(self):
        self.store.create()
        project = self.store.project_directory / "linked"
        (project / "logs").mkdir(parents=True)
        try:
            (project / "logs" / "traces").symlink_to(
                self.store.root, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links are not available: {error}")
        with self.assertRaisesRegex(ValueError, "must not be a link"):
            list(module.ConversationStore(project).saved_turns())

    def test_malformed_unhashable_id_does_not_interrupt_discovery(self):
        """One corrupt file must not interrupt valid record discovery."""
        self._candidate("conversation_good.json")
        self._candidate("conversation_bad.json", conversation_id=["bad"])
        selected = self.store.ensure()
        self.assertEqual(selected.conversation_id, "conversation_good")
        self.assertEqual(len(self.store.conversations()), 1)

    def test_malformed_timestamp_does_not_interrupt_discovery(self):
        """Type-invalid metadata should be skipped, not used for sorting."""
        self._candidate("conversation_good.json")
        self._candidate("conversation_bad.json", updated_at_utc=None)
        selected = self.store.ensure()
        self.assertEqual(selected.conversation_id, "conversation_good")

    def test_malformed_first_duplicate_does_not_hide_valid_record(self):
        broken = self._candidate(
            "conversation_01.json", conversation_id="same",
            updated_at_utc=None,
        )
        valid = self._candidate(
            "conversation_02.json", conversation_id="same"
        )
        self.assertEqual(self.store.ensure().conversation_id, "same")
        self.assertEqual(self.store.state_path("same"), valid)
        self.assertTrue(broken.is_file())

    def test_utc_offsets_and_fractional_precisions_sort_by_actual_time(self):
        self._candidate(
            "conversation_early.json",
            created_at_utc="2026-10-10T10:00:00.050Z",
            updated_at_utc="2026-10-10T10:00:00.050Z",
        )
        self._candidate(
            "conversation_late.json",
            created_at_utc="2026-10-10T10:00:00.100+00:00",
            updated_at_utc="2026-10-10T10:00:00.100+00:00",
        )
        self._candidate(
            "conversation_first.json",
            created_at_utc="2026-10-10T10:00:00+00:00",
            updated_at_utc="2026-10-10T10:00:00+00:00",
        )
        selected = self.store.ensure()
        self.assertEqual(selected.conversation_id, "conversation_late")
        self.assertEqual(
            [item.conversation_id for item in self.store.conversations()],
            ["conversation_first", "conversation_early",
             "conversation_late"],
        )
        # Discovery must not rewrite metadata or normalize its spelling.
        saved = self._saved(self.store.state_path(selected))
        self.assertEqual(
            conversation_state(saved)["updated_at_utc"],
            "2026-10-10T10:00:00.100+00:00",
        )

    def test_archive_selects_most_recent_timestamp_not_text_order(self):
        self._candidate(
            "conversation_older.json",
            updated_at_utc="2026-10-10T10:00:00Z",
        )
        self._candidate(
            "conversation_newer.json",
            updated_at_utc="2026-10-10T10:00:00.100Z",
        )
        self._candidate(
            "conversation_archived.json",
            updated_at_utc="2026-10-10T11:00:00Z",
        )
        selected = self.store.ensure()
        self.assertEqual(selected.conversation_id, "conversation_archived")
        remaining, archived = self.store.archive(selected.conversation_id)
        self.assertEqual(remaining.conversation_id, "conversation_newer")
        self.assertTrue(archived.is_file())

    def test_valid_utc_metadata_and_unicode_names_are_preserved(self):
        original = self._candidate(
            "conversation_imported.json",
            name="Vetenskap 日本語", parent_conversation_id="parent_01",
            origin_checkpoint_id="step:12/xyz",
            created_at_utc="2026-10-10T09:00:00+00:00",
            updated_at_utc="2026-10-10T09:00:00.5Z",
        )
        selected = self.store.ensure()
        self.assertEqual(selected.name, "Vetenskap 日本語")
        self.assertEqual(selected.parent_conversation_id, "parent_01")
        self.assertEqual(selected.origin_checkpoint_id, "step:12/xyz")
        self.assertEqual(self.store.state_path(selected), original)

    def test_a_turn_is_looked_for_in_the_present_files(self):
        """Follow a file that was renamed, and notice one that is gone."""

        item = self.store.create()
        turn = saved_turn()
        self._persist(item, resumable_state([turn]))
        identifier = turn["conversation_turn_uuid"]
        contains = partial(self.store.contains_turn, item.conversation_id)
        self.assertTrue(contains(identifier))
        self.assertFalse(contains(str(uuid4())))
        self.assertFalse(self.store.contains_turn("not_there", identifier))
        path = self.store.state_path(item)
        renamed = path.rename(path.with_name("conversation_renamed.json"))
        self.assertTrue(contains(identifier))
        self.assertEqual(self.store.state_path(item), renamed)
        renamed.unlink()
        self.assertFalse(contains(identifier))


class TestStoreStrictState(ConversationStoreFixture):
    """Reject corruption before selecting, replacing, or moving records."""

    def test_only_invalid_files_do_not_create_an_empty_replacement(self):
        path = self._candidate("conversation_broken.json")
        data = self._saved(path)
        conversation_state(data)["turns"] = []
        path.write_text(json.dumps(data), encoding="utf-8")
        before = {p: p.read_bytes() for p in self.store.root.iterdir()}
        with self.assertRaisesRegex(ValueError, "no empty"):
            self.store.ensure()
        self.assertEqual(self.store.conversations(), [])
        self.assertEqual(
            {p: p.read_bytes() for p in self.store.root.iterdir()}, before,
        )
        errors = self.store.discovery_errors()
        self.assertIn(path, errors)
        errors.clear()
        self.assertIn(path, self.store.discovery_errors())

    def test_valid_sibling_remains_accessible_with_visible_errors(self):
        good = self._candidate("conversation_good.json")
        bad = self._candidate("conversation_bad.json", origin_turn_count=True)
        before = bad.read_bytes()
        selected = self.store.ensure()
        self.assertEqual(self.store.state_path(selected), good)
        self.assertIn(bad, self.store.discovery_errors())
        self.assertEqual(bad.read_bytes(), before)

    def test_core_only_files_remain_unregistered_without_data_changes(self):
        self.store.root.mkdir(parents=True)
        path = self.store.root / "conversation_core.json"
        payload = {"sessions": {
            CONVERSATION_SESSION_KEY: new_conversation_session(
                checkpoint_state("core", [saved_turn()]),
            ),
        }}
        path.write_text(json.dumps(payload), encoding="utf-8")
        before = path.read_bytes()
        named = self.store.ensure()
        self.assertNotEqual(self.store.state_path(named), path)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.store.discovery_errors(), {})
        self.assertEqual(self.store.conversations(), [named])

    def test_corruption_rejects_registered_operations_without_changes(self):
        item = self.store.create()
        state = checkpoint_state("saved", [saved_turn()])
        self._persist(item, state)
        state["checkpoint"]["turn_count"] = True
        self._persist(item, state)
        path = self.store.state_path(item)
        before, paths = path.read_bytes(), set(self.store.root.iterdir())
        operations = (
            lambda: self.store.select(item.conversation_id),
            lambda: self.store.rename(item.conversation_id, "Changed"),
            lambda: self.store.touch(item.conversation_id),
            lambda: self.store.is_empty(item.conversation_id),
            lambda: self.store.create(branch_from=item.conversation_id),
            lambda: self.store.archive(item.conversation_id),
            lambda: self.store.contains_turn(item.conversation_id,
                                            state["turns"][0][
                                                "conversation_turn_uuid"]),
            self.store.ensure,
        )
        for operation in operations:
            with self.subTest(operation=operation):
                with self.assertRaises(ValueError):
                    operation()
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(set(self.store.root.iterdir()), paths)
                self.assertEqual(self.store.active(), item)
                self.assertEqual(self.store.conversations(), [item])
        self.assertFalse((self.store.root / ".deleted").exists())

    def test_changed_registration_preserves_new_identity(self):
        item = self.store.create()
        self._persist(item, {"conversation_id": "external_identity"})
        path = self.store.state_path(item)
        before = path.read_bytes()
        for operation in (self.store.touch, self.store.select):
            with self.subTest(operation=operation):
                with self.assertRaisesRegex(ValueError, "registration"):
                    operation(item.conversation_id)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(self.store.active(), item)

    def test_coordinated_writer_never_receives_invalid_saved_state(self):
        item = self.store.create()
        self._persist(item, {"checkpoint_id": "incomplete"})
        path = self.store.state_path(item)
        before = path.read_bytes()
        writes = []
        with ConversationFileLock(path) as owner:
            with self.assertRaises(ValueError):
                self.store.touch(item.conversation_id, ownership=owner,
                                 state_writer=writes.append)
        self.assertEqual(writes, [])
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.store.active(), item)


class TestConversationJsonHelpers(ConversationStoreFixture):
    """Test isolated JSON utilities and their failure mapping."""

    def test_files_are_written_completely_or_not_at_all(self):
        """Make the folder, keep accents, and refuse what is no JSON."""

        path = self.base / "subfolder" / "nested.json"
        module._write_json(path, {"title": "Göteborg", "saved": [1]})
        text = path.read_text(encoding="utf-8")
        self.assertEqual(
            text, '{\n  "title": "Göteborg",\n  "saved": [\n    1\n  ]\n}\n',
        )
        for value in (object(), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    module._write_json(path, {"saved": value})
                self.assertEqual(path.read_text(encoding="utf-8"), text)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_a_file_that_cannot_be_read_is_invalid(self):
        """A missing file and binary content are errors of the chat."""

        path = self.base / "invalid.json"
        with self.assertRaisesRegex(ValueError, "invalid"):
            module._read_json(path)
        path.write_bytes(b"\xff\xfe")
        with self.assertRaises(ValueError):
            module._read_json(path)


if __name__ == "__main__":
    unittest.main()
