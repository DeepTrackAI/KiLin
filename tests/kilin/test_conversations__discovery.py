"""Test finding saved conversations and refusing damaged ones.

Cover the order of the conversations, invalid and equal records, links, and
the reading and writing of one JSON file.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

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
    """Discover canonical records and skip obsolete or invalid files."""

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

    def test_ensure_skips_obsolete_record_without_deleting_it(self):
        old = self._candidate("conversation_old.json")
        old.write_text(json.dumps({"conversation": {
            "conversation_id": "conversation_old", "name": "Old",
        }}), encoding="utf-8")
        before = old.read_bytes()
        new = self._candidate(
            "conversation_new.json", name="Grouped",
            updated_at_utc="2026-10-12T10:00:00.000Z",
        )
        selected = self.store.ensure()
        self.assertEqual(selected.name, "Grouped")
        self.assertEqual(self.store.state_path("conversation_new"), new)
        self.assertEqual(old.read_bytes(), before)
        self.assertNotIn("conversation_old", [
            item.conversation_id for item in self.store.conversations()
        ])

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

    def test_metadata_validator_rejects_invalid_identifiers(self):
        invalid = (
            None, False, 123, [], {}, "", " ", "bad id", "bad/id",
            "bad\nline", "_leading", "-leading", "name.with.dot",
        )
        good = self._candidate("conversation_good.json")
        for index, value in enumerate(invalid):
            with self.subTest(value=value):
                candidate = self._candidate(
                    f"conversation_bad_{index}.json",
                    conversation_id=value,
                )
                self.assertEqual(
                    self.store.ensure().conversation_id,
                    "conversation_good",
                )
                self.assertEqual(len(self.store.conversations()), 1)
                self.assertTrue(candidate.exists())
                self.assertEqual(
                    self.store.state_path("conversation_good"), good
                )

    def test_metadata_validator_rejects_missing_and_invalid_names(self):
        invalid = (None, False, 0, [], {}, "", "   ", "x" * 81)
        self._candidate("conversation_good.json")
        for index, value in enumerate(invalid):
            with self.subTest(value=value):
                self._candidate(
                    f"conversation_bad_{index}.json", name=value
                )
                selected = self.store.ensure()
                self.assertEqual(
                    selected.conversation_id, "conversation_good"
                )
                self.assertEqual(len(self.store.conversations()), 1)

    def test_metadata_validator_checks_optional_parent_and_checkpoint(self):
        self._candidate("conversation_good.json")
        invalid_fields = {
            "parent_conversation_id": (
                False, 42, [], {}, "", "bad parent", "bad/id"
            ),
            "origin_checkpoint_id": (False, 2, [], {}, ""),
            "origin_turn_count": (False, True, -1, 1.5, "2", [], {}),
        }
        number = 0
        for field, values in invalid_fields.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    self._candidate(
                        f"conversation_bad_{number}.json",
                        **{field: value},
                    )
                    number += 1
                    self.assertEqual(
                        self.store.ensure().conversation_id,
                        "conversation_good",
                    )
                    self.assertEqual(len(self.store.conversations()), 1)

    def test_metadata_validator_rejects_invalid_utc_timestamps(self):
        invalid = (
            None, False, 5, [], {}, "", "not-a-date",
            "2026-10-10", "2026-10-10T10:00:00",
            "2026-10-10T10:00:00+01:00",
            "2026-10-10T10:00:00-00:00",
            "2026-10-10T10:00:00.1234567Z",
            "2026-13-10T10:00:00Z",
            "2026-02-30T10:00:00Z",
            "2026-10-10T25:00:00Z",
            " 2026-10-10T10:00:00Z",
        )
        self._candidate("conversation_good.json")
        for field in ("created_at_utc", "updated_at_utc"):
            for index, value in enumerate(invalid):
                with self.subTest(field=field, value=value):
                    self._candidate(
                        f"conversation_bad_{field}_{index}.json",
                        **{field: value},
                    )
                    self.assertEqual(
                        self.store.ensure().conversation_id,
                        "conversation_good",
                    )
                    self.assertEqual(len(self.store.conversations()), 1)

    def test_metadata_validator_skips_missing_required_fields(self):
        self._candidate("conversation_good.json")
        missing = (
            "conversation_id", "name", "parent_conversation_id",
            "origin_checkpoint_id", "created_at_utc",
            "updated_at_utc", "origin_turn_count",
        )
        for index, field in enumerate(missing):
            with self.subTest(field=field):
                candidate = self._candidate(
                    f"conversation_missing_{index}.json"
                )
                payload = self._saved(candidate)
                payload["sessions"][CONVERSATION_SESSION_KEY][
                    "resume_state"
                ].pop(field)
                candidate.write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual(
                    self.store.ensure().conversation_id,
                    "conversation_good",
                )
                self.assertEqual(len(self.store.conversations()), 1)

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

    def test_duplicate_json_is_rejected_before_metadata_update(self):
        item = self.store.create()
        path = self.store.state_path(item)
        original = path.read_text(encoding="utf-8")
        text = original.replace('"origin_turn_count": null',
                                '"origin_turn_count": 3, '
                                '"origin_turn_count": null')
        self.assertNotEqual(text, original)
        path.write_text(text, encoding="utf-8")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Repeated keys"):
            self.store.touch(item.conversation_id)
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

    def test_read_valid_json_object(self):
        path = self.base / "simple.json"
        path.write_text('{"hello": "world"}', encoding="utf-8")
        self.assertEqual(module._read_json(path), {"hello": "world"})

    def test_read_missing_invalid_json_and_non_object(self):
        for text in ("{", "[]", "null", '"text"'):
            with self.subTest(text=text):
                path = self.base / "bad.json"
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid"):
                    module._read_json(path)
        with self.assertRaisesRegex(ValueError, "invalid"):
            module._read_json(self.base / "missing.json")

    def test_write_json_creates_parent_and_formatted_unicode(self):
        path = self.base / "subfolder" / "nested.json"
        data = {"title": "Göteborg", "saved": [1, 2]}
        module._write_json(path, data)
        self.assertEqual(self._saved(path), data)
        self.assertIn(
            '  "title": "Göteborg"', path.read_text(encoding="utf-8")
        )
        self.assertTrue(path.read_text(encoding="utf-8").endswith("\n"))
        self.assertFalse((path.parent / "nested.json.tmp").exists())

    def test_write_json_replaces_existing_data(self):
        path = self.base / "saved.json"
        module._write_json(path, {"version": 1})
        module._write_json(path, {"version": 2})
        self.assertEqual(self._saved(path), {"version": 2})

    def test_write_json_rejects_unserializable_data(self):
        path = self.base / "saved.json"
        with self.assertRaises(TypeError):
            module._write_json(path, {"bad": object()})
        self.assertFalse(path.exists())

    def test_write_json_serialization_failure_preserves_existing_file(self):
        """A serialization error must not leave a partial replacement."""
        path = self.base / "saved.json"
        module._write_json(path, {"version": 1})
        before = path.read_bytes()
        with self.assertRaises(TypeError):
            module._write_json(path, {"value": object()})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(
            list(self.base.glob(f".{path.name}.*.tmp")), []
        )

    def test_write_json_replace_failure_cleans_temporary_file(self):
        """A failed replacement preserves the old JSON and removes debris."""
        path = self.base / "saved.json"
        module._write_json(path, {"version": 1})
        before = path.read_bytes()
        with patch.object(module.Path, "replace", side_effect=OSError("deny")):
            with self.assertRaisesRegex(OSError, "deny"):
                module._write_json(path, {"version": 2})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(
            list(self.base.glob(f".{path.name}.*.tmp")), []
        )

    def test_invalid_utf8_is_rejected_during_decoding(self):
        """Binary content must not be treated as a valid JSON record."""
        path = self.base / "invalid.json"
        path.write_bytes(b"\xff\xfe")
        with self.assertRaises(UnicodeDecodeError):
            module._read_json(path)


if __name__ == "__main__":
    unittest.main()
