"""Test changes of a saved conversation and who may write them.

Cover renaming and the time of the last change, damaged files, and writes
through a trace that owns the file.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from kilin import conversations as module
from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY, conversation_state,
)

from tests.kilin._conversation_store_support import (
    ConversationStoreFixture, _identified,
)
from tests.kilin._conversation_support import checkpoint_state


class TestStoreMetadata(ConversationStoreFixture):
    """Check rename, touch, state preservation, and failure boundaries."""

    def test_rename_collapses_whitespace_and_persists(self):
        item = self.store.create()
        with patch("kilin.conversations._utc_timestamp",
                   return_value="2026-10-12T12:00:00.000Z"):
            renamed = self.store.rename(
                item.conversation_id, "  New \n\t conversation  "
            )
        self.assertEqual(renamed.name, "New conversation")
        self.assertEqual(renamed.updated_at_utc,
                         "2026-10-12T12:00:00.000Z")
        self.assertEqual(item.name, "Conversation 1")
        self.assertEqual(renamed.created_at_utc, item.created_at_utc)
        self.assertEqual(self.store.active(), renamed)
        self.assertEqual(self._state(renamed)["name"], "New conversation")

    def test_rename_preserves_saved_conversation_state(self):
        item = self.store.create()
        turns = _identified([{"question": "keep"}])
        self._persist(item, checkpoint_state("unchanged", turns))
        self.store.rename(item.conversation_id, "Updated")
        self.assertEqual(self._state(item)["turns"], turns)
        self.assertEqual(self._state(item)["checkpoint_id"], "unchanged")

    def test_rename_rejects_grouped_legacy_field_without_rewriting(self):
        item = self.store.create()
        path = self.store.state_path(item)
        payload = self._saved(path)
        session = payload["sessions"][CONVERSATION_SESSION_KEY]
        session["conversation"] = session.pop("resume_state")
        session["turns"] = {"turn_0001": {"title": "Saved event"}}
        path.write_text(json.dumps(payload), encoding="utf-8")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.store.rename(item.conversation_id, "New name")
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.store.active(), item)

    def test_touch_rejects_noncanonical_session_without_rewriting(self):
        item = self.store.create()
        path = self.store.state_path(item)
        payload = self._saved(path)
        session = payload["sessions"].pop(CONVERSATION_SESSION_KEY)
        payload["sessions"]["prior_conversation"] = session
        path.write_text(json.dumps(payload), encoding="utf-8")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.store.touch(item.conversation_id)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.store.active(), item)

    def test_rename_name_limits(self):
        item = self.store.create()
        accepted = self.store.rename(item.conversation_id, "x" * 80)
        self.assertEqual(len(accepted.name), 80)
        for invalid in ("", "   ", "\n\t", "a" * 81):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "name"):
                    self.store.rename(item.conversation_id, invalid)
                self.assertEqual(self.store.active(), accepted)
        self.assertEqual(self._state(item)["name"], "x" * 80)

    def test_rename_stringifies_non_string_names(self):
        item = self.store.create()
        renamed = self.store.rename(item.conversation_id, 321)
        self.assertEqual(renamed.name, "321")

    def test_touch_updates_metadata_and_preserves_other_fields(self):
        item = self.store.create()
        turns = _identified([{"question": "Keep this turn"}])
        self._persist(item, checkpoint_state("one", turns))
        with patch("kilin.conversations._utc_timestamp",
                   return_value="2026-10-12T15:00:00.000Z"):
            touched = self.store.touch(item.conversation_id)
        self.assertEqual(touched.name, item.name)
        self.assertEqual(touched.created_at_utc, item.created_at_utc)
        self.assertEqual(touched.updated_at_utc,
                         "2026-10-12T15:00:00.000Z")
        self.assertEqual(self._state(touched)["turns"], turns)
        self.assertEqual(self._state(touched)["checkpoint_id"], "one")
        self.assertEqual(self.store.active(), touched)

    def test_touch_nonactive_record_leaves_selection(self):
        first = self.store.create()
        second = self.store.create()
        self.store.touch(first.conversation_id)
        self.assertEqual(self.store.active(), second)

    def test_touch_and_rename_unknown_ids_fail_without_file_creation(self):
        item = self.store.create()
        before = set(self.store.root.iterdir())
        for action in (
            lambda: self.store.rename("unknown", "Okay"),
            lambda: self.store.touch("unknown"),
        ):
            with self.assertRaisesRegex(ValueError, "not found"):
                action()
        self.assertEqual(self.store.active(), item)
        self.assertEqual(set(self.store.root.iterdir()), before)

    def test_touch_rejects_corrupted_json_without_changing_registry(self):
        item = self.store.create()
        path = self.store.state_path(item)
        path.write_text("not json", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.store.touch(item.conversation_id)
        self.assertEqual(self.store.active(), item)
        self.assertEqual(path.read_text(encoding="utf-8"), "not json")

    def test_touch_rejects_invalid_state_container(self):
        item = self.store.create()
        path = self.store.state_path(item)
        path.write_text(json.dumps({"sessions": []}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.store.touch(item.conversation_id)
        self.assertEqual(self.store.active(), item)

    def test_touch_rejects_conflicting_canonical_slot_without_writing(self):
        item = self.store.create()
        path = self.store.state_path(item)
        payload = self._saved(path)
        payload["sessions"][CONVERSATION_SESSION_KEY] = {
            "category": "runtime", "important": "keep",
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        before = path.read_bytes()

        with self.assertRaisesRegex(ValueError, "reserved session"):
            self.store.touch(item.conversation_id)

        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.store.active(), item)

    def test_rename_rejects_top_level_legacy_without_rewriting(self):
        item = self.store.create()
        path = self.store.state_path(item)
        path.write_text(json.dumps({
            "conversation": self._state(item),
        }), encoding="utf-8")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.store.rename(item.conversation_id, "Other")
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.store.active(), item)

    def test_touch_and_rename_persist_across_new_store(self):
        item = self.store.create()
        renamed = self.store.rename(item.conversation_id, "Reopened")
        self.store.touch(renamed.conversation_id)
        reopened = module.ConversationStore(self.project)
        selected = reopened.ensure()
        self.assertEqual(selected.name, "Reopened")
        self.assertEqual(selected.conversation_id, item.conversation_id)


class TestStoreFileOwnership(ConversationStoreFixture):
    """Require ownership for store metadata writes, branching and archival."""

    def test_mutations_refuse_a_competing_logger(self) -> None:
        """Keep file bytes and store registry unchanged on contention."""

        from kilin.conversation_ownership import ConversationLockedError
        from kilin.trace_logging import TraceConfig, TraceLogger

        item = self.store.create()
        path = self.store.state_path(item)
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=path),
            default_directory=self.store.root,
        )
        self.addCleanup(logger.close)
        before = path.read_bytes()
        actions = (
            lambda: self.store.rename(item.conversation_id, "new"),
            lambda: self.store.touch(item.conversation_id),
            lambda: self.store.archive(item.conversation_id),
            lambda: self.store.create(branch_from=item.conversation_id),
        )
        for action in actions:
            with self.subTest(action=action):
                with self.assertRaises(ConversationLockedError):
                    action()
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(self.store.active(), item)

    def test_coordinated_metadata_write_is_the_only_file_write(
        self,
    ) -> None:
        """Keep the trace snapshot current without a store replacement."""

        from kilin.trace_logging import TraceConfig, TraceLogger

        item = self.store.create()
        path = self.store.state_path(item)
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=path),
            default_directory=self.store.root,
        )
        self.addCleanup(logger.close)
        with patch.object(
            module, "_write_json", side_effect=AssertionError("store wrote")
        ):
            renamed = self.store.rename(
                item.conversation_id,
                "Updated title",
                ownership=logger._file_lock,
                state_writer=logger.update_conversation,
            )
        self.assertEqual(self.store.active().name, "Updated title")
        self.assertEqual(renamed.name, "Updated title")
        logger.emit("later.event", component="test")
        self.assertEqual(
            conversation_state(self._saved(path))["name"], "Updated title"
        )

    def test_failed_coordinated_write_leaves_registry_and_trace_intact(
        self,
    ) -> None:
        """Do not commit metadata when its active trace write fails."""

        from kilin.trace_logging import TraceConfig, TraceLogger

        item = self.store.create()
        path = self.store.state_path(item)
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=path),
            default_directory=self.store.root,
        )
        self.addCleanup(logger.close)
        before = path.read_bytes()
        with patch.object(
            logger,
            "_write_readable_trace",
            side_effect=OSError("disk full"),
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.store.rename(
                    item.conversation_id,
                    "Unsaved title",
                    ownership=logger._file_lock,
                    state_writer=logger.update_conversation,
                )
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.store.active(), item)
        logger.emit("later.event", component="test")
        self.assertEqual(
            conversation_state(self._saved(path))["name"], item.name
        )

    def test_coordinated_writer_requires_borrowed_ownership(self) -> None:
        """Reject a writer callback when no file owner is supplied."""

        item = self.store.create()
        path = self.store.state_path(item)
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "requires held ownership"):
            self.store.touch(
                item.conversation_id,
                state_writer=lambda metadata: None,
            )
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.store.active(), item)

    def test_borrowed_logger_owner_supports_gui_style_mutations(
        self,
    ) -> None:
        """Allow metadata updates and archival under an existing file lock."""

        from kilin.trace_logging import TraceConfig, TraceLogger

        item = self.store.create()
        path = self.store.state_path(item)
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=path),
            default_directory=self.store.root,
        )
        self.addCleanup(logger.close)
        ownership = logger._file_lock
        renamed = self.store.rename(
            item.conversation_id,
            "Revised",
            ownership=ownership,
            state_writer=logger.update_conversation,
        )
        touched = self.store.touch(
            item.conversation_id,
            ownership=ownership,
            state_writer=logger.update_conversation,
        )
        self.assertEqual(renamed.name, "Revised")
        self.assertEqual(touched.name, "Revised")
        logger.emit("metadata.updated", component="test")
        self.assertEqual(
            conversation_state(self._saved(path))["name"], "Revised"
        )
        branch = self.store.create(
            branch_from=item.conversation_id, ownership=ownership
        )
        self.assertEqual(
            branch.parent_conversation_id, item.conversation_id
        )
        active, archive = self.store.archive(
            item.conversation_id, ownership=ownership
        )
        self.assertTrue(archive.is_file())
        self.assertEqual(active, branch)
        logger.close(emit_event=False)
        self.assertTrue(archive.exists())


if __name__ == "__main__":
    unittest.main()
