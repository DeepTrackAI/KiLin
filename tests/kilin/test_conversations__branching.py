"""Test branches of conversations and the numbers of all conversations.

A branch copies turns, not diagnostics. A number is given once, whatever
happens to the files later.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import asdict
import json
import unittest
from unittest.mock import patch

from kilin import conversations as module
from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY, conversation_state, validate_conversation_state,
)

from tests.kilin._conversation_store_support import (
    ConversationStoreFixture, _identified,
)
from tests.kilin._conversation_support import checkpoint_state, resumable_state


class TestStoreBranching(ConversationStoreFixture):
    """Verify provenance, isolation, and format compatibility of branches."""

    def test_branch_copies_resume_state_but_not_trace_operations(self):
        parent = self.store.create()
        turns = _identified([{"question": "Original", "answer": "Yes"}])
        turns[0]["parameters"] = {"profile": {"kind": "literature"}}
        self._persist(parent, checkpoint_state(
            "checkpoint-123", turns, system_prompt="Do science",
            parent_checkpoint_id="before",
        ))
        payload = self._saved(self.store.state_path(parent))
        session = payload["sessions"][CONVERSATION_SESSION_KEY]
        session["turns"] = {"turn_0001": {"title": "Parent event"}}
        session["operations"] = {"01_action": {"name": "Parent action"}}
        self.store.state_path(parent).write_text(
            json.dumps(payload), encoding="utf-8"
        )
        branch = self.store.create(branch_from=parent.conversation_id)
        self.assertEqual(branch.parent_conversation_id,
                         parent.conversation_id)
        self.assertEqual(branch.origin_checkpoint_id, "checkpoint-123")
        self.assertEqual(branch.name, f"Branch: {parent.name}")
        self.assertEqual(self.store.active(), branch)
        saved = self._state(branch)
        self.assertEqual(saved["turns"], turns)
        self.assertEqual(saved["system_prompt"], "Do science")
        self.assertEqual(saved["checkpoint_id"], "checkpoint-123")
        self.assertEqual(saved["turns"][0]["parameters"]["profile"],
                         {"kind": "literature"})
        self.assertEqual(saved["conversation_id"], branch.conversation_id)
        branched = self._saved(self.store.state_path(branch))
        group = branched["sessions"][CONVERSATION_SESSION_KEY]
        self.assertEqual(group["turns"], {})
        self.assertEqual(group["operations"], {})
        self.assertEqual(self._state(parent)["name"], parent.name)
        saved["turns"][0]["question"] = "Changed in memory"
        self.assertEqual(self._state(parent)["turns"][0]["question"],
                         "Original")

    def test_branch_preserves_core_timeline_on_selected_turns(self):
        """Keep timing with the copied answer rather than a GUI sidecar."""
        parent = self.store.create()
        activity = {
            "elapsed_ms": 50,
            "steps": [{
                "phase": "generating", "label": "Generating answer", "ms": 50,
            }],
        }
        turns = _identified([
            {"question": "Q1", "answer": "A1", "timeline": activity},
            {"question": "Q2", "answer": "A2", "timeline": activity},
        ])
        self._persist(parent, resumable_state(turns))
        branch = self.store.create(
            branch_from=parent.conversation_id, turn_count=1
        )
        branched = self._state(branch)["turns"]
        self.assertEqual(branched, turns[:1])
        branched[0]["timeline"]["steps"][0]["ms"] = 0
        self.assertEqual(
            self._state(parent)["turns"][0]["timeline"]["steps"][0]["ms"],
            50,
        )

    def test_branch_does_not_copy_parent_identity_or_metadata(self):
        parent = self.store.create()
        self._persist(parent, checkpoint_state(
            "one", index_fingerprint="retained-index",
        ))
        branched = self.store.create(branch_from=parent.conversation_id)
        state = self._state(branched)
        self.assertEqual(state["checkpoint"]["index_fingerprint"],
                         "retained-index")
        for key, value in asdict(branched).items():
            self.assertEqual(state[key], value)
        self.assertEqual(self._state(parent)["conversation_id"],
                         parent.conversation_id)

    def test_branch_from_imported_conversation_uses_canonical_state(self):
        turns = _identified([{"question": "Imported"}])
        source = self._candidate(
            "conversation_external.json",
            **checkpoint_state("source-checkpoint", turns),
        )
        self.store.ensure()
        branch = self.store.create(branch_from="conversation_external")
        payload = self._saved(self.store.state_path(branch))
        self.assertNotIn("conversation", payload)
        self.assertIn(CONVERSATION_SESSION_KEY, payload["sessions"])
        self.assertEqual(branch.origin_checkpoint_id, "source-checkpoint")
        self.assertEqual(self._state(branch)["turns"], turns)
        self.assertTrue(source.is_file())

    def test_multiple_branches_increment_names(self):
        parent = self.store.create()
        names = [
            self.store.create(branch_from=parent.conversation_id).name
            for _ in range(3)
        ]
        self.assertEqual(names, [
            f"Branch: {parent.name}",
            f"Branch 2: {parent.name}",
            f"Branch 3: {parent.name}",
        ])

    def test_branch_of_a_branch_is_named_after_the_original(self):
        parent = self.store.create()
        first = self.store.create(branch_from=parent.conversation_id)
        second = self.store.create(branch_from=first.conversation_id)
        third = self.store.create(branch_from=second.conversation_id)
        self.assertEqual(second.name, f"Branch 2: {parent.name}")
        self.assertEqual(third.name, f"Branch 3: {parent.name}")

    def test_long_branch_names_fit_the_name_limit(self):
        parent = self.store.create()
        self.store.rename(parent.conversation_id, "x" * 80)
        first = self.store.create(branch_from=parent.conversation_id)
        second = self.store.create(branch_from=parent.conversation_id)
        self.assertEqual(first.name, "Branch: " + "x" * 72)
        self.assertEqual(second.name, "Branch 2: " + "x" * 70)

    def test_branches_reject_invalid_checkpoint_without_mutation(self):
        parent = self.store.create()
        for value in (None, 23, "", [], {}):
            with self.subTest(value=value):
                invalid = checkpoint_state()
                invalid["checkpoint_id"] = value
                self._persist(parent, invalid)
                path = self.store.state_path(parent)
                before = path.read_bytes()
                paths = set(self.store.root.iterdir())
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    self.store.create(branch_from=parent.conversation_id)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(set(self.store.root.iterdir()), paths)
                self.assertEqual(self.store.active(), parent)

    def test_branch_unknown_parent_does_not_create_file(self):
        before = list(self.store.root.glob("*.json")) if (
            self.store.root.is_dir()
        ) else []
        with self.assertRaisesRegex(ValueError, "not found"):
            self.store.create(branch_from="unknown")
        self.assertEqual(list(self.store.root.glob("*.json")) if (
            self.store.root.is_dir()
        ) else [], before)

    def test_malformed_parent_prevents_branch_and_keeps_active(self):
        parent = self.store.create()
        self.store.state_path(parent).write_text("{", encoding="utf-8")
        before = set(self.store.root.iterdir())
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.store.create(branch_from=parent.conversation_id)
        self.assertEqual(set(self.store.root.iterdir()), before)
        self.assertEqual(self.store.active(), parent)

    def test_branch_refuses_saved_turn_without_uuid(self):
        """Unsupported previous turn formats are never silently upgraded."""

        parent = self.store.create()
        self._persist(parent, resumable_state(
            [{"question": "no identity"}],
        ))
        before = self.store.state_path(parent).read_bytes()
        paths = set(self.store.root.iterdir())
        with self.assertRaisesRegex(ValueError, "UUID4"):
            self.store.create(branch_from=parent.conversation_id)
        self.assertEqual(self.store.state_path(parent).read_bytes(), before)
        self.assertEqual(set(self.store.root.iterdir()), paths)

    def test_branch_parent_with_missing_checkpoint_is_valid(self):
        parent = self.store.create()
        turns = _identified([{"question": "Q"}])
        self._persist(parent, resumable_state(turns))
        branch = self.store.create(branch_from=parent.conversation_id)
        self.assertIsNone(branch.origin_checkpoint_id)
        self.assertEqual(self._state(branch)["turns"], turns)

    def test_branch_keeps_only_the_first_turns(self):
        parent = self.store.create()
        turns = _identified([
            {"question": f"Q{index}"} for index in range(1, 4)
        ])
        self._persist(parent, checkpoint_state(
            "checkpoint-3", turns, system_prompt="Do science",
        ))
        branch = self.store.create(
            branch_from=parent.conversation_id, turn_count=2
        )
        self.assertEqual(branch.origin_checkpoint_id, "checkpoint-3")
        self.assertEqual(branch.origin_turn_count, 2)
        saved = self._state(branch)
        self.assertEqual(saved["turns"], turns[:2])
        self.assertEqual(saved["system_prompt"], "Do science")
        self.assertEqual(saved["origin_turn_count"], 2)
        # The parent's checkpoint covers all three turns, not these two.
        self.assertNotIn("checkpoint_id", saved)
        self.assertNotIn("checkpoint", saved)
        self.assertEqual(self._state(parent)["turns"], turns)
        reopened = module.ConversationStore(self.store.project_directory)
        reopened.ensure()
        self.assertEqual(
            reopened.select(branch.conversation_id).origin_turn_count, 2
        )

    def test_branch_turn_count_from_none_to_all_turns(self):
        parent = self.store.create()
        turns = _identified([{"question": "Q1"}, {"question": "Q2"}])
        self._persist(parent, checkpoint_state("two", turns))
        for turn_count, kept in ((0, []), (2, turns), (None, turns)):
            with self.subTest(turn_count=turn_count):
                branch = self.store.create(
                    branch_from=parent.conversation_id,
                    turn_count=turn_count,
                )
                self.assertEqual(branch.origin_turn_count, len(kept))
                self.assertEqual(self._state(branch)["turns"], kept)
        # Keeping every turn keeps the parent's checkpoint, as before.
        self.assertEqual(self._state(branch)["checkpoint_id"], "two")

    def test_branch_turn_count_outside_saved_turns_creates_nothing(self):
        parent = self.store.create()
        self._persist(parent, resumable_state(
            _identified([{"question": "Q1"}, {"question": "Q2"}]),
        ))
        before = set(self.store.root.iterdir())
        for value in (-1, 3, True, 1.5, "1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "turn_count"):
                    self.store.create(
                        branch_from=parent.conversation_id,
                        turn_count=value,
                    )
                self.assertEqual(set(self.store.root.iterdir()), before)
                self.assertEqual(self.store.active(), parent)

    def test_only_a_branch_can_keep_a_number_of_turns(self):
        self.store.create()
        before = set(self.store.root.iterdir())
        with self.assertRaisesRegex(ValueError, "Only a branch"):
            self.store.create(turn_count=1)
        self.assertEqual(set(self.store.root.iterdir()), before)

    def test_records_missing_branch_points_are_rejected(self):
        path = self._candidate(
            "conversation_older.json", parent_conversation_id="parent_01"
        )
        payload = self._saved(path)
        conversation_state(payload).pop("origin_turn_count")
        path.write_text(json.dumps(payload), encoding="utf-8")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.store.ensure()
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.store.conversations(), [])
        self.assertIn(path, self.store.discovery_errors())
        self.assertIsNone(self.store.create().origin_turn_count)


class TestStoreNumbers(ConversationStoreFixture):
    """Number chats once, whatever happens to their files later."""

    def test_new_chats_and_branches_are_numbered_in_order(self) -> None:
        first = self.store.ensure()
        second = self.store.create()
        branch = self.store.create(branch_from=first.conversation_id)
        self.assertEqual([first.number, second.number, branch.number],
                         [1, 2, 3])
        self.assertEqual(self._state(branch)["number"], 3)
        self.assertEqual(self._state(first)["number"], 1)

    def test_chats_of_other_sessions_count_too(self) -> None:
        """A store that did not look for chats knows only its own ones."""

        first = self.store.ensure()
        other = module.ConversationStore(self.project)
        second = other.create()
        third = self.store.create()
        self.assertEqual(
            [(item.name, item.number) for item in (first, second, third)],
            [(f"Conversation {n}", n) for n in (1, 2, 3)])
        other.ensure()
        branches = [store.create(branch_from=first.conversation_id)
                    for store in (self.store, other)]
        self.assertEqual(
            [(item.name, item.number) for item in branches],
            [("Branch: Conversation 1", 4), ("Branch 2: Conversation 1", 5)])
        # Looking at their names and numbers does not register the others.
        self.assertEqual(
            {item.number for item in self.store.conversations()}, {1, 3, 4})

    def test_only_unknown_files_are_read_for_a_new_chat(self) -> None:
        first = self.store.ensure()
        unknown = self._candidate("conversation_other.json", number=7)
        self._candidate("conversation_bad.json", number=0)
        with patch.object(module, "_read_json",
                          wraps=module._read_json) as read, \
                self.assertNoLogs("kilin.conversations"):
            new = self.store.create()
        self.assertEqual(
            {call.args[0].name for call in read.call_args_list},
            {unknown.name, "conversation_bad.json"})
        self.assertEqual((new.name, new.number), ("Conversation 3", 8))
        self.assertEqual(
            {item.number for item in self.store.conversations()},
            {first.number, 8})

    def test_other_changes_keep_the_number(self) -> None:
        self.store.ensure()
        item = self.store.create()
        self.assertEqual(
            self.store.rename(item.conversation_id, "New name").number, 2,
        )
        self.assertEqual(self.store.touch(item.conversation_id).number, 2)
        self.assertEqual(self._state(item)["number"], 2)

    def test_number_does_not_depend_on_file_names_or_times(self) -> None:
        """Rename the files and turn their times around, then go on."""

        items = [self.store.ensure(), self.store.create(),
                 self.store.create()]
        for year, item in zip((2030, 2020, 2010), items):
            path = self.store.state_path(item)
            data = self._saved(path)
            conversation_state(data).update(
                created_at_utc=f"{year}-01-01T00:00:00.000Z",
                updated_at_utc=f"{year}-01-01T00:00:00.000Z",
            )
            path.unlink()
            path.with_name(f"conversation_{year}.json").write_text(
                json.dumps(data), encoding="utf-8",
            )
        store = module.ConversationStore(self.project)
        store.ensure()
        self.assertEqual(
            {item.conversation_id: item.number
             for item in store.conversations()},
            {item.conversation_id: n for n, item in enumerate(items, 1)},
        )
        self.assertEqual(store.create().number, 4)

    def test_number_of_a_deleted_chat_is_not_given_again(self) -> None:
        self.store.ensure()
        last = self.store.create()
        self.store.archive(last.conversation_id)
        self.assertEqual(self.store.create().number, 3)
        # The same in a new session, which has to look for deleted chats.
        self.store.archive(self.store.active().conversation_id)
        store = module.ConversationStore(self.project)
        store.ensure()
        self.assertEqual(store.create().number, 4)

    def test_replacement_of_the_last_deleted_chat_is_new(self) -> None:
        only = self.store.ensure()
        replacement, _ = self.store.archive(only.conversation_id)
        self.assertEqual(replacement.number, 2)

    def test_unreadable_deleted_file_does_not_prevent_a_chat(self) -> None:
        self.store.ensure()
        deleted = self.store.root / ".deleted"
        deleted.mkdir()
        (deleted / "conversation_bad.json").write_text("{", encoding="utf-8")
        (deleted / "conversation_list.json").write_text(
            "[]", encoding="utf-8"
        )
        # The store above has looked into the empty folder already.
        store = module.ConversationStore(self.project)
        store.ensure()
        self.assertEqual(store.create().number, 2)

    def test_chats_from_before_numbers_stay_without_one(self) -> None:
        self._candidate("conversation_old.json")
        old = self.store.ensure()
        self.assertIsNone(old.number)
        self.assertNotIn("number", self._state(old))
        self.assertEqual(self.store.create().number, 1)
        renamed = self.store.rename(old.conversation_id, "Old chat")
        self.assertIsNone(renamed.number)
        self.assertIsNone(
            module.ConversationStore(self.project).ensure().number
        )

    def test_invalid_numbers_are_rejected(self) -> None:
        for number in (0, -1, 1.0, True, "1"):
            with self.subTest(number=number):
                self._candidate("conversation_bad.json", number=number)
                store = module.ConversationStore(self.project)
                with self.assertLogs("kilin.conversations", "WARNING"):
                    with self.assertRaisesRegex(ValueError, "invalid"):
                        store.ensure()
                self.assertIn("number is invalid", str(
                    list(store.discovery_errors().values())
                ))

    def test_number_belongs_to_a_registered_chat(self) -> None:
        with self.assertRaisesRegex(ValueError, "metadata is incomplete"):
            validate_conversation_state({"number": 1})


if __name__ == "__main__":
    unittest.main()
