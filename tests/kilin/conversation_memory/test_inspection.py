"""Verify model-free project memory inventory and explicit exclusions.

Tests use active saved checkpoints without opening a GUI or loading models.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import unittest

from kilin.conversation_format import conversation_state
from kilin.conversation_memory.feedback import (
    FeedbackConflictError, FeedbackStore,
)
from kilin.conversation_memory.inspection import (
    inspect_memory_messages,
    read_memory_summaries,
)
from kilin.conversations import ConversationStore
from kilin.project_type import project_type
from kilin.regeneration import REPLACES_FIELD
from tests.kilin._conversation_support import save_turns
from tests.kilin._rag_support import _turn


class TestMemoryInspection(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.store = ConversationStore(self.root)
        self.conversation = self.store.create()
        self.turn = _turn(
            "Did we discuss optical tweezers?",
            "We considered an experiment, without deciding.",
            parameters={"intent": "writing"},
        )
        save_turns(self.store, self.conversation, [self.turn])
        self.config = project_type("writing")
        self.feedback = FeedbackStore(self.root)

    def _inspect(self, **kwargs):
        return inspect_memory_messages(self.root, self.config, **kwargs)

    def _summary_references(self, *, number=1, uuid=None):
        """Build the exact saved memory origin references for a test turn."""

        identity = uuid or self.turn.conversation_turn_uuid
        return [{
            "turn_uuid": identity, "role": role,
            "origins": [{
                "conversation_id": self.conversation.conversation_id,
                "turn_number": number,
            }],
        } for role in ("user", "assistant")]

    def _diagnostic_turn(self, summary, identifier=None):
        """Construct a grouped summary and its canonical commit event."""

        return {"stages": {
            "01_question": {"operations": {
                "02_conversation_turn_representation": {
                    "details": {"summary": summary},
                },
            }},
            "05_generation": {"operations": {
                "01_state_checkpoint_committed": {
                    "event": {
                        "event_type": "state.checkpoint.committed",
                        "status": "completed",
                    },
                    "details": {
                        "immutable_state_saved": True,
                        "conversation_turn_uuid": identifier,
                    },
                },
            }},
        }}

    def test_replaced_answers_are_not_listed(self):
        """There is nothing to include or exclude about them."""

        new = _turn(self.turn.question, "Another answer.", parameters={
            "intent": "writing",
            REPLACES_FIELD: self.turn.conversation_turn_uuid})
        branch = self.store.create(
            branch_from=self.conversation.conversation_id)
        save_turns(self.store, self.conversation, [self.turn, new])

        def listed():
            return {(item["conversation_id"], item["turn_number"],
                     item["turn_uuid"]) for item in self._inspect().messages}

        here = (self.conversation.conversation_id, 2,
                new.conversation_turn_uuid)
        self.assertEqual(listed(), {here, (
            branch.conversation_id, 1, self.turn.conversation_turn_uuid)})
        self.store.archive(branch.conversation_id)
        self.assertEqual(listed(), {here})
        self.assertEqual(self._inspect().total, 2)

    def test_dynamic_trace_summary_is_complete_and_refreshes(self):
        """Use an edited full trace summary without rewriting the file."""

        path = self.store.state_path(self.conversation)
        payload = json.loads(path.read_text(encoding="utf-8"))
        summary = "Scientific interpretation: " + "foldons " * 80
        turn = conversation_state(payload)["turns"][0]
        turn["parameters"]["representation"] = {
            "summary": summary[:200], "turn_id": 1,
        }
        payload["sessions"]["05_conversations"]["turns"] = {
            "turn_0001": self._diagnostic_turn(
                summary, self.turn.conversation_turn_uuid,
            ),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        references = self._summary_references()
        before = path.read_bytes()
        found = read_memory_summaries(self.store, references)
        self.assertEqual(found[0]["text"], self.turn.question)
        self.assertEqual(found[1]["text"], summary)
        self.assertEqual(path.read_bytes(), before)

        amended = "Updated answer summary: " + "new fact " * 50
        payload["sessions"]["05_conversations"]["turns"][
            "turn_0001"
        ]["stages"]["01_question"]["operations"][
            "02_conversation_turn_representation"
        ]["details"]["summary"] = amended
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(
            read_memory_summaries(self.store, references)[1]["text"],
            amended,
        )

        # An explicitly cleared summary must not resurrect an older copy.
        payload["sessions"]["05_conversations"]["turns"][
            "turn_0001"
        ]["stages"]["01_question"]["operations"][
            "02_conversation_turn_representation"
        ]["details"]["summary"] = ""
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(
            [item["role"] for item in read_memory_summaries(
                self.store, references
            )], ["user"],
        )

    def test_summary_fallback_branch_and_identity_validation(self):
        """Use compact summaries only when a trace operation is absent."""

        path = self.store.state_path(self.conversation)
        payload = json.loads(path.read_text(encoding="utf-8"))
        conversation_state(payload)["turns"][0]["parameters"][
            "representation"
        ] = {"summary": "Older stored summary"}
        path.write_text(json.dumps(payload), encoding="utf-8")
        inherited = self.store.create(
            branch_from=self.conversation.conversation_id, turn_count=1
        )
        references = self._summary_references()
        references[1]["origins"] = [{
            "conversation_id": inherited.conversation_id,
            "turn_number": 1,
        }]
        self.assertEqual(
            read_memory_summaries(self.store, references)[1]["text"],
            "Older stored summary",
        )
        self.assertEqual(read_memory_summaries(
            self.store, self._summary_references(uuid=uuid4().hex)
        ), [])
        self.assertEqual(read_memory_summaries(
            self.store, self._summary_references(number=2)
        ), [])
        self.assertEqual(read_memory_summaries(self.store, []), [])
        references = self._summary_references()[:1]
        references[0]["origins"].insert(0, {
            "conversation_id": "conversation_deleted", "turn_number": 1,
        })
        self.assertEqual(read_memory_summaries(self.store, references), [{
            "turn_uuid": self.turn.conversation_turn_uuid, "role": "user",
            "text": self.turn.question,
        }])
        [valid, _] = self._summary_references()
        [origin] = valid["origins"]
        for malformed in (
            "invalid", [valid] * 101, ["invalid"], [{"role": "assistant"}],
            [{**valid, "more": 1}], [{**valid, "turn_uuid": "1"}],
            [{**valid, "role": "system"}], [{**valid, "origins": {}}],
            [{**valid, "origins": [origin] * 21}],
            *([{**valid, "origins": [
                {**origin, "conversation_id": "../../foreign"}, wrong,
            ]}] for wrong in (
                "invalid", {**origin, "more": 1},
                {**origin, "conversation_id": ""},
                {**origin, "conversation_id": 1},
                {**origin, "turn_number": 0},
                {**origin, "turn_number": True},
            )),
        ):
            with self.subTest(malformed=malformed):
                with self.assertRaises(ValueError):
                    read_memory_summaries(self.store, malformed)
        self.assertEqual(len(read_memory_summaries(
            self.store, [{**valid, "origins": [origin] * 20}] * 100
        )), 100)

    def test_full_summary_at_different_diagnostic_ordinal(self):
        """Resolve the full summary by UUID, not by the saved position."""

        path = self.store.state_path(self.conversation)
        payload = json.loads(path.read_text(encoding="utf-8"))
        turn = conversation_state(payload)["turns"][0]
        full = "The complete diagnostic representation " * 20
        turn["parameters"]["representation"] = {"summary": full[:200]}
        payload["sessions"]["05_conversations"]["turns"] = {
            "turn_0001": self._diagnostic_turn("Unrelated", uuid4().hex),
            "turn_0007": self._diagnostic_turn(
                full, self.turn.conversation_turn_uuid,
            ),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        before = path.read_bytes()
        references = self._summary_references()
        self.assertEqual(read_memory_summaries(
            self.store, references,
        )[1]["text"], full)
        self.assertEqual(path.read_bytes(), before)

    def test_malformed_traces_and_missing_files_have_no_summary(self):
        path = self.store.state_path(self.conversation)
        payload = json.loads(path.read_text(encoding="utf-8"))
        parameters = conversation_state(payload)["turns"][0]["parameters"]
        key, session = next(iter(payload["sessions"].items()))
        turn = self._diagnostic_turn(
            "Trace summary", self.turn.conversation_turn_uuid)
        damaged = deepcopy(turn)
        damaged["stages"]["05_generation"]["operations"]["00"] = "damaged"
        damaged["stages"]["01_question"]["operations"][
            "03_conversation_turn_representation"] = "damaged"
        other = deepcopy(turn)
        other["stages"]["01_question"]["operations"] = {
            "02_other": {"details": {"summary": "Other"}}}
        unnamed = self._diagnostic_turn("Trace summary")
        for trace, saved, summary in (
            (turn, "Saved summary", ["Trace summary"]),
            (damaged, "Saved summary", ["Trace summary"]),
            (other, "Saved summary", ["Saved summary"]),
            (unnamed, "Saved summary", ["Saved summary"]),
            ("damaged", "Saved summary", ["Saved summary"]),
            ("damaged", "", []), ("damaged", 1, []),
        ):
            with self.subTest(trace=trace, saved=saved):
                parameters["representation"] = {"summary": saved}
                payload["sessions"] = {
                    key: {**session, "turns": {"turn_0001": trace}}}
                path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual([item["text"] for item in
                                  read_memory_summaries(
                                      self.store, self._summary_references())
                                  ], [self.turn.question, *summary])
        path.unlink()
        self.assertEqual(read_memory_summaries(
            self.store, self._summary_references()), [])

    def test_unassociated_trace_summary_uses_saved_representation(self):
        """Never infer a commit association from a diagnostic ordinal."""

        path = self.store.state_path(self.conversation)
        payload = json.loads(path.read_text(encoding="utf-8"))
        turn = conversation_state(payload)["turns"][0]
        turn["parameters"]["representation"] = {"summary": "Saved summary"}
        identifier = self.turn.conversation_turn_uuid
        diagnostic = self._diagnostic_turn("Unrelated summary", identifier)
        for reason in ("missing", "wrong_uuid", "uncommitted", "failed",
                       "wrong_event", "malformed"):
            with self.subTest(reason=reason):
                candidate = deepcopy(diagnostic)
                operations = candidate["stages"]["05_generation"][
                    "operations"
                ]
                event = operations["01_state_checkpoint_committed"]
                if reason == "missing":
                    operations.clear()
                elif reason == "wrong_uuid":
                    event["details"]["conversation_turn_uuid"] = uuid4().hex
                elif reason == "uncommitted":
                    event["details"]["immutable_state_saved"] = False
                elif reason == "failed":
                    event["event"]["status"] = "failed"
                elif reason == "wrong_event":
                    event["event"]["event_type"] = "state.checkpoint.failed"
                else:
                    event["details"] = None
                payload["sessions"]["05_conversations"]["turns"] = {
                    "turn_0001": candidate,
                }
                path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual(read_memory_summaries(
                    self.store, self._summary_references(),
                )[1]["text"], "Saved summary")

    def test_ambiguous_trace_commit_uses_saved_representation(self):
        """Do not pick between conflicting diagnostic associations."""

        path = self.store.state_path(self.conversation)
        payload = json.loads(path.read_text(encoding="utf-8"))
        turn = conversation_state(payload)["turns"][0]
        turn["parameters"]["representation"] = {"summary": "Saved summary"}
        identifier = self.turn.conversation_turn_uuid
        first = self._diagnostic_turn("First diagnostic summary", identifier)
        other = self._diagnostic_turn("Other diagnostic summary", identifier)
        for same_group in (False, True):
            with self.subTest(same_group=same_group):
                diagnostic = deepcopy(first)
                groups = {"turn_0001": diagnostic}
                if same_group:
                    diagnostic["stages"]["05_generation"]["operations"][
                        "02_state_checkpoint_committed"
                    ] = other["stages"]["05_generation"]["operations"][
                        "01_state_checkpoint_committed"
                    ]
                else:
                    groups["turn_0002"] = other
                payload["sessions"]["05_conversations"]["turns"] = groups
                path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual(read_memory_summaries(
                    self.store, self._summary_references(),
                )[1]["text"], "Saved summary")

    def test_inherited_summary_prefers_matching_parent_diagnostics(self):
        """A branch fallback does not hide an accessible full summary."""

        path = self.store.state_path(self.conversation)
        payload = json.loads(path.read_text(encoding="utf-8"))
        turn = conversation_state(payload)["turns"][0]
        full = "A complete scientific summary " * 20
        turn["parameters"]["representation"] = {"summary": full[:200]}
        payload["sessions"]["05_conversations"]["turns"] = {
            "turn_0001": self._diagnostic_turn(
                full, self.turn.conversation_turn_uuid,
            ),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        branch = self.store.create(
            branch_from=self.conversation.conversation_id, turn_count=1,
        )
        references = self._summary_references()
        references[1]["origins"].insert(0, {
            "conversation_id": branch.conversation_id, "turn_number": 1,
        })
        self.assertEqual(read_memory_summaries(
            self.store, references,
        )[1]["text"], full)

    def test_message_has_all_fields_that_the_app_shows(self):
        turn = replace(self.turn, question="Did we\n\ndiscuss  " + "x" * 200)
        save_turns(self.store, self.conversation, [turn])
        [message, _] = self._inspect().messages
        self.assertEqual(message, {
            "turn_uuid": turn.conversation_turn_uuid, "role": "user",
            "preview": "Did we discuss " + "x" * 165,
            "timestamp": turn.timestamp,
            "conversation_id": self.conversation.conversation_id,
            "conversation_name": self.conversation.name, "turn_number": 1,
            "status": "eligible", "saved": False, "reaction": "neutral",
            "excluded": False,
        })

    def test_inventory_includes_messages_not_indexed_by_policy(self):
        page = self._inspect()
        self.assertEqual(page.total, 2)
        self.assertEqual(len(page.messages), 2)
        statuses = {m["role"]: m["status"] for m in page.messages}
        self.assertEqual(statuses, {
            "user": "eligible", "assistant": "policy",
        })
        self.assertEqual(page.revision, self.feedback.load().revision)
        self.assertTrue(all(
            m["conversation_id"] == self.conversation.conversation_id
            for m in page.messages
        ))
        self.assertFalse((self.root / "indexes").exists())

    def test_explicit_exclusion_stays_inspectable(self):
        uuid = self.turn.conversation_turn_uuid
        selected = self.feedback.update(
            self.conversation.conversation_id, uuid, "user",
            saved=True, reaction="liked",
        )
        current = self.feedback.update(
            self.conversation.conversation_id, uuid, "user",
            saved=None, reaction=None, excluded=True,
            expected_revision=selected.revision,
        )
        page = self._inspect()
        entry = next(m for m in page.messages if m["role"] == "user")
        self.assertEqual(entry["status"], "excluded")
        self.assertTrue(entry["saved"])
        self.assertEqual(entry["reaction"], "liked")
        self.assertEqual(page.revision, current.revision)
        with self.assertRaises(FeedbackConflictError):
            self.feedback.update(
                self.conversation.conversation_id, uuid, "user",
                saved=None, reaction=None, excluded=False,
                expected_revision=selected.revision,
            )
        self.assertEqual(self._inspect().messages[0]["status"], "excluded")

    def test_dislike_and_project_policy_have_separate_statuses(self):
        uuid = self.turn.conversation_turn_uuid
        self.feedback.update(
            self.conversation.conversation_id, uuid, "assistant",
            saved=True, reaction="disliked",
        )
        self.config = replace(
            self.config,
            conversation_memory=replace(
                self.config.conversation_memory, enabled=False,
            ),
        )
        page = self._inspect()
        status = {m["role"]: m["status"] for m in page.messages}
        self.assertEqual(status["assistant"], "disliked")
        self.assertEqual(status["user"], "policy")

    def test_paginated_list_covers_all_messages(self):
        first = self._inspect(offset=0, limit=1)
        second = self._inspect(offset=1, limit=1)
        self.assertEqual(first.total, 2)
        self.assertEqual(second.total, 2)
        self.assertNotEqual(first.messages[0]["role"],
                            second.messages[0]["role"])
        self.assertEqual(self._inspect(offset=2, limit=200).messages, ())
        for args in ({"offset": -1}, {"offset": 1.2},
                     {"limit": 0}, {"limit": 201}, {"limit": True}):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    self._inspect(**args)

    def test_archived_origins_are_no_longer_listed(self):
        self.store.archive(self.conversation.conversation_id)
        self.assertEqual(self._inspect().total, 0)

    def test_branches_cannot_disagree_on_a_turn(self):
        branch = self.store.create(
            branch_from=self.conversation.conversation_id)
        self.assertEqual(self._inspect().total, 2)
        save_turns(self.store, branch, [
            replace(self.turn, answer="Another answer."),
        ])
        with self.assertRaisesRegex(ValueError, "Branches disagree"):
            self._inspect()

    def test_incomplete_answers_are_not_listed(self):
        save_turns(self.store, self.conversation, [replace(
            self.turn, parameters={
                **self.turn.parameters, "completion": {"status": "stopped"},
            },
        )])
        self.assertEqual([item["role"] for item in self._inspect().messages],
                         ["user"])

    def test_branch_occurrences_share_one_managed_message(self):
        self.store.create(
            branch_from=self.conversation.conversation_id,
            turn_count=1,
        )
        self.assertEqual(self._inspect().total, 2)


if __name__ == "__main__":
    unittest.main()
