"""Exercise strict conversation boundaries across RAG and trace ownership.

Use real persistence and locks with offline model doubles. Malformed state
must fail before diagnostic writes, inference initialization, or a committed
turn changes. Complete current lifecycle states remain independently usable.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import rag
from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY,
    conversation_state,
    new_conversation_session,
)
from kilin.conversation_ownership import ConversationFileLock
from kilin.project import initialize_project
from kilin.trace_logging import NullTraceLogger, TraceConfig, TraceLogger
from tests.kilin._conversation_support import (
    checkpoint_state,
    conversation_metadata,
    resumable_state,
    saved_turn,
)
from tests.kilin._rag_support import _session, _turn


def _document(state: dict[str, object]) -> dict[str, object]:
    """Place one explicit state in its canonical grouped envelope."""

    return {"sessions": {
        CONVERSATION_SESSION_KEY: new_conversation_session(state),
    }}


class TestRAGConversationSchema(unittest.TestCase):
    """Keep failed restores and checkpoints outside the commit boundary."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.session = _session(self.root)
        self.path = self.session.conversation_path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, state: dict[str, object]) -> None:
        """Save one explicitly supplied fixture without normalizing it."""

        self.path.write_text(json.dumps(_document(state)), encoding="utf-8")

    def test_invalid_state_precedes_models_and_trace_events(self) -> None:
        project = initialize_project(self.root / "project", "code")
        path = project.logs / "traces" / "conversation_invalid.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        missing = checkpoint_state(turns=[saved_turn()])
        del missing["turns"][0]["timeline"]
        inconsistent = checkpoint_state()
        inconsistent["checkpoint"]["turn_count"] = 1
        nonfinite = checkpoint_state(turns=[saved_turn()])
        nonfinite["turns"][0]["parameters"]["temperature"] = float("nan")
        texts = [
            json.dumps(_document(missing)),
            json.dumps(_document(inconsistent)),
            json.dumps(_document({"origin_turn_count": None})),
            '{"sessions": {}, "sessions": {}}',
            json.dumps(_document(nonfinite)),
        ]
        for enabled in (False, True):
            for text in texts:
                with self.subTest(enabled=enabled, text=text):
                    path.write_text(text, encoding="utf-8")
                    before = path.read_bytes()
                    with patch.object(rag, "choose_backend") as backend, (
                        patch.object(rag, "EmbeddingSession")
                    ) as embeddings, patch.object(rag, "ChatSession") as chat:
                        with self.assertRaises(ValueError):
                            rag.RAGSession(
                                project.root,
                                conversation_path=path,
                                trace=TraceConfig(enabled=enabled),
                            )
                    backend.assert_not_called()
                    embeddings.assert_not_called()
                    chat.assert_not_called()
                    self.assertEqual(path.read_bytes(), before)
                    self.assertFalse((path.parent / "project.json").exists())
                    self.assertFalse(
                        (path.parent / ".sequence.json").exists()
                    )
                    with ConversationFileLock(path):
                        pass

    def test_existing_directory_cannot_start_a_new_conversation(self) -> None:
        project = initialize_project(self.root / "project", "code")
        path = project.logs / "traces" / "conversation_directory.json"
        path.mkdir(parents=True)
        marker = path / "keep.txt"
        marker.write_text("User data", encoding="utf-8")
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                with patch.object(rag, "EmbeddingSession") as embedding, (
                    patch.object(rag, "ChatSession")
                ) as chat:
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        rag.RAGSession(
                            project.root, conversation_path=path,
                            trace=TraceConfig(enabled=enabled),
                        )
                embedding.assert_not_called()
                chat.assert_not_called()
                self.assertTrue(path.is_dir())
                self.assertEqual(list(path.iterdir()), [marker])
                self.assertEqual(marker.read_text(encoding="utf-8"),
                                 "User data")
                self.assertFalse((path.parent / "project.json").exists())
                self.assertFalse((path.parent / ".sequence.json").exists())
                with ConversationFileLock(path):
                    pass

    def test_current_initial_states_do_not_fabricate_history(self) -> None:
        for state in ({}, conversation_metadata(), resumable_state()):
            with self.subTest(state=state):
                self._write(state)
                before = self.path.read_bytes()
                messages, turns, checkpoint = self.session._load_conversation()
                self.assertEqual(turns, [])
                self.assertIsNone(checkpoint)
                self.assertEqual(messages, (
                    [{"role": "system", "content": state["system_prompt"]}]
                    if "system_prompt" in state else []
                ))
                self.assertEqual(self.path.read_bytes(), before)

    def test_invalid_switch_preserves_session_files_and_ownership(
        self,
    ) -> None:
        self.session.turns = [_turn()]
        self.session._save_conversation()
        ownership = ConversationFileLock(self.path)
        ownership.acquire()
        self.addCleanup(ownership.release)
        self.session._conversation_ownership = ownership
        old_checkpoint = self.session._checkpoint_id
        old_turns = self.session.turns
        old_trace = self.session.trace
        target = self.path.with_name("conversation_invalid.json")
        invalid = checkpoint_state(turns=[saved_turn()])
        invalid["checkpoint"]["conversation_sha256"] = "0" * 64
        target.write_text(json.dumps(_document(invalid)), encoding="utf-8")
        old_bytes, target_bytes = self.path.read_bytes(), target.read_bytes()
        with self.assertRaises(ValueError):
            self.session.switch_conversation(target, trace=NullTraceLogger())
        self.assertEqual(self.session.conversation_path, self.path)
        self.assertEqual(self.session._checkpoint_id, old_checkpoint)
        self.assertIs(self.session.turns, old_turns)
        self.assertIs(self.session.trace, old_trace)
        self.assertTrue(ownership.holds(self.path))
        self.session.chat_session.reset.assert_not_called()
        self.session.chat_session.restore_history.assert_not_called()
        self.assertEqual(self.path.read_bytes(), old_bytes)
        self.assertEqual(target.read_bytes(), target_bytes)
        with ConversationFileLock(target):
            pass

    def test_untraced_save_rejects_corrupt_existing_state(self) -> None:
        self.session.turns = [_turn()]
        self.session._save_conversation()
        checkpoint = self.session._checkpoint_id
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        state = conversation_state(saved)
        state["custom_note"] = {"origin": "unknown state field"}
        self.path.write_text(json.dumps(saved), encoding="utf-8")
        before = self.path.read_bytes()
        pending = _turn("Pending", "Must not be committed")
        with self.assertRaises(ValueError):
            self.session._save_conversation(pending_turn=pending)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.session._checkpoint_id, checkpoint)
        self.assertEqual(len(self.session.turns), 1)
        self.assertNotIn(pending, self.session.turns)

    def test_existing_missing_envelope_is_never_completed_by_save(self):
        self.session.turns = [_turn()]
        self.session._save_conversation()
        checkpoint = self.session._checkpoint_id
        for document in (
            {}, {"sessions": {}},
            {"sessions": {"custom": {"title": "Retain"}}},
        ):
            with self.subTest(document=document):
                self.path.write_text(json.dumps(document), encoding="utf-8")
                before = self.path.read_bytes()
                pending = _turn("Pending", "Must not be committed")
                with self.assertRaises(ValueError):
                    self.session._save_conversation(pending_turn=pending)
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(self.session._checkpoint_id, checkpoint)
                self.assertEqual(len(self.session.turns), 1)
                self.assertNotIn(pending, self.session.turns)

    def test_invalid_pending_turn_never_commits(self) -> None:
        for traced in (False, True):
            with self.subTest(traced=traced):
                if traced:
                    logger = TraceLogger(
                        TraceConfig(enabled=True, output_path=self.path),
                        default_directory=self.path.parent,
                    )
                    self.session.trace = logger
                    self.addCleanup(logger.close)
                self.session._save_conversation()
                checkpoint = self.session._checkpoint_id
                before = self.path.read_bytes()
                pending = replace(_turn(), parameters={"bad": float("nan")})
                with self.assertRaises(ValueError):
                    self.session._save_conversation(pending_turn=pending)
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(self.session._checkpoint_id, checkpoint)
                self.assertEqual(self.session.turns, [])


class TestTraceConversationSchema(unittest.TestCase):
    """Validate complete candidate state before changing a live trace."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "conversation.json"
        self.logger = TraceLogger(
            TraceConfig(enabled=True, output_path=self.path),
            default_directory=self.path.parent,
        )
        self.addCleanup(self.logger.close)
        self.saved = checkpoint_state(turns=[saved_turn()])
        self.logger.update_conversation(self.saved)

    def test_invalid_merges_leave_state_bytes_and_events_unchanged(
        self,
    ) -> None:
        malformed = deepcopy(self.saved)
        malformed["checkpoint"]["turn_count"] = True
        wrong_type = deepcopy(self.saved)
        wrong_type["turns"][0]["evidence"] = "not a list"
        unsupported = deepcopy(self.saved)
        unsupported["turns"][0]["parameters"] = {"path": Path("notes.md")}
        before = self.path.read_bytes()
        events = deepcopy(self.logger._events)
        for update in (
            {"checkpoint_id": "unmatched"},
            {"checkpoint": None},
            {"custom_note": "unsupported"},
            {17: "coerced keys are forbidden"},
            malformed, wrong_type, unsupported,
        ):
            with self.subTest(update=update):
                with self.assertRaises(ValueError):
                    self.logger.update_conversation(update)
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(self.logger._conversation, self.saved)
                self.assertEqual(self.logger._events, events)
        self.logger.emit("after.rejected.state", component="test")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(conversation_state(payload), self.saved)

    def test_nonfinite_diagnostics_do_not_invalidate_completed_state(self):
        self.logger.emit(
            "numeric.diagnostic", component="test", data={
                "undefined": float("nan"),
                "upper": float("inf"),
                "lower": -float("inf"),
            },
        )
        self.logger.close()
        reopened = TraceLogger(
            TraceConfig(enabled=True, output_path=self.path),
            default_directory=self.path.parent,
        )
        self.addCleanup(reopened.close)
        before = self.path.read_bytes()
        payload = json.loads(before)
        self.assertEqual(conversation_state(payload), self.saved)
        diagnostics = [
            operation
            for group in payload["sessions"].values()
            for operation in group.get("operations", {}).values()
            if operation.get("event", {}).get("event_type")
            == "numeric.diagnostic"
        ]
        self.assertEqual(len(diagnostics), 1)
        values = diagnostics[0]["details"]
        self.assertTrue(math.isnan(values["undefined"]))
        self.assertEqual(values["upper"], float("inf"))
        self.assertEqual(values["lower"], -float("inf"))
        session = _session(self.path.parent)
        session.trace = reopened
        session.conversation_path = self.path
        messages, turns, checkpoint = session._load_conversation()
        self.assertEqual(checkpoint, self.saved["checkpoint_id"])
        self.assertEqual(len(messages), 3)
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].conversation_turn_uuid,
                         self.saved["turns"][0]["conversation_turn_uuid"])
        self.assertEqual(self.path.read_bytes(), before)

    def test_snapshot_does_not_follow_caller_mutation(self) -> None:
        caller = checkpoint_state("next", [saved_turn("Saved question")])
        expected = deepcopy(caller)
        self.logger.update_conversation(caller)
        caller["turns"][0]["question"] = "Changed after commit"
        caller["checkpoint"]["turn_count"] = 99
        self.logger.emit("after.caller.mutation", component="test")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(conversation_state(payload), expected)
        self.assertEqual(self.logger._conversation, expected)


if __name__ == "__main__":
    unittest.main()
