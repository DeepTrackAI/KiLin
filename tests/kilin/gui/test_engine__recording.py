"""Exercise a chronologically recorded offline project through ChatEngine.

Use real project files, the real RAG turn/checkpoint and switch methods,
ordinary tool callbacks, and deterministic model doubles. No Qt or model
weights are required.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import io
import json
import unittest
from unittest.mock import patch

from kilin import trace_logging
from kilin.conversation_format import conversation_state
from kilin.gui import engine as gui_engine
from kilin.system_testing.traces import read_recording
from tests.kilin.gui._engine_support import EngineRecordingFixture, _nodes


class TestEngineRecording(EngineRecordingFixture):
    """Verify replay inputs and outcomes without a replay implementation."""

    def test_semantic_commands_and_question_identity_are_recorded(self):
        """Record exact preview inputs, durable outcome and question state."""
        from kilin.source_manifest import read_source_manifest

        engine = self.engine
        snapshot = read_source_manifest(engine.session.project)
        request = {
            "project": str(self.workspace), "request_id": 1,
            "operation": "preview", "revision": snapshot.manifest.revision,
            "sha256": snapshot.sha256, "edits": [
                {"kind": "role", "path": "source.txt", "role": "draft"},
            ],
        }
        engine.source_organization(request)
        preview = self.events[-1]
        self.assertTrue(preview["changed"], preview)
        apply = {"project": str(self.workspace), "request_id": 2,
                 "operation": "apply", "preview_id": preview["preview_id"]}
        engine.source_organization(apply)
        committed = self.events[-1]
        self.assertTrue(committed["changed"], committed)
        engine.source_organization(apply | {"request_id": 3})
        self.assertTrue(self.events[-1]["conflict"])
        path = engine.conversation_store.state_path(
            engine.active_conversation,
        )
        self._ask("Inspect the source")
        engine.close()

        prefix = "gui.source_organization."
        proposed = self.project_details(prefix + "preview.completed")[0]
        started = self.project_details(prefix + "apply.requested")[0]
        done = self.project_details(prefix + "apply.completed")[0]
        failed = self.project_details(prefix + "apply.failed")[0]
        self.assertEqual(started["preview_request"], request)
        self.assertEqual(started["preview_command_id"], proposed["command_id"])
        self.assertEqual(started["command_id"], done["command_id"])
        self.assertEqual(done["sha256"], committed["sha256"])
        recording = read_recording(self.workspace)
        self.assertFalse(recording.issues, recording.issues)
        resolved = next(event.details for event in recording.events
                        if event.event_type == prefix + "apply.completed")
        self.assertEqual(resolved["source_organization"],
                         committed["source_organization"])
        self.assertTrue(failed["conflict"])
        observation = self.project_details(prefix + "observed")
        self.assertTrue(any(item["reason"] == "create"
                            for item in observation))
        self.assertTrue(any(item["reason"] == "opened"
                            for item in observation))
        question = next(node["details"] for node in _nodes(path)
                        if node["event"]["event_type"] ==
                        "gui.question.request.started")
        self.assertEqual(question["source_organization_revision"],
                         committed["revision"])
        self.assertEqual(question["source_organization_sha256"],
                         committed["sha256"])

    def test_question_is_recorded_with_few_writes(self):
        """Include the events of the app in the question of the core."""
        trace = self.engine.conversation_trace
        write = trace._write_readable_trace
        steps = []

        def observe():
            """Note the last event that the file has after each write."""
            write()
            steps.append(trace._events[-1]["event_type"])

        before = len(trace._events)
        with patch.object(trace_logging, "perf_counter", return_value=9.0), \
                patch.object(trace, "_write_readable_trace",
                             side_effect=observe):
            turn = self._ask("Inspect the source")
        self.assertEqual(steps[0], "gui.question.request.started")
        self.assertEqual(steps[-1], "gui.question.request.completed")
        # Between them: the saved answer, and the time and name of the chat.
        self.assertNotIn("state.checkpoint.committed", steps)
        self.assertLess(len(steps), 6)
        self.assertGreater(len(trace._events) - before, 3 * len(steps))
        path = trace.output_path
        saved = [node["event"]["event_type"] for node in _nodes(path)]
        self.assertIn("gui.question.saved", saved)
        self.assertEqual(
            conversation_state(json.loads(path.read_text("utf-8")))["turns"][0]
            ["conversation_turn_uuid"], turn.conversation_turn_uuid,
        )

    def test_project_rename_records_both_sides_of_move(self):
        """Correlate successful rename events across released trace leases."""
        turn = self._ask("Keep this question")
        original = self.workspace
        renamed = original.with_name("renamed")
        active = self.engine.active_conversation.conversation_id
        self.engine.rename_project(renamed.name)
        self.assertFalse(original.exists())
        self.assertEqual(self.engine.session.project.root, renamed)
        self.assertEqual(self.engine.active_conversation.conversation_id,
                         active)
        self.assertEqual(self.engine.session.turns[0].conversation_turn_uuid,
                         turn.conversation_turn_uuid)
        self.engine.close()
        nodes = sorted(_nodes(renamed / "logs" / "traces" / "project.json"),
                       key=lambda node: node["event"]["sequence"])
        selected = [node for node in nodes if node["event"]["event_type"]
                    in ("gui.project.rename.requested", "gui.project.closed",
                        "gui.project.open.started",
                        "gui.project.rename.completed")]
        self.assertEqual([node["event"]["event_type"] for node in selected], [
            "gui.project.open.started", "gui.project.rename.requested",
            "gui.project.closed", "gui.project.open.started",
            "gui.project.rename.completed", "gui.project.closed",
        ])
        request = selected[1]["details"]
        self.assertEqual(request, selected[4]["details"])
        self.assertTrue(request["rename_id"])
        self.assertEqual(request["source_directory"], str(original))
        self.assertEqual(request["destination_directory"], str(renamed))
        self.assertEqual(request["conversation_id"], active)
        self.assertEqual(selected[3]["details"]["reason"], "internal_reopen")

    def test_failed_project_rename_has_no_success_marker(self):
        """A recovered failed move must not appear as a completed rename."""
        original = self.workspace
        renamed = original.with_name("renamed")
        activate = self.engine._activate_project
        calls = []

        def fail_once(*args):
            """Fail activation at the new path, then allow recovery."""
            calls.append(args)
            if len(calls) == 1:
                raise RuntimeError("Failed loading model")
            return activate(*args)

        with patch.object(self.engine, "_activate_project", fail_once):
            self.engine.rename_project(renamed.name)
        self.assertTrue(original.is_dir())
        self.assertFalse(renamed.exists())
        self.assertEqual(self.engine.session.project.root, original)
        self.engine.close()
        self.assertEqual(len(self.project_details(
            "gui.project.rename.requested")), 1)
        self.assertEqual(self.project_details("gui.project.rename.completed"),
                         [])
        self.assertEqual(len(self.project_details(
            "gui.project.rename.failed")), 1)

    def test_complete_lifecycle_and_interactions(self):
        """Preserve identity, selections, and feedback across an archive."""
        self._record_complete_lifecycle()

    def test_command_input_eof_closes_completed_project_recording(self):
        """Close the real coordinator through the engine's EOF path."""
        self._ask("Hello")
        self._ask("Another question")
        project_path = self.traces / "project.json"
        conversation_path = self.engine.conversation_store.state_path(
            self.engine.active_conversation
        )
        state = conversation_state(json.loads(conversation_path.read_text()))
        self.assertEqual(len(state["turns"]), 2)
        # No explicit close command: the parent ends its write channel.
        with (
            patch.object(gui_engine, "ChatEngine", return_value=self.engine),
            patch.object(gui_engine, "default_workspace_directory",
                         return_value=self.root),
            patch("sys.stdin", io.StringIO()),
            patch("sys.stdout", io.StringIO()),
        ):
            gui_engine.main()
        self.assertIsNone(self.engine.session)
        self.assertIsNone(self.engine.active_conversation)
        events = []
        for path in (project_path, conversation_path):
            nodes = list(_nodes(path))
            events.extend(node["event"] for node in nodes)
            events.extend(node["completion"] for node in nodes
                          if "completion" in node)
            self.assertEqual(sum(e["event_type"] == "trace.started"
                                 for e in (n["event"] for n in nodes)),
                             sum(e["event_type"] == "trace.closed"
                                 for e in (n["event"] for n in nodes)))
        events.sort(key=lambda event: event["sequence"])
        self.assertEqual([e["event_type"] for e in events[-3:]], [
            "gui.project.closed", "trace.closed", "trace.closed",
        ])
        counter = json.loads((self.traces / ".sequence.json").read_text())
        self.assertFalse(counter["incomplete"])
        self.assertEqual([e["sequence"] for e in events],
                         list(range(1, counter["last_sequence"] + 1)))
        self.assertEqual(conversation_state(json.loads(
            conversation_path.read_text()
        )), state)
        before = [p.read_bytes() for p in (project_path, conversation_path)]
        self.engine.close()
        self.assertEqual(before, [p.read_bytes() for p in (
            project_path, conversation_path,
        )])

    def test_delete_last_creates_and_records_replacement(self):
        old = self.engine.active_conversation
        path = self.engine.conversation_store.state_path(old)
        before = path.read_bytes()
        self.engine.delete_conversation(old.conversation_id)
        replacement = self.engine.active_conversation
        self.assertNotEqual(old.conversation_id, replacement.conversation_id)
        result = self.project_details("gui.conversation.deleted")[0]
        self.assertTrue(result["replacement_created"])
        self.assertTrue(result["deleted_active"])
        self.assertEqual(result["replacement"]["conversation_id"],
                         replacement.conversation_id)
        self.assertEqual(
            (self.workspace / result["archived_path"]).read_bytes(), before
        )

    def test_failed_selection_is_not_a_completed_command(self):
        original = self.engine.active_conversation
        self.engine.select_conversation("missing")
        self.assertEqual(self.engine.active_conversation, original)
        node = next(node for node in _nodes(self.traces / "project.json")
                    if node["event"]["event_type"] ==
                    "gui.conversation.select.started")
        self.assertEqual(node["completion"]["event_type"],
                         "gui.conversation.select.failed")
        self.assertEqual(self.project_details("gui.conversation.selected"), [])


if __name__ == "__main__":
    unittest.main()
