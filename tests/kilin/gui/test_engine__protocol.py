"""Characterize the JSON-line commands of the desktop engine.

The tests exercise the entry point of the engine with a stub coordinator.
No model is loaded, and neither the Qt window nor the page is started.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import io
import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from kilin.gui import engine


class TestGUIProtocolCommands(unittest.TestCase):
    """Protect engine command framing, dispatch, and failure responses."""

    def _run(
        self, lines: list[str]
    ) -> tuple[MagicMock, list[dict[str, object]]]:
        """Execute the JSON-line loop without opening a real GUI.

        Parameters
        ----------
        lines: list[str]
            Physical input lines, including deliberately malformed JSON.

        Returns
        -------
        tuple[MagicMock, list[dict[str, object]]]
            Stubbed engine and the parsed event lines written to stdout.

        """

        worker = MagicMock()
        output = io.StringIO()
        with (
            patch.object(engine, "ChatEngine", return_value=worker),
            patch.object(
                engine,
                "default_workspace_directory",
                return_value=Path("/unused/qa-workspaces"),
            ),
            patch(
                "sys.stdin",
                io.StringIO("\n".join(lines) + ("\n" if lines else "")),
            ),
            patch("sys.stdout", output),
        ):
            engine.main()
        parsed = [json.loads(line) for line in output.getvalue().splitlines()]
        worker.close.assert_called()
        return worker, parsed

    def test_core_command_dispatch(self) -> None:
        """Map existing command names to the corresponding engine calls."""

        samples = [
            ({"action": "readiness"}, "readiness"),
            (
                {"action": "install_required_models"},
                "install_required_models",
            ),
            ({"action": "use_installed_models"}, "use_installed_models"),
            ({"action": "close"}, "close"),
            ({"action": "new_conversation"}, "create_conversation"),
            ({"action": "settings_info"}, "settings_info"),
            ({"action": "project_behavior"}, "behavior_settings"),
            ({"action": "conversation_feedback", "project": "/project"},
             "conversation_feedback"),
            ({"action": "save_message_feedback", "request": {}},
             "save_message_feedback"),
            ({"action": "memory_messages", "project": "/project",
              "offset": 100}, "memory_messages"),
            ({"action": "memory_summaries", "project": "/project",
              "request": {"request_id": 1, "references": []}},
             "memory_summaries"),
            ({"action": "set_memory_exclusion", "request": {}},
             "set_memory_exclusion"),
            ({"action": "memory_status", "project": "/project"},
             "memory_status"),
            ({"action": "sync_memory_index", "project": "/project"},
             "sync_memory_index"),
            ({"action": "tool_settings"}, "tool_settings"),
            (
                {"action": "save_tool_settings", "tool": "find_fact",
                 "settings": {"part_tokens": 8000}},
                "save_tool_settings",
            ),
            ({"action": "branch_conversation"}, "create_conversation"),
            (
                {"action": "resume", "project": "/project"},
                "resume_project",
            ),
            (
                {"action": "saved_projects", "workspace": "/parent"},
                "list_saved_projects",
            ),
            (
                {
                    "action": "settings",
                    "type_id": "code",
                    "workspace": "",
                },
                "settings",
            ),
            (
                {"action": "apply_models", "settings": {"x": 1}},
                "apply_model_settings",
            ),
            ({"action": "model_generation_settings", "request": {}},
             "model_generation_settings"),
            (
                {"action": "download_model", "model_id": "a/model"},
                "download",
            ),
            (
                {
                    "action": "preview",
                    "sources": ["/inputs"],
                    "extensions": [".md"],
                    "max_file_bytes": 1200,
                },
                "preview",
            ),
            (
                {"action": "open", "sources": ["/inputs"],
                 "type_id": "code", "workspace": ""},
                "open_project",
            ),
            (
                {"action": "ask", "question": "Why?"},
                "ask",
            ),
            (
                {"action": "select_conversation", "conversation_id": "a"},
                "select_conversation",
            ),
            (
                {"action": "rename_conversation", "conversation_id": "a",
                 "name": "New name"},
                "rename_conversation",
            ),
            (
                {"action": "delete_conversation", "conversation_id": "a"},
                "delete_conversation",
            ),
            (
                {"action": "check_sources", "sources": ["/more"]},
                "check_sources",
            ),
            (
                {"action": "add_project_sources", "sources": ["/more"]},
                "add_project_sources",
            ),
            (
                {"action": "remove_project_sources", "paths": ["a.py"]},
                "remove_project_sources",
            ),
            (
                {"action": "sync_sources",
                 "decisions": {"sources/a.md": "replace"}},
                "sync_sources",
            ),
            (
                {"action": "edit_folder", "folder": "outputs",
                 "operation": "remove", "paths": ["report.md"]},
                "edit_folder",
            ),
            (
                {"action": "rename_project", "name": "Renamed"},
                "rename_project",
            ),
            (
                {"action": "delete_project", "project": "/parent/old"},
                "delete_project",
            ),
            (
                {"action": "apply_indexing", "settings": {"x": 1}},
                "apply_indexing_settings",
            ),
            (
                {"action": "save_source_cards", "settings": {"x": 1}},
                "save_source_card_settings",
            ),
            (
                {"action": "regenerate_source_cards"},
                "regenerate_source_cards",
            ),
        ]
        for command, method in samples:
            with self.subTest(action=command["action"]):
                worker, events = self._run([json.dumps(command)])
                self.assertEqual(events, [])
                expected = 2 if method == "close" else 1
                self.assertEqual(
                    getattr(worker, method).call_count, expected
                )

    def test_retired_discovery_commands_are_rejected(self) -> None:
        """Reject retired commands and keep the catalog available."""

        worker, events = self._run([
            json.dumps({"action": "startup"}),
            json.dumps({"action": "saved_project", "type_id": "code",
                        "workspace": "/parent"}),
            json.dumps({"action": "saved_projects", "workspace": ""}),
        ])
        self.assertEqual(events, [
            {"event": "error", "message": "Unknown command."},
            {"event": "error", "message": "Unknown command."},
        ])
        worker.list_saved_projects.assert_called_once_with("")
        worker.startup.assert_not_called()
        worker.find_saved_project.assert_not_called()

    def test_reset_is_not_a_desktop_command(self) -> None:
        """Reject the retired route without blocking a new conversation."""

        worker, events = self._run([
            json.dumps({"action": "reset"}),
            json.dumps({"action": "new_conversation"}),
        ])
        self.assertEqual(events, [
            {"event": "error", "message": "Unknown command."},
        ])
        worker.reset.assert_not_called()
        worker.create_conversation.assert_called_once_with()

    def test_reference_preview_is_not_an_engine_command(self):
        """The desktop reader has replaced the former session command."""

        worker, events = self._run([
            json.dumps({"action": "preview_reference", "turn_index": 0,
                        "citation": 1}),
        ])
        self.assertEqual(events, [
            {"event": "error", "message": "Unknown command."},
        ])
        worker.preview_reference.assert_not_called()

    def test_semantic_source_command_forwards_exact_request(self):
        """Preserve the command envelope through the JSON-line dispatcher."""
        request = {"operation": "apply", "request_id": 3,
                   "project": "/project", "preview_id": "opaque"}
        worker, events = self._run([json.dumps({
            "action": "source_organization", "request": request,
        })])
        worker.source_organization.assert_called_once_with(request)
        self.assertFalse(any(event["event"] == "error" for event in events))

    def test_obsolete_timeline_writer_is_not_an_engine_command(
        self,
    ) -> None:
        """Do not silently write presentation timings to another file."""
        worker, events = self._run([
            '{"action":"save_answer_timeline","timestamp":"t"}'
        ])
        self.assertEqual(events, [
            {"event": "error", "message": "Unknown command."}
        ])
        self.assertFalse(hasattr(
            type(worker), "save_answer_timeline"
        ))

    def test_optional_fields_keep_their_existing_defaults(self) -> None:
        """Do not require optional answer and source-selection fields."""

        worker, _ = self._run([
            json.dumps({
                "action": "ask", "question": "Why?",
                "generation_settings": {"thinking": False},
            }),
            json.dumps({
                "action": "open", "sources": ["/a"],
                "type_id": "code", "workspace": "",
            }),
        ])
        worker.ask.assert_called_once_with(
            "Why?", None, {"thinking": False}, None
        )
        worker.open_project.assert_called_once_with(
            ["/a"], "code", "", None, None
        )

    def test_answer_settings_are_saved_on_their_own(self) -> None:
        """Forward Thinking from the menu without asking a question."""

        worker, _ = self._run([
            json.dumps({
                "action": "save_answer_settings",
                "settings": {"thinking": False},
            }),
        ])
        worker.save_answer_settings.assert_called_once_with(
            {"thinking": False}, None, None
        )
        worker.ask.assert_not_called()

    def test_resume_forwards_the_requested_conversation(self) -> None:
        """Restore an explicit ID without changing ordinary project resume."""

        worker, events = self._run([
            json.dumps({
                "action": "resume", "project": "/project",
                "conversation_id": "conversation_earlier",
            }),
            json.dumps({"action": "resume", "project": "/project"}),
        ])
        self.assertEqual(events, [])
        self.assertEqual(worker.resume_project.call_args_list, [
            unittest.mock.call("/project", "conversation_earlier"),
            unittest.mock.call("/project", None),
        ])

    def test_stop_is_applied_when_it_arrives(self) -> None:
        """The input thread stops the answer; the loop then ignores it."""

        worker, events = self._run([
            json.dumps({"action": "cancel_answer"}),
            json.dumps({"action": "readiness"}),
        ])
        self.assertEqual(events, [])
        worker.cancel_answer.assert_called_once_with()
        worker.readiness.assert_called_once_with()

    def test_branch_forwards_the_number_of_turns_to_keep(self) -> None:
        """Branch from a message, or keep every turn as before."""

        worker, events = self._run([
            json.dumps({"action": "branch_conversation", "turn_count": 2}),
            json.dumps({"action": "branch_conversation"}),
            json.dumps({"action": "new_conversation"}),
        ])
        self.assertEqual(events, [])
        self.assertEqual(worker.create_conversation.call_args_list, [
            unittest.mock.call(branch=True, turn_count=2),
            unittest.mock.call(branch=True, turn_count=None),
            unittest.mock.call(),
        ])

    def test_sync_forwards_the_users_choices(self) -> None:
        """Pass per-file sync choices through; none means the defaults."""

        decisions = {"sources/a.md": "keep_both"}
        worker, events = self._run([
            json.dumps({"action": "sync_sources", "decisions": decisions}),
            json.dumps({"action": "sync_sources"}),
        ])
        self.assertEqual(events, [])
        self.assertEqual(worker.sync_sources.call_args_list, [
            unittest.mock.call(decisions),
            unittest.mock.call(None),
        ])

    def test_invalid_commands_emit_errors_and_processing_continues(
        self,
    ) -> None:
        """Malformed, non-object, and unknown commands have distinct errors."""

        worker, events = self._run([
            "not-json",
            json.dumps(["not an object"]),
            json.dumps({"action": "not_supported"}),
            json.dumps({"action": "readiness"}),
        ])
        self.assertEqual([event["event"] for event in events], [
            "error", "error", "error",
        ])
        self.assertIn("background task failed", events[0]["message"])
        self.assertIn("must be an object", events[1]["message"])
        self.assertEqual(events[2]["message"], "Unknown command.")
        worker.readiness.assert_called_once_with()
        self.assertEqual(worker.active_trace.exception.call_count, 2)

    def test_plan_choice_is_not_an_idle_action(self) -> None:
        """A late tool decision is ignored outside an active plan wait."""

        worker, events = self._run([
            json.dumps({"action": "plan_choice", "choice": "continue"}),
        ])
        self.assertEqual(events, [])
        self.assertEqual(worker.close.call_count, 1)
        self.assertEqual(
            [name for name, _, _ in worker.method_calls], ["close"]
        )

    def test_event_frames_are_separate_json_objects(self) -> None:
        """Keep an unredirected event sink and one newline per event."""

        worker = MagicMock()
        output = io.StringIO()
        factory = MagicMock(return_value=worker)

        def emit_events():
            """Send two events through the main-loop writer."""

            sink = factory.call_args.args[1]
            sink({"event": "status", "message": "working"})
            sink({"event": "answer_delta", "text": "result"})

        worker.readiness.side_effect = emit_events
        with (
            patch.object(engine, "ChatEngine", factory),
            patch.object(
                engine, "default_workspace_directory",
                return_value=Path("/unused/qa-workspaces"),
            ),
            patch("sys.stdin", io.StringIO('{"action":"readiness"}\n')),
            patch("sys.stdout", output),
        ):
            engine.main()
        self.assertEqual(output.getvalue(), (
            '{"event": "status", "message": "working"}\n'
            '{"event": "answer_delta", "text": "result"}\n'
        ))

    def test_missing_required_command_key_is_reported(self) -> None:
        """Missing dispatch keys do not break the next command frame."""

        worker, events = self._run([
            json.dumps({"action": "ask"}),
            json.dumps({"action": "readiness"}),
        ])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event"], "error")
        self.assertIn("'question'", events[0]["message"])
        worker.readiness.assert_called_once_with()

    def test_tool_choice_is_consumed_during_answer(self) -> None:
        """Share one stdin iterator between answering and later commands."""

        worker = MagicMock()
        output = io.StringIO()
        captured: list[dict[str, object] | None] = []

        def make_worker(*_args, **kwargs):
            """Provide an answer operation that waits for one command."""

            def ask(*_args, **_kwargs):
                """Read the pending tool choice without a second iterator."""

                captured.append(kwargs["read_command"]())

            worker.ask.side_effect = ask
            return worker

        incoming = [
            json.dumps({"action": "ask", "question": "Question"}),
            "broken JSON",
            json.dumps({"action": "plan_choice", "choice": "quick"}),
            json.dumps({"action": "new_conversation"}),
        ]
        with (
            patch.object(engine, "ChatEngine", side_effect=make_worker),
            patch.object(
                engine, "default_workspace_directory",
                return_value=Path("/unused/qa-workspaces"),
            ),
            patch("sys.stdin", io.StringIO("\n".join(incoming) + "\n")),
            patch("sys.stdout", output),
        ):
            engine.main()
        self.assertEqual(captured, [{
            "action": "plan_choice", "choice": "quick",
        }])
        self.assertEqual(
            [json.loads(line) for line in output.getvalue().splitlines()],
            [{"event": "error", "message": "Unreadable command."}],
        )
        worker.create_conversation.assert_called_once_with()

    def test_correlated_answer_settings_command(self) -> None:
        """Forward a save ID and project without losing their identity."""

        worker, _ = self._run([json.dumps({
            "action": "save_answer_settings",
            "settings": {"thinking": True},
            "request_id": 17,
            "project": "/saved/project",
        })])
        worker.save_answer_settings.assert_called_once_with(
            {"thinking": True}, 17, "/saved/project"
        )

    def test_eof_closes_engine_once(self) -> None:
        """Release an idle coordinator when the command stream ends."""

        worker, events = self._run([])
        self.assertEqual(events, [])
        worker.close.assert_called_once_with()

    def test_backend_text_is_traced_not_sent_as_json(self) -> None:
        """Diagnostic stdout cannot contaminate the framed event channel."""

        worker = MagicMock()
        worker.readiness.side_effect = lambda: print("diagnostic text")
        output = io.StringIO()
        with (
            patch.object(engine, "ChatEngine", return_value=worker),
            patch.object(
                engine, "default_workspace_directory",
                return_value=Path("/unused/qa-workspaces"),
            ),
            patch("sys.stdin", io.StringIO('{"action":"readiness"}\n')),
            patch("sys.stdout", output),
        ):
            engine.main()
        self.assertEqual(output.getvalue(), "")
        worker.active_trace.emit.assert_called_once_with(
            "runtime.output", component="runtime",
            data={"stream": "backend.stdout", "message": "diagnostic text"},
        )


if __name__ == "__main__":
    unittest.main()
