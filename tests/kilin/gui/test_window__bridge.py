"""Exercise the Qt bridge between the page and the engine.

The tests need PySide6. They call signals and slots directly: no window is
opened, no engine is started, and no page is loaded.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch


class TestGUIProtocolBridge(unittest.TestCase):
    """Exercise the actual Qt bridge when its dependencies are available."""

    @classmethod
    def setUpClass(cls) -> None:
        """Import the Qt bridge without creating an application.

        Only direct QObject signals and slots are exercised here. A
        QCoreApplication would prevent a later PDF test from constructing
        the QApplication required for Qt font rendering.

        """

        try:
            cls.bridge_type = importlib.import_module(
                "kilin.gui.window"
            ).ChatBridge
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("PySide6"):
                raise unittest.SkipTest("PySide6 is not installed") from error
            raise

    def setUp(self) -> None:
        """Record Qt signals without opening a native window."""

        self.bridge = self.bridge_type()
        self.commands: list[dict[str, object]] = []
        self.events: list[str] = []
        self.stops: list[bool] = []
        self.bridge.commandRequested.connect(self.commands.append)
        self.bridge.event.connect(self.events.append)
        self.bridge.stopRequested.connect(lambda: self.stops.append(True))

    def test_answer_and_resume_command_payloads(self) -> None:
        """Check the browser-facing arguments before engine dispatch."""

        self.bridge.askQuestion(
            "What?", "lagom", json.dumps({"temperature": 0.0})
        )
        self.bridge.resumeProjectConversation("/project", "conv-123")
        self.assertEqual(self.commands, [
            {
                "action": "ask", "question": "What?", "effort": "lagom",
                "generation_settings": {"temperature": 0.0},
            },
            {
                "action": "resume", "project": "/project",
                "conversation_id": "conv-123",
            },
        ])

    def test_saved_project_catalog_is_the_only_discovery_slot(self):
        """Forward the canonical catalog command, not a type-filtered one."""

        self.bridge.listSavedProjects("")
        self.bridge.listSavedProjects("/parent/project")
        self.assertEqual(self.commands, [
            {"action": "saved_projects", "workspace": ""},
            {"action": "saved_projects", "workspace": "/parent/project"},
        ])
        self.assertFalse(hasattr(self.bridge, "findSavedProject"))

    def test_invalid_open_sources_emit_local_error(self) -> None:
        """Reject non-list sources before they enter the child process."""

        self.bridge.openProject(
            json.dumps({"not": "a list"}), "code", "",
            "null", "{}",
        )
        self.assertEqual(self.commands, [])
        self.assertEqual(
            [json.loads(event) for event in self.events],
            [{"event": "error", "message": "Invalid sources."}],
        )

    def test_source_organization_command_forwarding(self) -> None:
        """Forward the exact envelope; leave semantic checks to the core."""
        request = {
            "project": "/project", "request_id": 1, "operation": "preview",
            "revision": 0, "sha256": "a" * 64,
            "edits": [{"kind": "role", "path": "nested/a.md",
                       "role": "primary"}],
        }
        self.bridge.sourceOrganization(json.dumps(request))
        self.assertEqual(self.commands, [{
            "action": "source_organization", "request": request,
        }])
        self.bridge.sourceOrganization("{")
        self.assertEqual(len(self.commands), 1)
        self.assertEqual([json.loads(event) for event in self.events], [{
            "event": "error", "message": "Invalid source command JSON.",
        }])

    def test_tool_settings_command_payloads(self) -> None:
        """Ask for the tools; save one tool's settings as an object."""

        self.bridge.requestToolSettings()
        self.bridge.saveToolSettings(
            "find_fact", json.dumps({"part_tokens": 8000})
        )
        self.assertEqual(self.commands, [
            {"action": "tool_settings"},
            {
                "action": "save_tool_settings",
                "tool": "find_fact",
                "settings": {"part_tokens": 8000},
            },
        ])

    def test_delete_project_sends_the_project_folder(self) -> None:
        self.bridge.deleteProject("/parent/old")
        self.assertEqual(self.commands, [
            {"action": "delete_project", "project": "/parent/old"},
        ])

    def test_stop_removes_the_project_being_prepared(self) -> None:
        """Remove only empty claims, not completed or partial projects."""

        cleanup = importlib.import_module(
            "kilin._project_creation"
        ).cleanup_stopped_creation
        with TemporaryDirectory() as folder:
            parent = Path(folder).resolve()
            empty = parent / "copying"
            empty.mkdir()
            (empty / ".kilin-creating").write_text(
                "pid=42\ncreated=1\n"
            )
            partial = parent / "partial"
            partial.mkdir()
            (partial / ".kilin-creating").write_text(
                "pid=42\ncreated=1\n"
            )
            (partial / "notes.txt").write_text("keep")
            other = parent / "other"
            other.mkdir()
            (other / ".kilin-creating").write_text(
                "pid=7\ncreated=1\n"
            )
            committed = parent / "indexing"
            committed.mkdir()
            (committed / "profile.ini").write_text("published")
            (committed / "notes.txt").write_text("user data")
            (parent / "link").symlink_to(committed)
            removed, preserved = cleanup(parent, committed, 42)
            self.assertEqual(removed, [str(empty)])
            self.assertEqual(
                preserved, [str(committed), str(partial)]
            )
            self.assertEqual(
                sorted(path.name for path in parent.iterdir()),
                ["indexing", "link", "other", "partial"],
            )
            self.assertEqual((committed / "notes.txt").read_text(),
                             "user data")
            self.assertEqual((partial / "notes.txt").read_text(), "keep")
            self.assertEqual(cleanup(parent, parent / "link", 0), ([], []))
            self.assertEqual(
                cleanup(parent, Path("/"), 0),
                ([], [str(Path("/").resolve())])
            )

    def test_stop_keeps_committed_project_before_queued_opened(self):
        """A delayed Qt event must not turn a published project into trash."""

        window = importlib.import_module("kilin.gui.window").ChatWindow
        with TemporaryDirectory() as folder:
            parent = Path(folder).resolve()
            project = parent / "finished"
            project.mkdir()
            (project / "profile.ini").write_text("published")
            (project / "notes.txt").write_text("important")
            events = []
            fake = MagicMock()
            fake._stdout = bytearray()
            fake._closing = False
            fake._switching_folder = False
            fake._stopping = True
            fake._unopened_project = project
            fake._stopped_pid = 42
            fake.process.readAllStandardOutput.return_value = (
                json.dumps({"event": "opened", "project": str(project)})
                + "\n"
            ).encode()
            fake.bridge.event.emit.side_effect = events.append
            fake._cleanup_stopped_creation.side_effect = lambda: (
                window._cleanup_stopped_creation(fake)
            )
            with patch(
                "kilin.gui.window.default_workspace_directory",
                return_value=parent,
            ):
                window._read_events(fake)
                self.assertEqual(fake._unopened_project, project)
                window._process_finished(fake)
            self.assertEqual((project / "notes.txt").read_text(),
                             "important")
            self.assertEqual(events, [json.dumps({
                "event": "stopped", "preserved_projects": [str(project)]
            })])
            fake._start_engine.assert_called_once_with()
            self.assertIsNone(fake._unopened_project)

    def test_backend_preference_is_saved_by_qt(self) -> None:
        """Refresh setup only after saving a valid preference."""

        with patch("kilin.gui.window.write_defaults") as write:
            self.bridge.setBackendPreference("torch")
            self.bridge.setBackendPreference("cuda")
        write.assert_called_once_with({"backend": "torch"})
        self.assertEqual(self.commands, [{"action": "readiness"}])
        self.assertEqual([
            json.loads(message) for message in self.events
        ], [{"event": "backend_preference_saved", "backend": "torch"}])

    def test_backend_preference_save_error_keeps_previous_status(
        self,
    ) -> None:
        """Never request readiness after a failed preferences write."""

        with patch(
            "kilin.gui.window.write_defaults",
            side_effect=OSError("read-only preferences"),
        ):
            self.bridge.setBackendPreference("torch")
        self.assertEqual(self.commands, [])
        self.assertEqual(len(self.events), 1)
        event = json.loads(self.events[0])
        self.assertEqual(event["event"], "backend_preference_failed")
        self.assertEqual(event["backend"], "torch")
        self.assertIn("read-only preferences", event["message"])

    def test_invalid_saved_preferences_report_failure(self) -> None:
        """Do not refresh readiness when preference validation fails."""

        with patch(
            "kilin.gui.window.write_defaults",
            side_effect=ValueError("invalid preferences.json"),
        ):
            self.bridge.setBackendPreference("mlx")
        self.assertEqual(self.commands, [])
        self.assertIn("invalid preferences.json", self.events[0])

    def test_indexing_settings_are_sent_as_an_object(self) -> None:
        self.bridge.applyIndexingSettings('{"target_tokens": 500}')
        self.assertEqual(self.commands, [
            {"action": "apply_indexing", "settings": {"target_tokens": 500}},
        ])

    def test_answer_stop_is_a_command_with_a_last_resort(self) -> None:
        """Stop an answer by command; the window may still restart."""

        cancels: list[bool] = []
        self.bridge.answerCancelRequested.connect(
            lambda: cancels.append(True)
        )
        self.bridge.cancelAnswer()
        self.assertEqual(self.commands, [{"action": "cancel_answer"}])
        self.assertEqual(cancels, [True])
        self.assertEqual(self.stops, [])

    def test_stop_is_a_signal_not_a_child_command(self) -> None:
        """Preserve out-of-band process termination via Qt signal."""

        self.bridge.stopOperation()
        self.assertEqual(self.stops, [True])
        self.assertEqual(self.commands, [])

    def test_branch_from_a_message_sends_the_turns_to_keep(self) -> None:
        """Each message's Branch from here names how many turns to keep."""

        self.bridge.branchConversation(2)
        self.assertEqual(self.commands, [
            {"action": "branch_conversation", "turn_count": 2},
        ])

    def test_tool_plan_choice_uses_special_action(self) -> None:
        """Carry plan decisions through the existing command envelope."""

        self.bridge.choosePlan("continue")
        self.assertEqual(self.commands, [
            {"action": "plan_choice", "choice": "continue"},
        ])


    def test_projects_folder_is_reported_and_chosen(self) -> None:
        """Report the folder in use; Use default saves the standard path."""

        chosen: list[str] = []
        self.bridge.projectsFolderChosen.connect(chosen.append)
        window = importlib.import_module("kilin.gui.window")
        with patch.object(
            window, "default_workspace_directory",
            return_value=Path("/sandbox"),
        ), patch.object(
            window, "standard_workspace_directory",
            return_value=Path("/sandbox"),
        ), patch.object(
            window, "saved_workspace_folder", return_value="/Gone/Projects",
        ):
            self.bridge.requestProjectsFolder()
        self.assertEqual(json.loads(self.events[-1]), {
            "event": "projects_folder", "folder": str(Path("/sandbox")),
            "standard": str(Path("/sandbox")), "saved": "/Gone/Projects",
            "missing": True,
        })
        with patch.object(
            window, "standard_workspace_directory",
            return_value=Path("/sandbox"),
        ):
            self.bridge.useDefaultProjectsFolder()
        self.assertEqual(chosen, [str(Path("/sandbox"))])
        self.assertEqual(self.commands, [])

    def test_source_picker_exposes_only_the_combined_slot(self) -> None:
        """Keep the old reset and picker methods out of the web channel."""

        meta = self.bridge.metaObject()
        self.assertGreaterEqual(meta.indexOfSlot("chooseSources()"), 0)
        self.assertGreaterEqual(meta.indexOfSlot("newConversation()"), 0)
        for name in ("chooseFolder", "chooseFiles", "resetConversation",
                     "_choose_folder", "_choose_files"):
            with self.subTest(name=name):
                self.assertEqual(meta.indexOfSlot(f"{name}()"), -1)
        for name in ("chooseFolder", "chooseFiles", "resetConversation"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(self.bridge, name))

    def test_source_menu_chooses_folder(self) -> None:
        """Forward one selected folder through the common source signal."""

        window = importlib.import_module("kilin.gui.window")
        selected: list[list[str]] = []
        self.bridge.pathsSelected.connect(selected.append)
        folder, files = object(), object()
        with (
            patch.object(window, "QMenu") as menu,
            patch.object(window, "QCursor") as cursor,
            patch.object(window, "QFileDialog") as picker,
        ):
            menu.return_value.addAction.side_effect = [folder, files]
            menu.return_value.exec.return_value = folder
            path = str(Path("/sources"))
            picker.getExistingDirectory.return_value = path
            self.bridge.chooseSources()
            menu.return_value.exec.assert_called_once_with(
                cursor.pos.return_value,
            )
            picker.getExistingDirectory.assert_called_once_with(
                None, "Choose project folder",
            )
            picker.getOpenFileNames.assert_not_called()
        self.assertEqual(selected, [[path]])
        self.assertEqual(self.commands, [])

    def test_source_menu_chooses_files(self) -> None:
        """Forward all selected files through the common source signal."""

        window = importlib.import_module("kilin.gui.window")
        selected: list[list[str]] = []
        self.bridge.pathsSelected.connect(selected.append)
        folder, files = object(), object()
        with (
            patch.object(window, "QMenu") as menu,
            patch.object(window, "QCursor"),
            patch.object(window, "QFileDialog") as picker,
        ):
            menu.return_value.addAction.side_effect = [folder, files]
            menu.return_value.exec.return_value = files
            paths = [str(Path("/sources/a.md")), str(Path("/sources/b.py"))]
            picker.getOpenFileNames.return_value = (paths, "")
            self.bridge.chooseSources()
            picker.getOpenFileNames.assert_called_once_with(
                None, "Choose source files",
            )
            picker.getExistingDirectory.assert_not_called()
        self.assertEqual(selected, [paths])
        self.assertEqual(self.commands, [])

    def test_source_menu_and_picker_cancellation(self) -> None:
        """Cancelling the menu or either picker emits no source paths."""

        window = importlib.import_module("kilin.gui.window")
        selected: list[list[str]] = []
        self.bridge.pathsSelected.connect(selected.append)
        folder, files = object(), object()
        for choice in (None, folder, files):
            with (
                self.subTest(choice=choice),
                patch.object(window, "QMenu") as menu,
                patch.object(window, "QCursor"),
                patch.object(window, "QFileDialog") as picker,
            ):
                menu.return_value.addAction.side_effect = [folder, files]
                menu.return_value.exec.return_value = choice
                picker.getExistingDirectory.return_value = ""
                picker.getOpenFileNames.return_value = ([], "")
                self.bridge.chooseSources()
                self.assertEqual(picker.getExistingDirectory.call_count,
                                 int(choice is folder))
                self.assertEqual(picker.getOpenFileNames.call_count,
                                 int(choice is files))
        self.assertEqual(selected, [])
        self.assertEqual(self.commands, [])

    def test_browse_accepts_an_explicit_existing_folder(self) -> None:
        """Browse can select any directory without a discovery feature."""

        window = importlib.import_module("kilin.gui.window")
        chosen: list[str] = []
        self.bridge.projectsFolderChosen.connect(chosen.append)
        with TemporaryDirectory() as temporary:
            folder = Path(temporary).resolve() / "previous/workspaces"
            folder.mkdir(parents=True)
            with patch.object(window, "QFileDialog") as picker:
                picker.getExistingDirectory.return_value = str(folder)
                self.bridge.chooseProjectsFolder()
            self.assertEqual(chosen, [str(folder)])
            self.assertEqual(list(folder.iterdir()), [])
        self.assertEqual(self.commands, [])
        self.assertEqual(self.events, [])

    def test_cancelled_projects_folder_dialog_emits_its_own_event(
        self,
    ) -> None:
        """Cancelling Browse unblocks setup without changing any folder."""

        window = importlib.import_module("kilin.gui.window")
        with patch.object(window, "QFileDialog") as picker:
            picker.getExistingDirectory.return_value = ""
            self.bridge.chooseProjectsFolder()
        self.assertEqual(
            json.loads(self.events[-1]),
            {"event": "projects_folder_cancelled"},
        )
        self.assertEqual(self.commands, [])

    def test_failed_projects_folder_save_reports_recoverable_event(
        self,
    ) -> None:
        """A preference failure must not kill the running GUI engine."""

        window = importlib.import_module("kilin.gui.window")
        fake = MagicMock()
        with patch.object(
            window, "write_defaults", side_effect=OSError("read-only")
        ):
            window.ChatWindow._set_projects_folder(fake, "")
        fake.process.kill.assert_not_called()
        fake._process_finished.assert_not_called()
        emitted = json.loads(fake.bridge.event.emit.call_args.args[0])
        self.assertEqual(emitted["event"], "projects_folder_failed")
        self.assertIn("read-only", emitted["message"])

    def test_accepting_the_terms_saves_the_current_version(self) -> None:
        """Confirm only a persisted current-version agreement."""

        window = importlib.import_module("kilin.gui.window")
        with patch.object(window, "write_defaults") as write:
            self.bridge.acceptTerms("an outdated version")
            write.assert_not_called()
            self.assertEqual(self.commands, [])
            self.bridge.acceptTerms(window.TERMS_VERSION)
        write.assert_called_once_with(
            {"terms_accepted": window.TERMS_VERSION}
        )
        self.assertEqual(self.commands, [{"action": "readiness"}])
        self.assertEqual([
            json.loads(message) for message in self.events
        ], [{
            "event": "terms_acceptance_failed",
            "version": "an outdated version",
            "reason": "outdated_version",
            "current_version": window.TERMS_VERSION,
            "message": (
                "The terms of use have changed. Review the current "
                "version and accept it again."
            ),
        }, {
            "event": "terms_acceptance_saved",
            "version": window.TERMS_VERSION,
        }])

    def test_terms_write_failures_allow_retry(self) -> None:
        """Do not send readiness for unwritten acceptance."""

        window = importlib.import_module("kilin.gui.window")
        for problem in (OSError("read-only"), ValueError("invalid file")):
            with self.subTest(problem=problem):
                with patch.object(
                    window, "write_defaults", side_effect=problem,
                ):
                    self.bridge.acceptTerms(window.TERMS_VERSION)
                self.assertEqual(self.commands, [])
                event = json.loads(self.events[-1])
                self.assertEqual(event["event"], "terms_acceptance_failed")
                self.assertEqual(event["reason"], "save_failed")
                self.assertEqual(event["version"], window.TERMS_VERSION)
                self.assertIn(str(problem), event["message"])
        with patch.object(window, "write_defaults") as write:
            self.bridge.acceptTerms(window.TERMS_VERSION)
        write.assert_called_once()
        self.assertEqual(self.commands, [{"action": "readiness"}])
        self.assertEqual(
            json.loads(self.events[-1])["event"], "terms_acceptance_saved"
        )

    def test_answer_settings_command_payload(self) -> None:
        """The bridge sends the settings as a command of their own."""

        self.bridge.saveAnswerSettings(json.dumps({"thinking": True}))
        self.assertEqual(self.commands, [
            {"action": "save_answer_settings",
             "settings": {"thinking": True}},
        ])

    def test_correlated_answer_settings_bridge_payload(self) -> None:
        """Unwrap the browser envelope for the engine dispatcher."""

        self.bridge.saveAnswerSettings(json.dumps({
            "settings": {"thinking": False, "temperature": 0.4},
            "request_id": 17,
            "project": "/saved/project",
        }))
        self.assertEqual(self.commands, [{
            "action": "save_answer_settings",
            "settings": {"thinking": False, "temperature": 0.4},
            "request_id": 17,
            "project": "/saved/project",
        }])

    def test_model_generation_bridge_preserves_sparse_request(self):
        """Keep exact integer text and the selected record identity."""

        request = {"operation": "save", "request_id": 4,
                   "project": "/project", "model_id": "group/model",
                   "backend": "mlx", "thinking": True,
                   "revision": "record-revision",
                   "changes": {"seed": "9223372036854775807"},
                   "remove": ["top_k"]}
        self.bridge.modelGenerationSettings(json.dumps(request))
        self.assertEqual(self.commands, [{
            "action": "model_generation_settings", "request": request,
        }])

    def test_copy_text_goes_to_the_system_clipboard(self) -> None:
        """Copy through Qt, since the page may not write the clipboard."""

        clipboard = MagicMock()
        with patch(
            "kilin.gui.window.QGuiApplication.clipboard",
            return_value=clipboard,
        ):
            self.bridge.copyText("Answer [1].")
        clipboard.setText.assert_called_once_with("Answer [1].")
        self.assertEqual(self.commands, [])


if __name__ == "__main__":
    unittest.main()
