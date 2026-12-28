"""Check how the window talks to the engine's process and restarts it.

The tests need PySide6, but no Qt application: the window and its process are
stand-ins. ``test_window__shutdown.py`` has the end of the application.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

from tests.kilin.gui._window_support import stand_in, window_module


class _WindowFixture(unittest.TestCase):
    """The methods of the window, called with a stand-in for it."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.window = window_module()

    def setUp(self) -> None:
        self.fake = stand_in(self.window)

    def _call(self, name, *arguments):
        return getattr(self.window.ChatWindow, name)(self.fake, *arguments)

    def _sent(self) -> list[dict]:
        """Events that the page got."""
        return [json.loads(item.args[0]) for item
                in self.fake.bridge.event.emit.call_args_list]


class TestCommands(_WindowFixture):

    def test_commands_wait_for_the_process(self) -> None:
        self.fake = stand_in(self.window, running=False)
        self._call("_send_command", {"action": "readiness"})
        self.fake._start_engine.assert_called_once_with()
        self.fake._send_pending.assert_not_called()
        self.assertEqual(self.fake._pending, [{"action": "readiness"}])

    def test_one_line_for_each_command_in_order(self) -> None:
        self.fake._pending = [{"action": "ask", "question": "Älg\n?"},
                              {"action": "close"}]
        self._call("_send_pending")
        lines = [item.args[0] for item
                 in self.fake.process.write.call_args_list]
        self.assertEqual([line.count(b"\n") for line in lines], [1, 1])
        self.assertEqual([json.loads(line) for line in lines], [
            {"action": "ask", "question": "Älg\n?"}, {"action": "close"}])
        self.assertEqual(self.fake._pending, [])

    def test_running_engine_gets_the_command_at_once(self) -> None:
        self._call("_send_command", {"action": "readiness"})
        self.fake._send_pending.assert_called_once_with()
        self.fake._start_engine.assert_not_called()

    def test_engine_starts_with_empty_buffers(self) -> None:
        self.fake._stdout.extend(b"half a li")
        self.fake._stderr.extend(b"old")
        self._call("_start_engine")
        self.assertEqual((self.fake._stdout, self.fake._stderr), (b"", b""))
        program, arguments = self.fake.process.start.call_args.args
        self.assertEqual(program, self.window.sys.executable)
        self.assertEqual(arguments, ["-m", "kilin.gui.engine"])


class TestEvents(_WindowFixture):

    def _read(self, *parts: bytes) -> list[dict]:
        self.fake.process.readAllStandardOutput.side_effect = list(parts)
        for _ in parts:
            self._call("_read_events")
        return self._sent()

    def test_line_can_come_in_parts(self) -> None:
        text = json.dumps({"event": "status", "message": "Älg"},
                          ensure_ascii=False).encode() + b"\n"
        self.assertEqual(self._read(text[:30], text[30:37]), [])
        self.assertEqual(self._read(text[37:] + b'{"event": "cl'),
                         [{"event": "status", "message": "Älg"}])
        self.assertEqual(self.fake._stdout, b'{"event": "cl')

    def test_other_lines_are_left_out(self) -> None:
        self.assertEqual(self._read(
            b'warning\n\xff\xfe\n[1]\n{"action": "ask"}\n'
            b'{"event": "status"}\n'), [{"event": "status"}])

    def test_end_of_an_answer_stops_the_timer(self) -> None:
        self._read(b'{"event": "answer_delta"}\n')
        self.fake._cancel_timer.stop.assert_not_called()
        for name in ("answered", "answer_cancelled", "error"):
            self.fake._cancel_timer.stop.reset_mock()
            self._read(json.dumps({"event": name}).encode() + b"\n")
            self.fake._cancel_timer.stop.assert_called_once_with()

    def test_new_project_until_it_is_open(self) -> None:
        created = b'{"event": "project_created", "workspace": "/new"}\n'
        for name in ("opened", "error", "workspace_conflict"):
            with self.subTest(event=name):
                self._read(created)
                self.assertEqual(self.fake._unopened_project, Path("/new"))
                self._read(json.dumps({"event": name}).encode() + b"\n")
                self.assertIsNone(self.fake._unopened_project)
        self._read(b'{"event": "project_created", "workspace": 5}\n')
        self.assertIsNone(self.fake._unopened_project)

    def test_event_with_damaged_turns_still_reaches_the_page(self) -> None:
        self.fake.bridge._capture_reference_event.side_effect = KeyError(
            "turns")
        self.assertEqual(self._read(b'{"event": "opened"}\n'),
                         [{"event": "opened"}])
        self.fake.bridge._invalidate_reference.assert_called_once_with()
        self.assertIsInstance(self.fake.bridge._preview_turns,
                              self.window._PreviewTurns)

    def test_nothing_arrives_after_stop(self) -> None:
        self.fake._stopping = True
        self.assertEqual(self._read(b'{"event": "answered"}\n'), [])

    def test_diagnostics_are_bounded(self) -> None:
        self.fake.process.readAllStandardError.side_effect = [
            b"a" * 65_536, b"end"]
        self._call("_read_diagnostics")
        self._call("_read_diagnostics")
        self.assertEqual(len(self.fake._stderr), 65_536)
        self.assertTrue(self.fake._stderr.endswith(b"aend"))


class TestUnexpectedEnd(_WindowFixture):

    def _finish(self, *arguments) -> dict:
        self._call("_process_finished", *arguments)
        self.fake._start_engine.assert_called_once_with()
        # The page is told when the new engine runs.
        self.assertEqual(self._sent(), [])
        self._call("_process_started")
        self._call("_process_started")
        (event,) = self._sent()
        return event

    def test_exit_code_and_last_line_of_the_diagnostics(self) -> None:
        self.fake._stderr.extend(
            b"Traceback\n" + b"x" * 2000 + b"MemoryError\n\n")
        event = self._finish(3, self.window.QProcess.ExitStatus.NormalExit)
        self.assertEqual((event["event"], event["exit_code"]),
                         ("backend_restarted", 3))
        self.assertIn("exited with code 3", event["message"])
        self.assertEqual(len(event["diagnostic"]), 1000)
        self.assertTrue(event["diagnostic"].endswith("xMemoryError"))

    def test_crash_without_diagnostics(self) -> None:
        event = self._finish(9, self.window.QProcess.ExitStatus.CrashExit)
        self.assertIn("crashed", event["message"])
        self.assertEqual(event["diagnostic"], "")

    def test_code_of_the_process_without_arguments(self) -> None:
        self.fake.process.exitCode.return_value = 5
        self.assertEqual(self._finish()["exit_code"], 5)
        self.fake.bridge._clear_reference_project.assert_called_with()

    def test_error_of_the_process(self) -> None:
        self.fake.process.errorString.return_value = "Not found"
        self._call("_process_error", None)
        self.assertEqual(self._sent(),
                         [{"event": "error", "message": "Not found"}])
        # Qt also reports an error when the window itself kills the process.
        for name in ("_closing", "_stopping", "_switching_folder"):
            setattr(self.fake, name, True)
            self._call("_process_error", None)
            setattr(self.fake, name, False)
        self.assertEqual(len(self._sent()), 1)


class TestStop(_WindowFixture):

    def test_stop_kills_the_process_once(self) -> None:
        self.fake._pending = [{"action": "ask"}]
        self.fake.process.processId.return_value = 41
        self._call("_stop_operation")
        self._call("_stop_operation")
        self.fake.process.kill.assert_called_once_with()
        self.assertEqual((self.fake._pending, self.fake._stopped_pid),
                         ([], 41))
        self.fake._process_finished.assert_not_called()

    def test_stop_without_a_process(self) -> None:
        self.fake = stand_in(self.window, running=False)
        self.fake.process.processId.return_value = 0
        self._call("_stop_operation")
        self.fake.process.kill.assert_not_called()
        self.fake._process_finished.assert_called_once_with()

    def test_page_is_told_what_is_left_of_a_new_project(self) -> None:
        for removed, preserved in (([], []), (["/a"], []), ([], ["/b"])):
            with self.subTest(removed=removed, preserved=preserved):
                self.fake.bridge.event.emit.reset_mock()
                self.fake._stopping = True
                self.fake._cleanup_stopped_creation.return_value = (
                    removed, preserved)
                self._call("_process_finished")
                self.assertEqual(self._sent(), [{
                    "event": "stopped",
                    **({"removed_projects": removed} if removed else {}),
                    **({"preserved_projects": preserved}
                       if preserved else {})}])
                self.assertFalse(self.fake._stopping)

    def test_unreadable_folder_is_reported_as_kept(self) -> None:
        with patch.object(self.window, "cleanup_stopped_creation",
                          side_effect=PermissionError("no")), \
                patch.object(self.window, "default_workspace_directory",
                             return_value=Path("/projects")):
            self.fake._unopened_project = Path("/projects/new")
            self.assertEqual(
                self._call("_cleanup_stopped_creation"),
                ([], [str(Path("/projects/new"))]))
            self.assertIsNone(self.fake._unopened_project)
            self.assertEqual(self._call("_cleanup_stopped_creation"),
                             ([], []))


class TestSettingsOfTheWindow(_WindowFixture):

    def setUp(self) -> None:
        super().setUp()
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve() / "KíLín" / "projects"

    def test_new_projects_folder_restarts_the_engine(self) -> None:
        self.fake._pending = [{"action": "settings"}]
        with patch.object(self.window, "write_defaults") as write:
            self._call("_set_projects_folder", str(self.folder))
        self.assertTrue(self.folder.is_dir())
        write.assert_called_once_with({"workspace_folder": str(self.folder)})
        self.assertEqual(self.fake._pending, [])
        self.fake.process.kill.assert_called_once_with()
        # The end of the old process is not reported as an error.
        self.assertTrue(self.fake._switching_folder)
        self._call("_process_finished", 9)
        self.assertFalse(self.fake._switching_folder)
        self.fake._start_engine.assert_called_once_with()
        self.fake.bridge.requestProjectsFolder.assert_called_once_with()
        self.assertIsNone(self.fake._recovery_event)

    def test_new_projects_folder_before_the_engine_runs(self) -> None:
        self.fake = stand_in(self.window, running=False)
        with patch.object(self.window, "write_defaults"):
            self._call("_set_projects_folder", "")
        self.fake.process.kill.assert_not_called()
        self.fake._process_finished.assert_called_once_with()

    def test_folder_that_cannot_be_used(self) -> None:
        self.folder.parent.mkdir(parents=True)
        self.folder.write_text("a file", encoding="utf-8")
        with patch.object(self.window, "write_defaults") as write:
            self._call("_set_projects_folder", str(self.folder))
        write.assert_not_called()
        (event,) = self._sent()
        self.assertEqual(event["event"], "projects_folder_failed")
        self.assertIn("Could not save the projects folder",
                      event["message"])
        self.assertFalse(self.fake._switching_folder)
        self.fake.process.kill.assert_not_called()

    def test_appearance_is_kept(self) -> None:
        for mode, expected in (("dark", "dark"), ("other", "system")):
            with patch.object(self.window, "write_defaults") as write:
                self._call("_set_appearance", mode)
            write.assert_called_once_with({"appearance": expected})
            self.assertEqual(self.fake._appearance, expected)
        with patch.object(self.window, "write_defaults",
                          side_effect=PermissionError("no")):
            self._call("_set_appearance", "light")
        self.assertEqual(self.fake._appearance, "light")
        self.assertEqual(self.fake._update_icon.mock_calls, [call()] * 3)

    def test_icon_follows_the_appearance(self) -> None:
        schemes = self.window.Qt.ColorScheme
        for mode, scheme, name in (
            ("dark", schemes.Light, "kilin-dark.png"),
            ("light", schemes.Dark, "kilin-light.png"),
            ("system", schemes.Dark, "kilin-dark.png"),
            ("system", schemes.Light, "kilin-light.png"),
        ):
            with self.subTest(mode=mode, scheme=scheme), \
                    patch.object(self.window, "QGuiApplication") as app, \
                    patch.object(self.window, "QIcon") as icon:
                app.styleHints().colorScheme.return_value = scheme
                self.fake._appearance = mode
                self._call("_update_icon")
                self.assertEqual(Path(icon.call_args.args[0]).name, name)
                self.fake.setWindowIcon.assert_called_with(icon.return_value)
                app.setWindowIcon.assert_called_with(icon.return_value)

    def test_missing_icon_keeps_the_default(self) -> None:
        self.fake._appearance = "light"
        with patch.object(self.window, "ICONS", self.folder):
            self._call("_update_icon")
        self.fake.setWindowIcon.assert_not_called()


if __name__ == "__main__":
    unittest.main()
