"""Verify the desktop window's passkey activation.

Tests check the passkey, the activation record and the launch gate in
``kilin.gui.app.main`` without Qt or real user files. The dialog itself runs
in a process of its own, where PySide6 is installed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch

from kilin.gui import _activation
from kilin.gui._activation import (
    PASSKEY_DIGEST,
    activated,
    activation_record,
    ask_passkey,
    passkey_digest,
    remember_activation,
)
from kilin.plugins import PluginManagementError, _lifecycle

# Answer the dialog like a user would, and print what it shows.
_DIALOG = """
import json
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication, QDialog, QLabel, QLineEdit, QPushButton,
)
from kilin.gui import _activation

_activation.PASSKEY_DIGEST = _activation.passkey_digest("Test Key")
application, seen = QApplication([]), []

def find(kind, text=None):
    dialog = next(item for item in application.topLevelWidgets()
                  if isinstance(item, QDialog) and item.isVisible())
    return [item for item in dialog.findChildren(kind)
            if text in (None, item.text())]

def quit_dialog():
    find(QPushButton, "Quit")[0].click()

def activate():
    for typed in ("another", " test KEY"):
        field = find(QLineEdit)[0]
        field.setText(typed)
        find(QPushButton, "Activate")[0].click()
        if typed == "another":
            seen.append([find(QLabel)[-1].text(), field.selectedText()])

for answer in (quit_dialog, activate, None):
    if answer is not None:
        QTimer.singleShot(0, answer)
    seen.append([_activation.ask_passkey(), _activation.activated()])
print(json.dumps(seen))
"""


class TestPasskey(unittest.TestCase):
    """Accept a passkey however it is typed, and nothing else.

    The tests use their own passkey: the real one is not in the code.

    """

    def test_case_and_spaces_do_not_matter(self) -> None:
        digest = passkey_digest("Test Key")
        for typed in ("test key", "  TEST KEY \n"):
            self.assertEqual(passkey_digest(typed), digest)

    def test_other_passkeys_are_rejected(self) -> None:
        digest = passkey_digest("Test Key")
        for typed in ("", "Test", "TestKey", "Test Key 2"):
            self.assertNotEqual(passkey_digest(typed), digest)

    def test_shipped_digest_is_valid_or_disabled(self) -> None:
        self.assertRegex(PASSKEY_DIGEST, r"^(?:[0-9a-f]{64})?$")
        self.assertRegex(_activation.PASSKEY_SALT, r"^[0-9a-f]{32}$")


class TestActivationRecord(unittest.TestCase):
    """Remember an activation beside the user's preferences."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.record = self.folder / "kilin" / "activation.json"

    def test_record_sits_beside_preferences(self) -> None:
        preferences = self.folder / "custom" / "preferences.json"
        with patch.dict(
            "os.environ", {"KILIN_PREFERENCES_FILE": str(preferences)}
        ):
            self.assertEqual(
                activation_record(), preferences.with_name("activation.json")
            )

    def test_remembered_activation_is_kept(self) -> None:
        self.assertFalse(activated(self.record))
        self.assertTrue(remember_activation(self.record))
        self.assertTrue(activated(self.record))
        self.assertEqual(
            json.loads(self.record.read_text(encoding="utf-8")),
            {"digest": PASSKEY_DIGEST},
        )

    def test_other_or_broken_records_ask_again(self) -> None:
        self.record.parent.mkdir(parents=True)
        for text in ('{"digest": "old"}', "not json", "[]", ""):
            self.record.write_text(text, encoding="utf-8")
            self.assertFalse(activated(self.record), text)

    def test_unwritable_record_is_not_an_error(self) -> None:
        blocker = self.folder / "file"
        blocker.write_text("", encoding="utf-8")
        self.assertFalse(remember_activation(blocker / "activation.json"))

    def test_activated_account_sees_no_dialog(self) -> None:
        with patch.object(_activation, "activated", return_value=True):
            self.assertTrue(ask_passkey())  # PySide6 is never imported.

    def test_empty_digest_asks_no_one(self) -> None:
        with patch.object(_activation, "PASSKEY_DIGEST", ""), \
                patch.object(_activation, "activated", return_value=False):
            self.assertTrue(ask_passkey())


@unittest.skipUnless(
    importlib.util.find_spec("PySide6"), "PySide6 is not installed")
class TestPasskeyDialog(unittest.TestCase):
    """Ask until the passkey is right, or until the user quits."""

    def test_quit_wrong_and_right_passkey(self) -> None:
        with TemporaryDirectory() as temporary:
            result = subprocess.run(
                [sys.executable, "-c", _DIALOG], capture_output=True,
                text=True, encoding="utf-8", timeout=120, check=False,
                cwd=Path(__file__).resolve().parents[3],
                env={**os.environ, "QT_QPA_PLATFORM": "offscreen",
                     "KILIN_PREFERENCES_FILE": str(
                         Path(temporary) / "preferences.json")})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout.splitlines()[-1]), [
            [False, False],
            [_activation._WRONG, "another"],
            [True, True],
            # The next start asks no more.
            [True, True],
        ])


class TestLaunchGate(unittest.TestCase):
    """Ask before the window is built, and stop when the user quits."""

    def _main(
        self,
        accepted: bool,
        *,
        startup_error: Exception | None = None,
    ) -> tuple[int, MagicMock]:
        """Exercise the launch gate without acquiring a real runtime lease."""

        window = MagicMock()
        qt = SimpleNamespace(
            QApplication=MagicMock(), QMessageBox=MagicMock()
        )
        qt.QApplication.return_value.exec.return_value = 7
        modules = {
            "PySide6": SimpleNamespace(),
            "PySide6.QtWidgets": qt,
            "kilin.gui.window": SimpleNamespace(ChatWindow=window),
        }
        from kilin.gui import app

        # Observe startup ordering while keeping the real management store
        # and its process-lifetime locks outside this unit test.
        order = MagicMock()
        with (
            patch.dict(sys.modules, modules),
            patch.object(
                _activation, "ask_passkey", return_value=accepted
            ) as ask,
            patch.object(
                _lifecycle, "_ensure_runtime", side_effect=startup_error
            ) as acquire,
        ):
            order.attach_mock(ask, "ask")
            order.attach_mock(acquire, "acquire")
            order.attach_mock(window, "window")
            code = app.main(["kilin"])
        ask.assert_called_once_with()
        application = qt.QApplication.return_value
        connect = application.aboutToQuit.connect
        critical = qt.QMessageBox.critical
        if accepted and startup_error is None:
            acquire.assert_called_once_with()
            self.assertEqual(order.mock_calls[:3], [
                call.ask(), call.acquire(), call.window(),
            ])
            connect.assert_called_once_with(
                window.return_value._shutdown_engine
            )
            critical.assert_not_called()
            application.exec.assert_called_once_with()
        else:
            connect.assert_not_called()
            application.exec.assert_not_called()
            window.assert_not_called()
            if accepted:
                acquire.assert_called_once_with()
                self.assertEqual(order.mock_calls, [
                    call.ask(), call.acquire(),
                ])
                critical.assert_called_once_with(
                    None, "KíLín plugin startup", str(startup_error)
                )
            else:
                acquire.assert_not_called()
                critical.assert_not_called()
                self.assertEqual(order.mock_calls, [call.ask()])
        return code, window

    def test_quitting_the_dialog_opens_no_window(self) -> None:
        code, window = self._main(accepted=False)
        self.assertEqual(code, 0)
        window.assert_not_called()

    def test_accepted_passkey_opens_the_window(self) -> None:
        code, window = self._main(accepted=True)
        self.assertEqual(code, 7)
        window.return_value.show.assert_called_once_with()

    def test_plugin_startup_failure_opens_no_window(self) -> None:
        """Report lifecycle errors before constructing the desktop window."""

        for error in (
            PluginManagementError("Cannot acquire runtime lease."),
            OSError("Plugin directory is inaccessible."),
            ValueError("Invalid plugin directory."),
        ):
            with self.subTest(error=type(error).__name__):
                code, window = self._main(
                    accepted=True, startup_error=error
                )
                self.assertEqual(code, 1)
                window.assert_not_called()


if __name__ == "__main__":
    unittest.main()
