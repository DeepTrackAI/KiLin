"""Verify platform Documents defaults and explicit project selection.

The tests emulate installed KíLín on each operating system, without
creating a GUI or changing the actual user's project files.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from kilin.gui import _paths
from kilin.gui.engine import ChatEngine


class TestInstalledWorkspacePaths(unittest.TestCase):
    """Resolve current defaults without searching former project folders."""

    def setUp(self) -> None:
        """Isolate filesystem paths and environment for each test."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.home = self.root / "home"
        self.home.mkdir()
        self.home_patch = patch.object(
            _paths.Path, "home", return_value=self.home
        )
        self.home_patch.start()
        self.addCleanup(self.home_patch.stop)
        self.env_patch = patch.dict(os.environ, {}, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.checkout_patch = patch.object(
            _paths, "_development_checkout", return_value=None
        )
        self.checkout_patch.start()
        self.addCleanup(self.checkout_patch.stop)

    def _existing_project(self, root: Path) -> Path:
        """Create a project fixture in an explicitly supplied directory.

        Parameters
        ----------
        root: pathlib.Path
            Projects directory to populate.

        Returns
        -------
        pathlib.Path
            The created project profile.

        """

        project = root / "existing"
        (project / "sources").mkdir(parents=True)
        profile = project / "profile.ini"
        profile.write_text(
            "[project]\ntype_id = code\nsource = sources\n",
            encoding="utf-8",
        )
        return profile

    def test_linux_localized_documents_uses_xdg_user_dirs(self) -> None:
        """Use a configured Documents directory, not its English name."""

        config = self.home / ".config"
        config.mkdir()
        (config / "user-dirs.dirs").write_text(
            'XDG_DESKTOP_DIR="$HOME/Desktop"\n'
            'XDG_DOCUMENTS_DIR="$HOME/Dokumente und Texte"\n',
            encoding="utf-8",
        )
        with patch.object(_paths.sys, "platform", "linux"):
            expected = self.home / "Dokumente und Texte/KíLín"
            self.assertEqual(_paths.standard_workspace_directory(), expected)
        self.assertFalse(expected.exists())

    def test_linux_absolute_xdg_and_invalid_fallback(self) -> None:
        """Use an absolute registered path, not relative shell syntax."""

        config = self.root / "config"
        config.mkdir()
        document_root = self.root / "Documents on data disk"
        path = config / "user-dirs.dirs"
        with (
            patch.object(_paths.sys, "platform", "linux"),
            patch.dict(os.environ, {"XDG_CONFIG_HOME": str(config)}),
        ):
            path.write_text(
                f'XDG_DOCUMENTS_DIR="{document_root}"\n',
                encoding="utf-8",
            )
            self.assertEqual(
                _paths.standard_workspace_directory(),
                document_root / "KíLín",
            )
            path.write_text(
                'XDG_DOCUMENTS_DIR="relative/Dokumente"\n',
                encoding="utf-8",
            )
            self.assertEqual(
                _paths.standard_workspace_directory(),
                self.home / "Documents/KíLín",
            )

    def test_windows_redirected_documents_uses_shell_folder(self) -> None:
        """Honor Documents redirection such as OneDrive via the registry."""

        document_root = self.home / "OneDrive/Documents"
        registry = MagicMock()
        registry.HKEY_CURRENT_USER = object()
        registry.REG_SZ = 1
        registry.REG_EXPAND_SZ = 2
        registry.QueryValueEx.return_value = ("%USERPROFILE%/OneDrive", 2)
        registry.ExpandEnvironmentStrings.return_value = str(document_root)
        with (
            patch.object(_paths.sys, "platform", "win32"),
            patch.dict(sys.modules, {"winreg": registry}),
        ):
            self.assertEqual(
                _paths.standard_workspace_directory(),
                document_root / "KíLín",
            )
            registry.OpenKey.assert_called_once()
            registry.QueryValueEx.assert_called_once()
            registry.QueryValueEx.side_effect = OSError("unavailable")
            self.assertEqual(
                _paths.standard_workspace_directory(),
                self.home / "Documents/KíLín",
            )

    def test_former_defaults_are_not_scanned_or_modified(self) -> None:
        """Use current Documents paths without discovering old projects."""

        former = {
            "darwin": self.home / "Library/Application Support/kilin",
            "win32": self.home / "AppData/Local/kilin",
            "linux": self.home / ".local/share/kilin",
        }
        expected = self.home / "Documents/KíLín"
        for platform, base in former.items():
            with self.subTest(platform=platform):
                profile = self._existing_project(base / "workspaces")
                contents = profile.read_bytes()
                with (
                    patch.object(_paths.sys, "platform", platform),
                    patch.dict(sys.modules, {"winreg": None}),
                    patch.object(Path, "iterdir", side_effect=AssertionError(
                        "Project folders must not be scanned by resolution."
                    )),
                ):
                    self.assertEqual(
                        _paths.standard_workspace_directory(), expected
                    )
                    self.assertEqual(
                        _paths.default_workspace_directory(), expected
                    )
                self.assertEqual(profile.read_bytes(), contents)
                self.assertFalse(expected.exists())

    def test_explicit_previous_folder_remains_usable(self) -> None:
        """A chosen former location is an ordinary saved projects folder."""

        root = self.home / "Library/Application Support/kilin/workspaces"
        profile = self._existing_project(root)
        contents = profile.read_bytes()
        with (
            patch.object(_paths.sys, "platform", "darwin"),
            patch.object(_paths, "saved_workspace_folder",
                         return_value=str(root)),
        ):
            selected = _paths.default_workspace_directory()
            self.assertEqual(selected, root)
        events: list[dict[str, object]] = []
        engine = ChatEngine(selected, events.append)
        engine.list_saved_projects("")
        self.assertEqual(events[-1]["event"], "projects")
        self.assertEqual(
            [item["name"] for item in events[-1]["projects"]],
            ["existing"],
        )
        self.assertEqual(profile.read_bytes(), contents)


if __name__ == "__main__":
    unittest.main()
