"""Test where the plugins of a user are."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.plugins import _paths, plugin_directory


class TestPluginDirectory(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        # This process has captured its directory, so call it uncached.
        self.resolve = plugin_directory.__wrapped__

    def test_own_directory_must_be_absolute(self):
        with patch.dict(os.environ, {"KILIN_PLUGINS_DIR": "relative"}):
            with self.assertRaisesRegex(ValueError, "absolute"):
                self.resolve()
        with patch.dict(os.environ, {"KILIN_PLUGINS_DIR": str(self.root)}):
            self.assertEqual(self.resolve(), self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_each_system_has_its_place(self):
        other = str(self.root / "other")
        for system, variable, value, folder in (
            ("darwin", "XDG_DATA_HOME", other,
             "home/Library/Application Support"),
            ("linux", "XDG_DATA_HOME", "", "home/.local/share"),
            ("linux", "XDG_DATA_HOME", "relative", "home/.local/share"),
            ("linux", "XDG_DATA_HOME", other, "other"),
            ("win32", "LOCALAPPDATA", "", "home/AppData/Local"),
            ("win32", "LOCALAPPDATA", other, "other"),
        ):
            with self.subTest(system=system, value=value), patch.dict(
                os.environ, {"KILIN_PLUGINS_DIR": "", variable: value},
            ), patch.object(_paths.sys, "platform", system), patch.object(
                _paths.Path, "home", return_value=self.root / "home",
            ):
                self.assertEqual(self.resolve(),
                                 self.root / folder / "kilin" / "plugins")


if __name__ == "__main__":
    unittest.main()
