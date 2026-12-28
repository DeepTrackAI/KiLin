"""Test the check of a package, without and with the separate process."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import plugins
from kilin.plugins import _discovery, _validation
from tests.kilin._plugin_support import _SOURCE


class TestToolValidation(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.tool = self.root / "a_tool"
        self.tool.mkdir()
        self.initial = self.tool / "__init__.py"
        self.initial.write_text(_SOURCE.replace('"NAME"', '"a_tool"'),
                                encoding="utf-8")
        for name, text in (("helper.py", 'word = "a"'),
                           ("lazy.py", 'suffix = "!"'),
                           ("template.md", "# Report")):
            (self.tool / name).write_text(text, encoding="utf-8")

    def _error(self, path=None):
        """Check the files only, and return what is wrong."""
        info = plugins.validate_tool(path or self.tool)
        self.assertFalse(info.runtime_checked)
        self.assertFalse(info.available)
        return info.error

    def test_layout_and_files_are_checked_without_running_them(self):
        self.assertIsNone(self._error())
        for name, message in (("A-tool", "Invalid tool package ID"),
                              ("missing", "Expected a regular plugin dir"),
                              ("find_fact", "is already registered")):
            path = self.root / name
            if name != "missing":
                path.mkdir()
                (path / "__init__.py").write_text("", encoding="utf-8")
            with self.subTest(name=name):
                self.assertIn(message, self._error(path))
        defaults = self.tool / "defaults.json"
        for content, message in (("[]", "must contain a JSON object"),
                                 ('{"a": NaN}', "ValueError"),
                                 ('{"a": 1, "a": 2}', "Repeated keys")):
            with self.subTest(content=content):
                defaults.write_text(content, encoding="utf-8")
                self.assertIn(message, self._error())
        defaults.unlink()
        (self.tool / "broken.py").write_text("def", encoding="utf-8")
        self.assertIn("SyntaxError", self._error())
        self.initial.unlink()
        self.assertIn("Missing regular package initializer", self._error())
        with self.assertRaisesRegex(TypeError, "must be a boolean"):
            plugins.validate_tool(self.tool, trusted=1)
        with self.assertRaisesRegex(TypeError, "must be a boolean"):
            plugins.validate_project_type(self.tool, bind_tools=1)

    def test_a_type_cannot_have_the_name_of_a_bundled_one(self):
        info = plugins.validate_project_type(self.root / "literature.json")
        self.assertIn("'literature' is already registered", info.error)

    def test_links_in_a_package_are_refused(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        for link, target, message in (
            (self.tool / "folder", elsewhere, "Linked plugin directory"),
            (self.tool / "file.md", self.initial, "Invalid plugin file"),
            (self.root / "linked", self.tool, "regular plugin directory"),
        ):
            with self.subTest(link=link.name):
                try:
                    link.symlink_to(target, target.is_dir())
                except (NotImplementedError, OSError) as error:
                    self.skipTest(f"Symbolic links unavailable: {error}")
                self.assertIn(message, self._error(
                    link if link.parent == self.root else self.tool))
                link.unlink()

    def test_digest_ignores_what_python_writes(self):
        before = _discovery._package_digest(self.tool)
        for path in (self.tool / "__pycache__" / "helper.pyc",
                     self.tool / "helper.pyc", self.tool / "helper.pyo"):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"compiled")
        self.assertEqual(_discovery._package_digest(self.tool), before)
        (self.tool / "helper.py").rename(self.tool / "other.py")
        self.assertNotEqual(_discovery._package_digest(self.tool), before)
        with patch.object(_discovery.os, "walk",
                          side_effect=lambda folder, onerror: onerror(
                              PermissionError("denied"))):
            self.assertIn("denied", self._error())

    def _run(self, action):
        """Validate with a stand-in for the separate process."""
        def run(command, **options):
            self.assertEqual(command[-2], str(self.tool))
            self.assertNotEqual(options["env"]["KILIN_PLUGINS_DIR"],
                                os.environ.get("KILIN_PLUGINS_DIR"))
            status = action(Path(command[-1]))
            return subprocess.CompletedProcess(command, status or 0)

        with patch.object(_validation.subprocess, "run", side_effect=run):
            return plugins.validate_tool(self.tool, trusted=True)

    def test_every_end_of_the_separate_process_is_reported(self):
        def result(output, **changes):
            with patch.dict(sys.modules), patch.object(
                sys, "meta_path", list(sys.meta_path),
            ):
                _validation._worker(self.tool, output)
            data = json.loads(output.read_text(encoding="utf-8"))
            output.write_text(json.dumps(data | changes), encoding="utf-8")

        def stopped(_):
            raise subprocess.TimeoutExpired("python", 30)

        for action, message in (
            (result, None), (lambda output: None, "did not return a result"),
            (lambda output: 3, "exit status 3"), (stopped, "exceeded 30 sec"),
            (lambda output: result(output, sha256="0"),
             "changed during validation"),
            (lambda output: result(output, error="No descriptor"),
             "No descriptor"),
            (lambda output: result(output, more=1), "TypeError"),
        ):
            with self.subTest(message=message):
                info = self._run(action)
                self.assertTrue(info.runtime_checked)
                self.assertEqual(info.available, message is None)
                if message is not None:
                    self.assertIn(message, info.error)

    def test_packages_are_loaded_once_and_from_source(self):
        name = "kilin.plugins._user_a_tool"
        # Written before the package is loaded: Python remembers the files of
        # a folder until its time changes, and two quick changes can have the
        # same time.
        (self.tool / "compiled.pyc").write_bytes(b"")
        with patch.dict(sys.modules), patch.object(
            sys, "meta_path", list(sys.meta_path),
        ):
            module = _discovery._load_user_package(self.tool)
            self.assertEqual(module.PLUGIN.name, "a_tool")
            with self.assertRaisesRegex(ValueError, "already loaded"):
                _discovery._load_user_package(self.tool)
            finder = _discovery._FINDER
            with self.assertRaisesRegex(ImportError, "are reserved"):
                finder.find_spec(f"{name}.__pycache__.helper",
                                 [str(self.tool)])
            with self.assertRaisesRegex(ImportError, "source modules"):
                finder.find_spec(f"{name}.compiled", [str(self.tool)])
            _discovery._discard_user_package("a_tool")
            self.assertNotIn(name, sys.modules)


if __name__ == "__main__":
    unittest.main()
