"""Verify in new processes that system tests use nothing of the user's own.

Settings and plugins belong to a process, so every case runs in one of its
own. No model is loaded.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest

from tests.kilin._plugin_support import _SOURCE

_ROOT = Path(__file__).resolve().parents[3]
_START = """
import json, os, sys
from pathlib import Path
from kilin.system_testing.isolation import (
    configure_environment, runtime_inventory,
)

root = Path(sys.argv[1])

def refused(call, *arguments, **options):
    try:
        call(*arguments, **options)
    except (RuntimeError, ValueError) as error:
        return str(error)
    raise AssertionError("This was accepted.")

"""


class TestIsolation(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.workspaces = self.root / "suite" / "workspaces"
        self.workspaces.mkdir(parents=True)
        self.preferences = self.root / "personal.json"
        self.preferences.write_text('{"backend": "torch"}', encoding="utf-8")
        self.plugins = self.root / "personal-plugins"
        self.plugins.mkdir()
        (self.plugins / "marker.txt").write_text("keep", encoding="utf-8")

    def _run(self, script, opened=False):
        """Run a script with the settings of a person, and read its result.

        ``opened`` tells that the script itself reads the user's plugins.
        """
        result = subprocess.run(
            [sys.executable, "-B", "-c", _START + dedent(script),
             str(self.root)], cwd=self.root, env={
                **os.environ, "PYTHONPATH": str(_ROOT),
                "KILIN_PREFERENCES_FILE": str(self.preferences),
                "KILIN_PLUGINS_DIR": str(self.plugins)},
            capture_output=True, encoding="utf-8", timeout=120, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.preferences.read_text(encoding="utf-8"),
                         '{"backend": "torch"}')
        if not opened:
            self.assertEqual([path.name for path in self.plugins.iterdir()],
                             ["marker.txt"])
        return json.loads(result.stdout.splitlines()[-1])

    def _tool(self, name="demo_tool", source=_SOURCE):
        folder = self.root / "plugins" / name
        folder.mkdir(parents=True)
        for file, text in (("__init__.py", source.replace("NAME", name)),
                           ("helper.py", 'word = "word "\n'),
                           ("lazy.py", 'suffix = "end"\n'),
                           ("template.md", "# Template\n")):
            (folder / file).write_text(text, encoding="utf-8")
        return folder

    def test_settings_and_plugins_are_private(self):
        found = self._run("""
            workspaces = root / "suite" / "workspaces"
            early = refused(runtime_inventory, workspaces)
            missing = refused(configure_environment, root / "nothing")
            configure_environment(workspaces)
            paths = {name: os.environ[name] for name in (
                "KILIN_PREFERENCES_FILE", "KILIN_PLUGINS_DIR",
                "KILIN_WORKSPACES_DIR")}
            configure_environment(str(workspaces))
            assert all(os.environ[name] == paths[name] for name in paths)
            other = refused(configure_environment, root)
            more = refused(configure_environment, workspaces,
                           plugins=[root / "tool"])
            inventory = runtime_inventory(root / "suite")
            os.environ["KILIN_PLUGINS_DIR"] = str(root)
            changed = refused(configure_environment, workspaces)
            print(json.dumps([paths, inventory, [
                early, missing, other, more, changed]]))
        """)
        paths, inventory, errors = found
        self.assertEqual(paths["KILIN_WORKSPACES_DIR"], str(self.workspaces))
        for name in ("KILIN_PREFERENCES_FILE", "KILIN_PLUGINS_DIR"):
            self.assertFalse(Path(paths[name]).is_relative_to(self.root))
            # The folder goes with the process.
            self.assertFalse(Path(paths[name]).parent.exists())
        self.assertEqual(inventory["preferences"]["backend"], "auto")
        self.assertEqual(inventory["suite_source"]["path"],
                         str(self.root / "suite"))
        self.assertEqual(inventory["versions"]["installed"], [])
        for error, text in zip(errors, (
                "configure_environment first", "No folder with workspaces",
                "Restart the kernel", "Restart the kernel",
                "Restart the kernel"), strict=True):
            self.assertIn(text, error)

    def test_no_file_is_open_when_the_folder_goes(self):
        # Windows would keep the folder, other systems do not mind.
        opened, exists = self._run("""
            from kilin.plugins import _lifecycle
            from kilin.system_testing import isolation

            configure_environment(root / "suite" / "workspaces")
            runtime_inventory(root / "suite")
            opened = [_lifecycle._LEASE_FD is not None]
            isolation._remove_folder()
            opened.append(_lifecycle._LEASE_FD is not None)
            print(json.dumps([opened, Path(
                os.environ["KILIN_PLUGINS_DIR"]).parent.exists()]))
        """)
        self.assertEqual(opened, [True, False])
        self.assertFalse(exists)

    def test_plugins_of_the_suite_are_installed(self):
        folder = self._tool()
        (folder / ".DS_Store").write_text("Finder", encoding="utf-8")
        before = sorted(folder.iterdir())
        definition = self.root / "plugins" / "demo-type.json"
        definition.write_text(json.dumps({
            "version": "0.1.0", "schema_version": 2,
            "display_name": "Demo", "description": "A demonstration.",
            "extensions": [".txt"], "max_file_bytes": 4096,
            "retrieval_instruction": "Find it.", "system_prompt": "Help.",
            "history": {"exclude_disliked_answers": True},
            "conversation_memory": {
                "enabled": False, "questions": "all", "answers": "selected",
                "max_hits": 4, "max_tokens": 2000},
            "default_intent": "repeat", "intents": {"repeat": {
                "description": "Repeat.",
                "tool": {"name": "demo_tool", "count": 2}}},
        }), encoding="utf-8")
        versions = self._run("""
            workspaces = root / "suite" / "workspaces"
            configure_environment(workspaces, plugins=(
                root / "plugins" / "demo_tool",
                root / "plugins" / "demo-type.json"))
            versions = runtime_inventory(root)["versions"]
            store = Path(os.environ["KILIN_PLUGINS_DIR"]).rglob("*")
            versions["files"] = [path.name for path in store]
            print(json.dumps(versions))
        """)
        # Only the files of the tool count for its fingerprint.
        self.assertIn("lazy.py", versions["files"])
        self.assertNotIn(".DS_Store", versions["files"])
        self.assertEqual(sorted(folder.iterdir()), before)
        self.assertEqual(versions["errors"], {})
        self.assertEqual(versions["pending"], [])
        self.assertEqual(
            [(row["name"], row["version"], row["available"])
             for row in versions["tools"] if row["origin"] == "user"],
            [("demo_tool", "1.2.3", True)])
        self.assertEqual([row["type_id"] for row in versions["project_types"]
                          if row["origin"] == "user"], ["demo-type"])

    def test_plugins_cannot_come_too_late_or_be_broken(self):
        self._tool("broken", "raise SystemExit")
        errors = self._run("""
            workspaces = root / "suite" / "workspaces"
            broken = refused(configure_environment, workspaces,
                             plugins=[root / "plugins" / "broken"])
            import kilin
            kilin.version_info()
            print(json.dumps([broken, refused(
                configure_environment, workspaces)]))
        """, opened=True)
        self.assertIn("could not be installed", errors[0])
        self.assertIn("read the plugins of this computer already", errors[1])


if __name__ == "__main__":
    unittest.main()
