"""Exercise managed installation and recovery in real process lifetimes.

Every scenario uses a disposable store and deterministic source packages.
No models or Qt are required. Children use the same OS lock protocol as
independent notebook kernels and the desktop's replaceable engine.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from uuid import uuid4

from tests.kilin.test__user_plugins import _SOURCE
from tests.kilin._project_type_support import _type_data

_ROOT = Path(__file__).resolve().parents[2]
_HEADER = '''import sys
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
from kilin import plugins
store = plugins.plugin_directory()
'''
_READ = '''from kilin.tools import registered_tools, ToolRequest, run_tool
from kilin import project_type
plugin = registered_tools()["managed_example"]
def read(expected):
    use = project_type("managed-example").intents["explain"].tool
    result = run_tool(use, ToolRequest("question", "question"), None)
    assert result.answer == expected, result.answer
    assert (plugin.resource_root / "template.md").read_text() == expected
'''


class TestPluginManagement(unittest.TestCase):
    """Verify staging, cohort boundaries and interrupted transactions."""

    def setUp(self):
        temp = TemporaryDirectory(prefix="kilin-management-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.store = self.root / "store"
        self.env = dict(
            os.environ, KILIN_PLUGINS_DIR=str(self.store),
            KILIN_WORKSPACES_DIR=str(self.root / "workspaces"),
            KILIN_PREFERENCES_FILE=str(self.root / "preferences.json"),
        )
        self.drafts = self.root / "drafts"
        self.drafts.mkdir()
        self.tool = self.drafts / "managed_example"
        self.tool.mkdir()
        (self.tool / "__init__.py").write_text(
            _SOURCE.replace('"NAME"', '"managed_example"'), encoding="utf-8"
        )
        self._version("a", "!")
        self.definition = self.drafts / "managed-example.json"
        raw = _type_data()
        raw["schema_version"] = 1
        intent = raw["intents"]["explain"]
        intent["tool"] = {"name": "managed_example", "count": 2}
        intent.pop("system_prompt")
        self.definition.write_text(json.dumps(raw), encoding="utf-8")

    def _version(self, word, suffix):
        (self.tool / "helper.py").write_text(
            f"word = {word!r}\n", encoding="utf-8"
        )
        (self.tool / "lazy.py").write_text(
            f"suffix = {suffix!r}\n", encoding="utf-8"
        )
        (self.tool / "template.md").write_text(word * 2 + suffix,
                                               encoding="utf-8")

    def _command(self, script, *args):
        return [sys.executable, "-B", "-c", _HEADER + script, str(_ROOT),
                *map(str, args)]

    def _run(self, script, *args, status=0):
        result = subprocess.run(
            self._command(script, *args), cwd=self.root, env=self.env,
            capture_output=True, text=True, encoding="utf-8", timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, status,
                         result.stdout + result.stderr)
        return result

    def _stop(self, process):
        if process.poll() is None:
            process.kill()
        if not process.stdout.closed:
            process.communicate(timeout=20)

    def _start(self, script, *args):
        ready = self.root / uuid4().hex
        process = subprocess.Popen(
            self._command(script, ready, *args), cwd=self.root, env=self.env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8",
        )
        self.addCleanup(self._stop, process)
        deadline = monotonic() + 30
        while not ready.exists() and process.poll() is None:
            self.assertLess(monotonic(), deadline, "Child did not start")
            sleep(0.02)
        if not ready.exists():
            out, err = process.communicate(timeout=10)
            self.fail(out + err)
        return process

    def _finish(self, process):
        out, err = process.communicate("continue\n", timeout=30)
        self.assertEqual(process.returncode, 0, out + err)

    def _install(self):
        self._run('''
plugins.install_project_type(Path(sys.argv[1]))
plugins.install_tool(Path(sys.argv[2]), trusted=True)
assert not plugins.list_installed_plugins()
assert len(plugins.pending_changes()) == 2
''', self.definition, self.tool)
        self._run(_READ + 'read("aa!")\n'
                  'assert not plugins.pending_changes()\n')

    def test_install_type_before_tool_and_explicit_trust(self):
        self._run('''
assert not store.exists()
try:
    plugins.install_tool(Path(sys.argv[1]))
except ValueError as error:
    assert "trusted=True" in str(error)
else:
    raise AssertionError("No trust confirmation")
assert not store.exists()
plugins.install_project_type(Path(sys.argv[2]))
assert not plugins.list_installed_plugins()
from kilin import project_type_catalog
info = project_type_catalog()["managed-example"]
assert not info.available and "managed_example" in info.error
assert not plugins.pending_changes()
''', self.tool, self.definition)
        (self.tool / "__pycache__").mkdir()
        (self.tool / "__pycache__" / "cache.pyc").write_bytes(b"cache")
        self._run('''
change = plugins.install_tool(Path(sys.argv[1]), trusted=True)
assert change.action == "install" and len(change.sha256) == 64
assert not (store / "tools" / change.name).exists()
assert plugins.pending_changes() == (change,)
try:
    plugins.install_tool(Path(sys.argv[1]), trusted=True)
except plugins.PluginManagementError:
    pass
else:
    raise AssertionError("Accepted duplicate pending operation")
''', self.tool)
        # Publishing captures a copy, not a reference to the developer draft.
        self._version("b", "?")
        self._run(_READ + '''
read("aa!")
assert not plugins.pending_changes()
assert not (plugin.resource_root / "__pycache__").exists()
assert len(plugins.list_installed_plugins()) == 2
try:
    plugins.install_tool(Path(sys.argv[1]), trusted=True)
except plugins.PluginManagementError:
    pass
else:
    raise AssertionError("Replaced an existing plugin without update")
plugins.update_tool(Path(sys.argv[1]), trusted=True)
plugins.cancel_pending_change("tool", "managed_example")
assert not plugins.pending_changes()
read("aa!")
''', self.tool)

    def test_multiple_readers_and_lazy_resources_survive_update(self):
        self._install()
        # Do not import the lazy helper until after update publication.
        reader = _READ + '''
Path(sys.argv[1]).touch()
input()
read("aa!")
'''
        first = self._start(reader)
        self._version("b", "?")
        self._run('''
plugins.update_tool(Path(sys.argv[1]), trusted=True)
assert len(plugins.pending_changes()) == 1
''', self.tool)
        second = self._start(reader)
        first.kill()
        first.communicate(timeout=20)
        # Starting after a crash must still respect the other reader.
        self._run(_READ + 'read("aa!")\n')
        self._finish(second)
        self._run(_READ + '''
read("bb?")
assert not plugins.pending_changes()
plugins.uninstall_tool("managed_example")
read("bb?")
''')
        self._run('''
from kilin import project_type_catalog
assert not project_type_catalog()["managed-example"].available
assert not plugins.pending_changes()
plugins.uninstall_project_type("managed-example")
''')
        self._run('''
from kilin import project_type_catalog
assert "managed-example" not in project_type_catalog()
assert not plugins.list_installed_plugins()
''')

    def test_desktop_parent_protects_engine_restart(self):
        self._install()
        # Desktop parent owns a lease even before loading any executable.
        parent = self._start('''
from kilin.plugins._lifecycle import _ensure_runtime
from kilin.tools import _registry
_ensure_runtime()
assert _registry._registry is None
Path(sys.argv[1]).touch()
input()
''')
        self._version("b", "?")
        self._run('plugins.update_tool(Path(sys.argv[1]), trusted=True)\n',
                  self.tool)
        for _ in range(2):
            self._run(_READ + 'read("aa!")\n')
        # Run the actual standalone protocol engine with EOF. It must join
        # the parent's cohort, not publish the pending replacement.
        result = subprocess.run(
            [sys.executable, "-B", "-m", "kilin.gui.engine"], input="",
            cwd=_ROOT, env=self.env, capture_output=True, text=True,
            encoding="utf-8", timeout=30, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "", result.stdout)
        self._run(_READ + 'read("aa!")\n')
        self._finish(parent)
        self._run(_READ + 'read("bb?")\n')

    def test_failed_validation_and_copy_leave_installation_intact(self):
        self._install()
        initial = self.tool / "__init__.py"
        original = initial.read_text(encoding="utf-8")
        initial.write_text(original + "\nraise RuntimeError('broken')\n",
                           encoding="utf-8")
        self._run('''
try:
    plugins.update_tool(Path(sys.argv[1]), trusted=True)
except ValueError as error:
    assert "broken" in str(error)
else:
    raise AssertionError("Accepted broken replacement")
assert not plugins.pending_changes()
''', self.tool)
        initial.write_text(original, encoding="utf-8")
        self._run('''
from unittest.mock import patch
from kilin.plugins import _management
def fail_copy(source, payload, **kwargs):
    payload.mkdir()
    (payload / "partial.py").write_text("pass\\n")
    raise OSError("copy failed")
with patch.object(_management.shutil, "copytree", fail_copy):
    try:
        plugins.update_tool(Path(sys.argv[1]), trusted=True)
    except OSError as error:
        assert "copy failed" in str(error)
    else:
        raise AssertionError("Accepted failed copy")
assert not plugins.pending_changes()
assert not list((store / ".management" / "staging").iterdir())
''', self.tool)
        self._run(_READ + 'read("aa!")\n')

    def test_update_recovers_both_rename_commit_boundaries(self):
        self._install()
        for word, suffix, phase in (("b", "?", "backup"),
                                    ("c", ".", "publish")):
            with self.subTest(phase=phase):
                self._version(word, suffix)
                self._run('''
plugins.update_tool(Path(sys.argv[1]), trusted=True)
''', self.tool)
                self._run('''
from unittest.mock import patch
from kilin.plugins._lifecycle import _ensure_runtime
import os
phase = sys.argv[1]
rename = Path.rename
def interrupted(source, target):
    result = rename(source, target)
    if ((phase == "backup" and Path(target).name == "backup")
        or (phase == "publish" and "payload" in source.parts)):
        os._exit(23)
    return result
with patch.object(Path, "rename", interrupted):
    _ensure_runtime()
''', phase, status=23)
                self._run(_READ + f'read({word * 2 + suffix!r})\n'
                          'assert not plugins.pending_changes()\n')

    def test_tampered_pending_payload_rolls_back_and_can_be_canceled(self):
        self._install()
        self._version("b", "?")
        self._run('plugins.update_tool(Path(sys.argv[1]), trusted=True)\n',
                  self.tool)
        op = (self.store / ".management" / "pending" / "tools"
              / "managed_example")
        # Model interruption after backup, followed by damaged staged bytes.
        (self.store / "tools" / "managed_example").rename(op / "backup")
        (op / "payload" / "managed_example" / "helper.py").write_text(
            'word = "tampered"\n', encoding="utf-8"
        )
        self._run(_READ + '''
read("aa!")
change, = plugins.pending_changes()
assert "changed after validation" in change.error, change
plugins.cancel_pending_change("tool", "managed_example")
assert not plugins.pending_changes()
read("aa!")
''')

    def test_concurrent_staging_keeps_live_copy_and_excludes_same_id(self):
        self._install()
        self._version("b", "?")
        worker = self._start('''
from unittest.mock import patch
from kilin.plugins import _management
copy = _management._copy_candidate
def pause(*args):
    copy(*args)
    Path(sys.argv[1]).touch()
    input()
with patch.object(_management, "_copy_candidate", pause):
    plugins.update_tool(Path(sys.argv[2]), trusted=True)
''', self.tool)
        self._run(_READ + 'read("aa!")\n')
        self._run('''
try:
    plugins.uninstall_tool("managed_example")
except plugins.PluginManagementError as error:
    assert "being prepared" in str(error), error
else:
    raise AssertionError("Concurrent removal raced staging")
assert not plugins.pending_changes()
''')
        self._finish(worker)
        self._run(_READ + 'read("bb?")\n')

    def test_nonexecuting_inventory_and_removal_of_broken_package(self):
        bad = self.store / "tools" / "broken"
        bad.mkdir(parents=True)
        marker = self.root / "imported"
        (bad / "__init__.py").write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
            "raise RuntimeError('broken')\n", encoding="utf-8"
        )
        self._run('''
from kilin.tools import _registry
entry, = plugins.list_installed_plugins()
assert entry.name == "broken"
plugins.uninstall_tool("broken")
assert _registry._registry is None
assert not Path(sys.argv[1]).exists()
''', marker)
        self._run('''
assert not any(x.name == "broken" for x in plugins.list_tools())
assert not Path(sys.argv[1]).exists()
''', marker)

    def test_project_type_update_preserves_runtime_snapshot(self):
        self._install()
        raw = json.loads(self.definition.read_text(encoding="utf-8"))
        raw["display_name"] = "Updated example"
        self.definition.write_text(json.dumps(raw), encoding="utf-8")
        self._run('''
from kilin import project_type
before = project_type("managed-example").display_name
plugins.update_project_type(Path(sys.argv[1]))
assert project_type("managed-example").display_name == before
assert plugins.pending_changes()[0].action == "update"
''', self.definition)
        self._run('''
from kilin import project_type
assert project_type("managed-example").display_name == "Updated example"
assert not plugins.pending_changes()
''')

    def test_interrupted_install_and_removal_recover(self):
        self._run('''
plugins.install_project_type(Path(sys.argv[1]))
plugins.install_tool(Path(sys.argv[2]), trusted=True)
''', self.definition, self.tool)
        # Kill the runtime exactly after the replacement reaches its
        # installed location, before journal retirement.
        crash = '''
import os
from unittest.mock import patch
from kilin.plugins._lifecycle import _ensure_runtime
rename = Path.rename
def interrupted(source, target):
    result = rename(source, target)
    if (sys.argv[1] == "install" and "payload" in source.parts
            or sys.argv[1] == "remove" and Path(target).name == "backup"):
        os._exit(23)
    return result
with patch.object(Path, "rename", interrupted):
    _ensure_runtime()
'''
        self._run(crash, "install", status=23)
        self._run(_READ + '''
read("aa!")
assert not plugins.pending_changes()
plugins.uninstall_tool("managed_example")
''')
        self._run(crash, "remove", status=23)
        self._run('''
from kilin import project_type_catalog
assert not project_type_catalog()["managed-example"].available
assert not plugins.pending_changes()
assert not (store / "tools" / "managed_example").exists()
''')

    def test_abandoned_staging_is_collected_after_process_crash(self):
        self._install()
        worker = self._start('''
from unittest.mock import patch
from kilin.plugins import _management
copy = _management._copy_candidate
def pause(*args):
    copy(*args)
    Path(sys.argv[1]).touch()
    input()
with patch.object(_management, "_copy_candidate", pause):
    plugins.update_tool(Path(sys.argv[2]), trusted=True)
''', self.tool)
        worker.kill()
        worker.communicate(timeout=20)
        self._run(_READ + '''
read("aa!")
assert not plugins.pending_changes()
assert not list((store / ".management" / "staging").iterdir())
''')

    def test_candidate_cannot_modify_staged_bytes_during_validation(self):
        self._install()
        initial = self.tool / "__init__.py"
        original = initial.read_text(encoding="utf-8")
        initial.write_text(original + (
            '\n(Path(__file__).parent / "template.md").write_text("new")\n'
        ), encoding="utf-8")
        self._run('''
try:
    plugins.update_tool(Path(sys.argv[1]), trusted=True)
except ValueError as error:
    assert "changed during" in str(error), error
else:
    raise AssertionError("Accepted self-modifying candidate")
assert not plugins.pending_changes()
''', self.tool)
        self.assertEqual((self.tool / "template.md").read_text(), "aa!")
        self._run(_READ + 'read("aa!")\n')


if __name__ == "__main__":
    unittest.main()
