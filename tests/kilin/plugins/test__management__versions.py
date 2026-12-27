"""Check replacement identities across the deferred plugin lifecycle.

The tests use private plugin directories and fresh interpreters, and do not
load models or alter the user's installed plugins.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import kilin
from kilin.plugins import PendingPluginChange, PluginManagementError
from kilin.plugins._management import (
    PENDING_OPERATION_FORMAT_VERSION, _read_change, _validate_payload,
)
from kilin.tools import PLUGIN_API_VERSION


_TOOL = '''
from dataclasses import dataclass
import os
from pathlib import Path
from kilin.tools import Tool, ToolResult
with Path(os.environ["KILIN_TEST_IMPORT_LOG"]).open("a") as stream:
    stream.write("VERSION\\n")
@dataclass(frozen=True)
class Settings:
    pass
def parse_settings(raw, where):
    if raw:
        raise ValueError(where)
    return Settings()
def run(settings, request, context):
    return ToolResult("example", (), {})
PLUGIN = Tool("example", "Example", parse_settings, run,
              version="VERSION", api_version=1)
'''


class TestPendingPluginVersions(unittest.TestCase):
    """Keep candidate metadata distinct from runtime registration."""

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.plugins = self.root / "plugins"
        self.tool = self.root / "drafts" / "example"
        self.tool.mkdir(parents=True)
        self.definition = self.root / "drafts" / "example-type.json"
        self.import_log = self.root / "imports.txt"
        self.env = dict(
            os.environ, KILIN_PLUGINS_DIR=str(self.plugins),
            KILIN_PREFERENCES_FILE=str(self.root / "defaults.json"),
            KILIN_TEST_IMPORT_LOG=str(self.import_log),
            PYTHONPATH=str(Path(kilin.__file__).resolve().parents[1]),
        )
        self._drafts("0.1.0", "0.2.0")

    def _drafts(self, tool_version, type_version):
        (self.tool / "__init__.py").write_text(
            _TOOL.replace("VERSION", tool_version), encoding="utf-8",
        )
        raw = kilin.project_type_raw("code")
        raw["version"] = type_version
        self.definition.write_text(json.dumps(raw), encoding="utf-8")

    def _child(self, code):
        prefix = '''
from dataclasses import asdict
import json
from pathlib import Path
import sys
import kilin
from kilin import plugins
root = Path(sys.argv[1])
tool = root / "drafts" / "example"
definition = root / "drafts" / "example-type.json"
'''
        result = subprocess.run(
            [sys.executable, "-B", "-c", prefix + code, str(self.root)],
            cwd=self.root, env=self.env, capture_output=True, text=True,
            timeout=90, check=False,
        )
        self.assertEqual(result.returncode, 0,
                         result.stderr + result.stdout)
        return json.loads(result.stdout) if result.stdout.strip() else None

    def _stage(self):
        return self._child('''
first = plugins.install_tool(tool, trusted=True)
second = plugins.install_project_type(definition)
assert plugins.pending_changes() == (first, second)
assert not plugins.list_installed_plugins()
print(json.dumps([asdict(first), asdict(second)]))
''')

    def _pending(self):
        return self._child('''
from unittest.mock import patch
with patch.object(plugins, "validate_tool", side_effect=AssertionError), \\
        patch.object(plugins, "validate_project_type",
                     side_effect=AssertionError):
    print(json.dumps([asdict(x) for x in plugins.pending_changes()]))
''')

    def test_deferred_versions_survive_restart_update_and_removal(self):
        first, second = self._stage()
        self.assertEqual(first["version"], "0.1.0")
        self.assertEqual(first["api_version"], PLUGIN_API_VERSION)
        self.assertIsNone(first["schema_version"])
        self.assertEqual(second["version"], "0.2.0")
        self.assertEqual(second["schema_version"],
                         kilin.PROJECT_TYPE_SCHEMA_VERSION)
        self.assertIsNone(second["api_version"])
        self.assertEqual(second["sha256"],
                         sha256(self.definition.read_bytes()).hexdigest())
        imported = self.import_log.read_bytes()
        self.assertEqual(self._pending(), [first, second])
        self.assertEqual(self.import_log.read_bytes(), imported)
        active = self._child('''
from kilin.tools import registered_tools
active = registered_tools()["example"]
kind = kilin.project_type_catalog()["example-type"]
assert not plugins.pending_changes()
print(json.dumps([active.version, kind.version]))
''')
        self.assertEqual(active, ["0.1.0", "0.2.0"])
        self._drafts("0.1.1", "0.3.0")
        result = self._child('''
from kilin.tools import registered_tools
from kilin.gui._plugin_management import plugin_inventory
assert registered_tools()["example"].version == "0.1.0"
assert kilin.project_type_catalog()["example-type"].version == "0.2.0"
plugins.update_tool(tool, trusted=True)
plugins.update_project_type(definition)
inventory = plugin_inventory()
assert not inventory["errors"], inventory
active = [registered_tools()["example"].version,
          kilin.project_type_catalog()["example-type"].version]
print(json.dumps({"active": active, "pending": inventory["pending"]}))
''')
        self.assertEqual(result["active"], ["0.1.0", "0.2.0"])
        pending = result["pending"]
        self.assertEqual([x["version"] for x in pending], ["0.1.1", "0.3.0"])
        self.assertEqual([x["action"] for x in pending], ["update", "update"])
        self.assertNotEqual(first["sha256"], pending[0]["sha256"])
        self.assertNotEqual(second["sha256"], pending[1]["sha256"])
        imported = self.import_log.read_bytes()
        self.assertEqual(self._pending(), pending)
        self.assertEqual(self.import_log.read_bytes(), imported)
        removed = self._child('''
from kilin.tools import registered_tools
active = registered_tools()["example"]
kind = kilin.project_type_catalog()["example-type"]
assert active.version == "0.1.1" and kind.version == "0.3.0"
assert not plugins.pending_changes()
print(json.dumps([asdict(plugins.uninstall_tool("example")),
                  asdict(plugins.uninstall_project_type("example-type"))]))
''')
        for record in removed:
            self.assertEqual(record["action"], "remove")
            for field in ("version", "api_version", "schema_version",
                          "sha256"):
                self.assertIsNone(record[field])
        self.assertEqual(self._pending(), removed)
        self._child('''
from kilin.tools import registered_tools
assert "example" not in registered_tools()
assert "example-type" not in kilin.project_type_catalog()
assert not plugins.pending_changes()
''')

    def test_failed_activation_preserves_active_version_and_diagnostic(self):
        self._stage()
        self._child('''
from kilin.tools import registered_tools
assert registered_tools()["example"].version == "0.1.0"
assert kilin.project_type_catalog()["example-type"].version == "0.2.0"
''')
        self._drafts("0.1.1", "0.3.0")
        staged = self._child('''
print(json.dumps(asdict(plugins.update_tool(tool, trusted=True))))
''')
        payload = (self.plugins / ".management/pending/tools/example"
                   / "payload/example/__init__.py")
        with payload.open("a", encoding="utf-8") as stream:
            stream.write("\n# Changed after validation\n")
        active, pending = self._child('''
from kilin.tools import registered_tools
active = registered_tools()["example"].version
change, = plugins.pending_changes()
print(json.dumps([active, asdict(change)]))
''')
        self.assertEqual(active, "0.1.0")
        self.assertEqual(pending["version"], "0.1.1")
        self.assertEqual(pending["sha256"], staged["sha256"])
        self.assertIn("changed after validation", pending["error"])
        self._child('''
plugins.cancel_pending_change("tool", "example")
assert not plugins.pending_changes()
''')

    def test_journal_rejects_incomplete_or_invalid_replacement_identity(self):
        operation = self.root / "example"
        operation.mkdir()
        manifest = operation / "change.json"
        tool = PendingPluginChange(
            "tool", "example", "update", sha256="a" * 64,
            api_version=1, version="0.1.1",
        )
        project_type = PendingPluginChange(
            "project_type", "example", "install", sha256="b" * 64,
            version="0.2.0", schema_version=1,
        )
        for record in (tool, project_type):
            data = {"format": PENDING_OPERATION_FORMAT_VERSION,
                    **asdict(record)}
            manifest.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(_read_change(operation, record.kind), record)
            generation = ("api_version" if record.kind == "tool" else
                          "schema_version")
            other = ("schema_version" if record.kind == "tool" else
                     "api_version")
            bad = [("version", value) for value in (None, "1.0", "dev")]
            bad.extend((generation, value) for value in
                       (None, True, False, 1.0, "1", 0, -1))
            bad.extend(((other, 1), ("sha256", "bad"), ("format", True)))
            for field, value in bad:
                with self.subTest(kind=record.kind, field=field, value=value):
                    changed = dict(data, **{field: value})
                    manifest.write_text(json.dumps(changed), encoding="utf-8")
                    before = manifest.read_bytes()
                    with self.assertRaises(PluginManagementError):
                        _read_change(operation, record.kind)
                    self.assertEqual(manifest.read_bytes(), before)
            repeated = json.dumps(data)[:-1] + ', "format": 1}'
            manifest.write_text(repeated, encoding="utf-8")
            with self.assertRaisesRegex(
                PluginManagementError, "Repeated keys in change.json"
            ):
                _read_change(operation, record.kind)
            missing = dict(data)
            del missing["version"]
            manifest.write_text(json.dumps(missing), encoding="utf-8")
            with self.assertRaisesRegex(PluginManagementError, "fields"):
                _read_change(operation, record.kind)
        removal = replace(tool, action="remove", sha256=None,
                          api_version=None)
        manifest.write_text(json.dumps({
            "format": PENDING_OPERATION_FORMAT_VERSION, **asdict(removal),
        }), encoding="utf-8")
        with self.assertRaisesRegex(PluginManagementError, "removal identity"):
            _read_change(operation, "tool")

    def test_project_type_activation_rechecks_recorded_identity(self):
        change = PendingPluginChange(
            "project_type", "example-type", "install",
        )
        verified = _validate_payload(change, self.definition, runtime=True)
        wrong = replace(verified, version="9.9.9")
        with self.assertRaisesRegex(ValueError, "identity differs"):
            _validate_payload(wrong, self.definition, runtime=False)
        wrong = replace(verified, schema_version=1)
        with self.assertRaisesRegex(ValueError, "identity differs"):
            _validate_payload(wrong, self.definition, runtime=False)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_pending_gui_rows_distinguish_active_versions(self):
        script = r'''
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
class Node {
  constructor() {
    this.children = []; this.dataset = {}; this.textContent = "";
  }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren() { this.children = []; }
  querySelectorAll() { return []; }
  addEventListener() {}
}
const elements = new Map();
globalThis.document = {
  createElement: () => new Node(),
  getElementById: (id) => {
    if (!elements.has(id)) elements.set(id, new Node());
    return elements.get(id);
  },
};
vm.runInThisContext(fs.readFileSync(process.argv[1], "utf8"));
const panel = Object.create(globalThis.PluginPanel.prototype);
panel.updateControls = () => {};
panel.render({ pending: [
  {kind:"tool", name:"example", action:"update", version:"0.1.1",
   api_version:1},
  {kind:"project_type", name:"kind", action:"install", version:"0.2.0",
   schema_version:1},
  {kind:"tool", name:"removed", action:"remove"},
], tools: [{name:"example", version:"0.1.0", api_version:1,
            origin:"user", available:true}] });
const text = (n) => [n.textContent, ...n.children.map(text)].join(" ");
const host = elements.get("plugin-inventory");
const queue = host.children[0];
assert.match(text(queue.children[2]), /Version 0\.1\.1.*API 1/);
assert.match(text(queue.children[3]), /Version 0\.2\.0.*Schema 1/);
assert.doesNotMatch(text(queue.children[4]), /Version|API|Schema/);
assert.match(text(host.children[1]), /Version 0\.1\.0/);
'''
        path = (Path(kilin.__file__).parent / "gui/web/plugin_panel.js")
        result = subprocess.run(
            [shutil.which("node"), "-e", script, str(path)],
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
