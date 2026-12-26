"""Exercise nested workspace paths and context menus without Qt.

Node executes the relevant production functions using a minimal DOM adapter.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import subprocess
import unittest

from tests.kilin.gui._frontend_support import PAGE_DOM

_ROOT = Path(__file__).resolve().parents[3]


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestNestedWorkspaceFrontend(unittest.TestCase):
    """Use actual browser functions with deterministic fixture state."""

    def _run(self, names, script):
        """Extract production functions and execute the Node harness."""

        source = (_ROOT / "kilin/gui/web/app.js").read_text(encoding="utf-8")
        functions = []
        for name in names:
            start = source.index(f"function {name}(")
            functions.append(source[start:source.index("\n}\n", start) + 3])
        result = subprocess.run(
            ["node", "-e", "eval(require('node:fs').readFileSync(0, 'utf8'))"],
            input="\n".join(functions) + "\n" + script,
            capture_output=True, text=True, encoding="utf-8", check=False,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_empty_nested_folders_have_paths(self):
        self._run(("branch", "allFiles", "fileTree"), r'''
const assert = require("node:assert/strict");
const expandedFolders = new Set();
const document = {
  createElement: (tag) => ({tag, children: [], dataset: {},
    append(...items) { this.children.push(...items); },
    addEventListener() {}}),
  createTextNode: (text) => ({text, children: []}),
};
const paths = ["templates/", "templates/paper/", "templates/project/",
               "templates/project/empty/", "templates/paper/empty/"];
const tree = fileTree(paths).directories.get("templates");
const row = branch("templates", tree, allFiles(tree), new Set(), 0,
                   null, {}, false);
function walk(node) { return [node, ...node.children.flatMap(walk)]; }
assert.deepEqual(walk(row).filter(n => n.tag === "details")
  .map(n => n.dataset.path).sort(), paths.map(p => p.slice(0, -1)).sort());
''')

    def test_add_menu_targets_selected_directory(self):
        self._run(("showFolderMenu",), r'''
const assert = require("node:assert/strict");
let menu, calls = [];
const bridge = { chooseFolderFiles: (...args) => calls.push(args) };
const showWorkspaceMenu = (x, y, items) => { menu = items; };
const createWorkspaceFolder = (folder) => calls.push([folder, "mkdir"]);
showFolderMenu(0, 0, "templates", "templates/paper", false);
menu[0][1](); menu[1][1]();
showFolderMenu(0, 0, "templates", "templates/paper/report.md", true);
menu[0][1]();
assert.deepEqual(calls, [["templates/paper", "add"],
  ["templates/paper", "mkdir"], ["templates/paper", "add"]]);
''')

    def test_menu_of_a_source_offers_what_can_be_done(self):
        """Roles only for an organized file, deletion for each one."""

        self._run(("hideSourceMenu", "showWorkspaceMenu", "showSourceMenu"),
                  PAGE_DOM + r"""
let busy = false, ready = true;
const window = { innerWidth: 400, innerHeight: 300 }, calls = [];
const sourceMenu = new Node("div");
sourceMenu.box = { width: 100, height: 60 };
Node.prototype.focus = function focus() { calls.push(this.textContent); };
const removeSource = (...values) => calls.push(values);
const labels = () => sourceMenu.children.map((x) => x.textContent);
globalThis.kilinSourceOrganizationPanel = {
  workspaceSource: (path) => (path === "sources/a.md" ? "a.md" : null),
  workspaceActions: (name, choose) => [["Roles…",
    () => choose([[`Main source ${name}`, () => calls.push("role")]])]],
};
showSourceMenu(390, 5, "sources/a.md", true);
assert.deepEqual(labels(), ["Roles…", "Delete file from project…"]);
// The menu stays inside the window.
assert.deepEqual([sourceMenu.style.left, sourceMenu.style.top],
  ["292px", "8px"]);
sourceMenu.children[0].click();
assert.deepEqual(labels(), ["Main source a.md"]);
sourceMenu.children[0].click();
assert.ok(sourceMenu.classList.contains("hidden"));
showSourceMenu(50, 60, "sources/other", false);
assert.deepEqual(labels(), ["Delete folder from project…"]);
sourceMenu.children[0].click();
assert.deepEqual(calls, ["Roles…", "Main source a.md", "role",
  "Delete folder from project…", ["sources/other", false]]);
busy = true; showSourceMenu(1, 1, "sources/a.md", true);
assert.ok(sourceMenu.classList.contains("hidden"));
""")

    def test_native_drop_bounds_include_visible_nested_targets(self):
        self._run(("syncSourceDropTarget",), r'''
const assert = require("node:assert/strict");
const EDITABLE_FOLDERS = ["outputs", "templates"];
const ready = true, bridge = {setSourceDropTarget() {}};
const byId = () => null;
let sent;
const sendSourceDropBounds = (value) => { sent = JSON.parse(value); };
const visibleRect = (node) => node?.rect ?? null;
const document = {querySelectorAll: () => [
  {dataset: {path: "templates"}, rect: {width: 20, height: 30}},
  {dataset: {path: "templates/paper"}, rect: {width: 10, height: 10}},
  {dataset: {path: "templates/hidden"}, rect: {width: 0, height: 0}},
  {dataset: {path: "sources"}, rect: {width: 20, height: 30}},
]};
syncSourceDropTarget();
assert.deepEqual(sent.folders.map(x => x.name),
                 ["templates", "templates/paper"]);
''')


if __name__ == "__main__":
    unittest.main()
