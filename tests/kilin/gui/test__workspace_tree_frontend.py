"""Exercise the browser's shared file-tree builder without native Qt.

Run the production ``branch`` function in Node with a minimal DOM adapter.
The source preview needs checkbox labels; the workspace tree needs plain
rows, because a label forwards a click on its text to its first control,
which there is a file's delete button. Native label activation itself is
covered only by the Qt/WebEngine smoke test and manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    extract_function,
    run_node,
)

_ROOT = Path(__file__).resolve().parents[3]


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestWorkspaceTreeFrontend(unittest.TestCase):
    """Build selection and workspace trees from the same builder."""

    def test_workspace_rows_are_plain_and_preview_rows_are_labels(self):
        """Only the selectable preview tree contains labels and checkboxes."""

        source = (_ROOT / "kilin/gui/web/app.js").read_text(encoding="utf-8")
        functions = [
            extract_function(source, name)
            for name in ("branch", "allFiles")
        ]
        start = source.index("const expandedFolders")
        state = source[start : source.index(";", start) + 1]
        script = r"""
const assert = require("node:assert/strict");
function element(tagName) {
  return {
    tagName: tagName.toUpperCase(), children: [], dataset: {},
    append(...children) { this.children.push(...children); },
    addEventListener() {},
  };
}
const document = {
  createElement: element,
  createTextNode: (text) => ({ tagName: "#text", children: [], text }),
};
const renderPreview = () => {};
function walk(node) {
  return [node, ...node.children.flatMap(walk)];
}
const tree = {
  directories: new Map([[
    "reports",
    { directories: new Map(), files: ["outputs/reports/b.md"] },
  ]]),
  files: ["outputs/a.pdf"],
};
"""
        script += "\n".join([state, *functions])
        script += r"""
const files = allFiles(tree);
const workspace = walk(branch("outputs", tree, files, new Set(), 0, null,
                              {}, false));
const workspaceRows = workspace.filter(
  (node) => node.className === "tree-file");
assert.equal(workspaceRows.length, 2);
assert.ok(workspaceRows.every((row) => row.tagName === "DIV"));
assert.ok(workspace.every((node) => !["LABEL", "INPUT"].includes(
  node.tagName)));
assert.deepEqual(workspaceRows.map((row) => row.dataset.path).sort(),
                 ["outputs/a.pdf", "outputs/reports/b.md"]);

const preview = walk(branch("outputs", tree, files, new Set(files)));
const previewRows = preview.filter((node) => node.className === "tree-file");
assert.equal(previewRows.length, 2);
assert.ok(previewRows.every((row) => row.tagName === "LABEL"));
assert.equal(preview.filter((node) => node.tagName === "INPUT").length, 4);
console.log("workspace tree passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("workspace tree passed", result.stdout)

    def test_conversation_locks_are_hidden_from_the_tree(self):
        """The tree leaves out conversation locks and .DS_Store files."""

        source = (_ROOT / "kilin/gui/web/app.js").read_text(encoding="utf-8")
        render = extract_function(source, "renderWorkspace")
        self.assertIn("fileTree(paths.filter(shownInWorkspace))", render)
        self.assertIn("workspacePaths = new Set(paths);", render)
        function = extract_function(source, "shownInWorkspace")
        script = r"""
const assert = require("node:assert/strict");
"""
        script += function
        script += r"""
assert.equal(shownInWorkspace("logs/traces/conversation_a.json.lock"), false);
assert.equal(shownInWorkspace("logs/traces/.conversation_a.json.lock"), false);
assert.equal(shownInWorkspace("logs/traces/conversation_a.json"), true);
assert.equal(shownInWorkspace("sources/notes.json.lock"), true);
assert.equal(shownInWorkspace("outputs/report.md"), true);
assert.equal(shownInWorkspace("logs/traces/.DS_Store"), false);
assert.equal(shownInWorkspace(".DS_Store"), false);
assert.equal(shownInWorkspace("sources/GAUDI/.DS_Store"), false);
assert.equal(shownInWorkspace("sources/notes.DS_Store.md"), true);
console.log("lock filter passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("lock filter passed", result.stdout)

    def test_dot_prefixed_entries_and_descendants_are_hidden(self):
        """Hide internal folders and files without hiding visible siblings."""

        source = (_ROOT / "kilin/gui/web/app.js").read_text(encoding="utf-8")
        script = "\n".join(
            extract_function(source, name)
            for name in ("shownInWorkspace", "fileTree", "allFiles")
        )
        script += r"""
const assert = require("node:assert/strict");
const hidden = [
  ".deleted/", ".deleted/archive.json", ".env",
  "logs/traces/.deleted/", "logs/traces/.deleted/conversation_a.json",
  "logs/traces/.sequence.json", "logs/traces/.conversation_a.json.lock",
  "logs/traces/conversation_b.json.lock",
  "sources/.git/", "sources/.git/config", "sources/.gitignore",
  "sources/project/.cache/", "sources/project/.cache/data.txt",
  "outputs/.draft.md", "templates/.private/",
];
const visible = [
  "profile.ini", "logs/", "logs/traces/", "logs/traces/conversation_a.json",
  "sources/", "sources/project/", "sources/project/report.v2.md",
  "outputs/", "outputs/report.md", "outputs/empty/", "outputs/notes.json.lock",
  "templates/",
];
const paths = [...hidden, ...visible];
const before = [...paths];
assert.ok(hidden.every(path => !shownInWorkspace(path)));
assert.ok(visible.every(shownInWorkspace));
const tree = fileTree(paths.filter(shownInWorkspace));
assert.deepEqual(allFiles(tree).sort(), visible.filter(
  path => !path.endsWith("/")).sort());
assert.ok(!tree.directories.has(".deleted"));
assert.ok(!tree.directories.get("logs").directories.get("traces")
  .directories.has(".deleted"));
assert.ok(!tree.directories.get("sources").directories.has(".git"));
assert.ok(tree.directories.get("outputs").directories.has("empty"));
assert.deepEqual(paths, before);
console.log("hidden workspace entries passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("hidden workspace entries passed", result.stdout)
