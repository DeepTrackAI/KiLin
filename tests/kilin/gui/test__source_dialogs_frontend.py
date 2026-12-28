"""Draw the dialogs about changed and added sources, and collect the choices.

The functions of the page run in Node with stand-in elements. The words of
the summaries are tested in ``test__source_changes_frontend.py`` and
``test__source_add_frontend.py``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    PAGE_DOM, extract_function, run_node,
)

_APP = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"
_FUNCTIONS = (
    "sourceSyncSummary", "sourceSyncChoices", "sourceSyncPlan",
    "sourceSyncGroups", "sourceName", "sourceSyncRow",
    "setSourceSyncFileByFile",
    "showSourceSync", "syncSources", "sourceAddPending", "sourceAddSummary",
    "sourceAddReason", "sourceAddRow", "showSourceAdd",
)
_HARNESS = r"""
let sourceSyncChanges = null, sourceAddPaths = null, busy = false;
const selectionReasonCodes = { FILE_TOO_LARGE: "file_too_large" };
const sent = [], shown = [];
const setBusy = (on) => { busy = on; };
const bridge = { syncProjectSources: (text) => sent.push(JSON.parse(text)) };
for (const id of ["source-sync", "source-add"]) {
  byId(id).showModal = () => shown.push(id);
  byId(id).close = () => shown.push(`closed ${id}`);
}
const rows = (id) => byId(id).all().filter((x) => x.tag === "li").map((x) => ({
  group: x.className.replace("sync-row ", ""),
  text: x.all().filter((y) => ["strong", "small"].includes(y.tag)
    || y.className === "sync-kept").map((y) => y.textContent),
  choices: x.all().filter((y) => y.tag === "input").map((y) => [y.value,
    y.parent.children[1].textContent, y.checked, y.dataset.path]),
}));
const texts = (id) => byId(id).children.map((x) => x.textContent);
const hidden = (id) => byId(id).classList.contains("hidden");
const EMPTY = { added: [], changed: [], deleted: [], edited: [] };
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestSourceDialogs(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        source = _APP.read_text(encoding="utf-8")
        cls.functions = "".join(
            extract_function(source, name) for name in _FUNCTIONS)

    def _run(self, script: str) -> None:
        result = run_node(PAGE_DOM + _HARNESS + self.functions + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_changed_files_with_their_choices(self) -> None:
        self._run(r"""
const changes = { added: ["sources/new.md"], changed: ["sources/a/b/old.md"],
  deleted: [], edited: ["sources/mine.md"] };
showSourceSync(changes);
assert.equal(sourceSyncChanges, changes);
assert.equal(byId("source-sync-summary").textContent,
  sourceSyncSummary(changes));
assert.deepEqual(texts("source-sync-counts"),
  ["1 new", "1 changed", "1 edited by you"]);
assert.deepEqual(texts("source-sync-files").filter(Boolean),
  ["New", "Changed", "Edited by you"]);
const [added, changed, edited] = rows("source-sync-files");
assert.deepEqual([added.group, added.text], ["added", ["new.md"]]);
assert.deepEqual([changed.group, changed.text],
  ["changed", ["old.md", "a/b"]]);
assert.deepEqual([edited.group, edited.text, edited.choices],
  ["edited", ["mine.md", "Your edit is kept"], []]);
// The first choice of each file is selected.
assert.deepEqual(added.choices, [["import", "Add", true, "sources/new.md"],
  ["keep", "Skip", false, "sources/new.md"]]);
assert.deepEqual(changed.choices.map((choice) => choice.slice(0, 3)),
  [["replace", "Update", true], ["keep_both", "Keep both", false],
    ["keep", "Keep old", false]]);
const names = byId("source-sync-files").all().filter(
  (x) => x.tag === "input").map((x) => x.name);
assert.equal(new Set(names).size, 2);
assert.deepEqual(shown, ["source-sync"]);
// The list of files opens on request.
assert.deepEqual([hidden("source-sync-files"), hidden("source-sync-quick"),
  hidden("source-sync-both"), hidden("source-sync-manual")],
  [true, false, false, true]);
setSourceSyncFileByFile(true);
assert.deepEqual([hidden("source-sync-files"), hidden("source-sync-quick"),
  hidden("source-sync-manual")], [false, true, false]);
showSourceSync({ ...EMPTY, added: ["sources/other.md"] });
assert.deepEqual([rows("source-sync-files").map((row) => row.text),
  texts("source-sync-counts")], [[["other.md"]], ["1 new"]]);
assert.deepEqual([hidden("source-sync-files"), hidden("source-sync-both")],
  [true, true]);
""")

    def test_choices_are_sent_once(self) -> None:
        self._run(r"""
syncSources({ "sources/a.md": "replace" });
syncSources({ "sources/b.md": "keep" });
assert.deepEqual(sent, [{ "sources/a.md": "replace" }]);
assert.deepEqual(shown, ["closed source-sync", "closed source-sync"]);
""")

    def test_what_would_be_added(self) -> None:
        self._run(r"""
const check = { sources: ["/one", "/two"], skipped_folders: ["empty"],
  add: [{ name: "one", kind: "folder", files: 2, state: "new" },
    { name: "note_1.md", kind: "file", files: 1, state: "renamed" },
    { name: "known", kind: "folder", files: 4, state: "existing" }],
  files: [{ path: "one/a/b.bin", reason_code: "file_too_large" }],
  changes: { ...EMPTY, changed: ["sources/known/x.md",
    "sources/known_too/y.md"] } };
showSourceAdd(check);
assert.deepEqual(sourceAddPaths, ["/one", "/two"]);
assert.equal(byId("source-add-summary").textContent, sourceAddSummary(check));
assert.deepEqual(texts("source-add-counts"),
  ["3 to add", "1 already added", "2 changed", "1 left out"]);
assert.deepEqual(texts("source-add-files").filter(Boolean),
  ["To add", "Already in the project", "Changed in the original", "Left out",
    "Not added"]);
assert.deepEqual(rows("source-add-files").map((row) => row.text), [
  ["one", "2 files"],
  ["note_1.md", "Same name, different file · added under a new name"],
  ["known", "1 file changed since copied"],
  ["x.md", "known"], ["y.md", "known_too"],
  ["b.bin", "one/a", "Too large"],
  ["empty", "No files this project indexes"]]);
assert.deepEqual([byId("source-add-confirm").textContent,
  hidden("source-add-confirm"), byId("source-add-cancel").textContent],
  ["Add", false, "Cancel"]);
assert.deepEqual(shown, ["source-add"]);
""")

    def test_nothing_to_add(self) -> None:
        self._run(r"""
const files = Array.from({ length: 102 }, (_, i) => (
  { path: `f${i}.bin`, reason_code: "file_type_not_selected" }));
const listed = (count) => {
  showSourceAdd({ sources: [], add: [], files: files.slice(0, count),
    skipped_folders: [], changes: EMPTY });
  const text = rows("source-add-files").map((row) => row.text[0]);
  return [text.length, text[0], text.at(-1)];
};
assert.deepEqual(listed(102), [101, "f0.bin", "and 2 more"]);
assert.deepEqual(listed(100), [100, "f0.bin", "f99.bin"]);
assert.deepEqual([hidden("source-add-confirm"),
  byId("source-add-cancel").textContent], [true, "Close"]);
// Only sources that are there already, and changed: an update.
showSourceAdd({ sources: ["/a"], files: [], skipped_folders: [],
  add: [{ name: "a.md", kind: "file", files: 1, state: "existing" }],
  changes: { ...EMPTY, changed: ["sources/a.md"] } });
assert.deepEqual([hidden("source-add-confirm"),
  byId("source-add-confirm").textContent], [false, "Update"]);
""")


if __name__ == "__main__":
    unittest.main()
