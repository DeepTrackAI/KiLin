"""Exercise the dialog asking what to do with changed original sources.

Run the production ``sourceSyncSummary``, ``sourceSyncChoices``,
``sourceSyncPlan`` and ``sourceSyncGroups`` functions in Node, and check
that the ``source_changes`` event opens the dialog and that Update all,
Keep both, Keep old copies and Apply choices send the right choices.
Rendering is covered only by the Qt/WebEngine smoke test and manual
checks.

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
from tests.kilin.gui._page_support import PageFixture

_ROOT = Path(__file__).resolve().parents[3]
_APP = _ROOT / "kilin/gui/web/app.js"


class TestSourceChangesInThePage(PageFixture):

    def test_every_button_sends_its_own_choices(self) -> None:
        self.page(r"""
send("opened", E.opened);
const sent = (...clicks) => {
  setBusy(false);
  send("source_changes", { added: ["sources/new.md"],
    changed: ["sources/old.md"], deleted: ["sources/gone.md"],
    edited: ["sources/mine.md"] });
  assert.ok(at("source-sync").open);
  for (const what of clicks) click(what);
  assert.ok(!at("source-sync").open);
  return asked("syncProjectSources").map(([choices]) =>
    Object.entries(JSON.parse(choices)).map((x) => x.join(" ")).join(", "));
};
assert.deepEqual(sent("source-sync-keep"), []);
assert.deepEqual(sent("source-sync-both"), ["sources/new.md import, "
  + "sources/old.md keep_both, sources/gone.md keep"]);
assert.deepEqual(sent("source-sync-update"), ["sources/new.md import, "
  + "sources/old.md replace, sources/gone.md delete"]);
assert.deepEqual(sent("source-sync-pick",
  'input[data-path="sources/old.md"][value="keep"]', "source-sync-apply"),
["sources/new.md import, sources/old.md keep, sources/gone.md delete"]);
""")


class TestSourceChangesFrontend(unittest.TestCase):
    """Ask the user what to do with each changed file."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_summary_choices_and_groups(self):
        """Count files, offer valid choices and keep edited copies."""

        source = _APP.read_text(encoding="utf-8")
        functions = [
            extract_function(source, name)
            for name in (
                "sourceSyncSummary", "sourceSyncChoices",
                "sourceSyncPlan", "sourceSyncGroups",
            )
        ]
        script = r"""
const assert = require("node:assert/strict");
"""
        script += "\n".join(functions)
        script += r"""
const changes = {
  added: ["sources/repository/new.py"],
  changed: ["sources/notes.md"],
  deleted: ["sources/repository/a.py", "sources/repository/b.py"],
  edited: ["sources/repository/c.py"],
};
assert.equal(
  sourceSyncSummary(changes),
  "4 files changed in the original folders since KíLín copied them. "
    + "KíLín keeps the 1 file you edited in the project.",
);
assert.equal(
  sourceSyncSummary({
    added: [], changed: ["sources/a.md"], deleted: [], edited: [],
  }),
  "1 file changed in the original folders since KíLín copied them.",
);
// The first choice is the default; every action is one the core accepts.
const allowed = {
  added: ["import", "keep"],
  changed: ["replace", "keep", "keep_both"],
  deleted: ["delete", "keep"],
};
for (const [group, actions] of Object.entries(allowed)) {
  const choices = sourceSyncChoices(group).map(([action]) => action);
  assert.deepEqual([...choices].sort(), [...actions].sort());
}
assert.equal(sourceSyncChoices("added")[0][0], "import");
assert.equal(sourceSyncChoices("changed")[0][0], "replace");
assert.equal(sourceSyncChoices("deleted")[0][0], "delete");
assert.deepEqual(sourceSyncChoices("edited"), []);
assert.deepEqual(
  sourceSyncGroups({ ...changes, added: [], changed: [] })
    .map(({ group, title, paths }) => [group, title, paths]),
  [
    ["deleted", "Deleted",
      ["sources/repository/a.py", "sources/repository/b.py"]],
    ["edited", "Edited by you", ["sources/repository/c.py"]],
  ],
);
// Update all brings every change in; Keep both also keeps old copies.
// Edited copies are never sent, so they are kept.
assert.deepEqual(sourceSyncPlan(changes, "update"), {
  "sources/repository/new.py": "import",
  "sources/notes.md": "replace",
  "sources/repository/a.py": "delete",
  "sources/repository/b.py": "delete",
});
assert.deepEqual(sourceSyncPlan(changes, "both"), {
  "sources/repository/new.py": "import",
  "sources/notes.md": "keep_both",
  "sources/repository/a.py": "keep",
  "sources/repository/b.py": "keep",
});
console.log("source sync passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("source sync passed", result.stdout)
