"""Exercise KíLín's own yes/no dialog.

Run the production ``askKilin`` function in Node with a stub dialog, and
check that the questions moved off the system pop-up use it. Rendering is
covered only by the Qt/WebEngine smoke test and manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    extract_function as _function,
    run_node,
)
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"


class TestQuestionsOfThePage(PageFixture):
    """Every question stands in the dialog of KíLín, and "no" does nothing."""

    def test_deleting_a_chat_a_source_or_an_output(self) -> None:
        self.page(r"""
const files = ["outputs/", "outputs/a.md", "sources/", "sources/b.md"];
send("opened", { ...E.opened, workspace_files: files });
const [{ conversation_id, name }] = E.opened.conversations;
for (const [ask, title, method, value] of [
  [() => click(".conversation-delete"), `Delete “${name}”?`,
    "deleteConversation", [conversation_id]],
  [() => removeSource("sources/b.md", true), "Delete “b.md”?",
    "removeProjectSources", ['["sources/b.md"]']],
  [() => deleteFromFolder("outputs", "outputs/a.md", true),
    "Delete “a.md”?", "editFolder", [JSON.stringify({
      folder: "outputs", operation: "remove", paths: ["outputs/a.md"] })]],
]) {
  ask();
  assert.equal(text("kilin-ask-title"), title);
  assert.equal(shown("kilin-ask-other"), false);
  await answer("cancel");
  assert.deepEqual(asked(method), []);
  ask();
  await answer("confirm");
  assert.deepEqual(asked(method), [value]);
  setBusy(false);
}
""")

    def test_file_with_a_taken_name_is_replaced_or_gets_a_number(self):
        self.page(r"""
send("opened", { ...E.opened,
  workspace_files: ["outputs/", "outputs/a.md"] });
const add = () => signals.folderFilesSelected("outputs", "add",
  ["/other/a.md", "/other/b.md"]);
for (const [button, replace] of [["confirm", [true]], ["other", [false]],
  ["cancel", []]]) {
  add();
  assert.equal(text("kilin-ask-title"), "“a.md” is already in outputs");
  assert.deepEqual([text("kilin-ask-confirm"), text("kilin-ask-other")],
    ["Replace", "Keep both"]);
  await answer(button);
  assert.deepEqual(asked("editFolder").map(
    ([request]) => JSON.parse(request).replace), replace);
  setBusy(false);
}
""")

    def test_opening_a_file_or_a_project_that_exists(self) -> None:
        self.page(r"""
send("opened", E.opened);
for (const [button, opened] of [["cancel", []],
  ["confirm", [["outputs/a.md"]]]]) {
  openWorkspaceFile("outputs/a.md");
  assert.match(text("kilin-ask-title"), /^Open “a\.md”/);
  await answer(button);
  assert.deepEqual(asked("openWorkspaceFile"), opened);
}
for (const [button, resumed] of [["cancel", []], ["confirm", [["/p"]]]]) {
  send("workspace_conflict", { message: "Taken.", workspace: "/p",
    existing_project: true });
  assert.equal(text("kilin-ask-title"), "Open the existing project?");
  await answer(button);
  assert.deepEqual(asked("resumeProject"), resumed);
}
""")


class TestKilinDialogsFrontend(unittest.TestCase):
    """Ask in a KíLín dialog instead of the system pop-up."""

    def test_no_system_pop_ups_are_left(self):
        """Every question asks in the KíLín dialog."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        self.assertNotRegex(source, r"(^|[^.\w])(alert|confirm|prompt)\(")

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_answer_follows_the_button_pressed(self):
        """Confirm gives true, the third button "other", else false."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const focused = [];
function element(id) {
  const classes = new Set();
  return {
    id, textContent: "", focus() { focused.push(id); },
    classList: {
      toggle(name, on) {
        if (on) classes.add(name); else classes.delete(name);
      },
      contains(name) { return classes.has(name); },
    },
  };
}
const dialog = {
  returnValue: "x", open: false, listeners: [],
  addEventListener(type, listener) { this.listeners.push(listener); },
  showModal() { this.open = true; },
  close(value) {
    this.open = false;
    if (value !== undefined) this.returnValue = value;
    const listeners = this.listeners;
    this.listeners = [];
    listeners.forEach((listener) => listener());
  },
};
const parts = {};
const byId = (id) => id === "kilin-ask" ? dialog
  : (parts[id] = parts[id] || element(id));
"""
        script += _function(source, "askKilin")
        script += r"""
(async () => {
  let answer = askKilin("Delete “Notes”?", "KíLín moves it.", "Delete");
  assert.equal(dialog.open, true);
  assert.equal(parts["kilin-ask-title"].textContent, "Delete “Notes”?");
  const message = parts["kilin-ask-message"];
  assert.equal(message.textContent, "KíLín moves it.");
  assert.equal(message.classList.contains("hidden"), false);
  assert.equal(parts["kilin-ask-confirm"].textContent, "Delete");
  // No third label: only Cancel and the action show.
  const other = parts["kilin-ask-other"];
  assert.equal(other.classList.contains("hidden"), true);
  // Cancel has focus first, so Enter does not confirm by accident.
  assert.deepEqual(focused, ["kilin-ask-cancel"]);
  dialog.close("confirm");
  assert.equal(await answer, true);
  // No message: only the question shows.
  answer = askKilin("Again?", "", "Delete");
  assert.equal(message.classList.contains("hidden"), true);
  dialog.close("cancel");
  assert.equal(await answer, false);
  // Escape closes without a value; a stale "confirm" must not count.
  dialog.returnValue = "confirm";
  answer = askKilin("Once more?", "KíLín asks once more.", "Delete");
  dialog.close();
  assert.equal(await answer, false);
  answer = askKilin("Taken?", "", "Replace", "Keep both");
  assert.equal(other.textContent, "Keep both");
  assert.equal(other.classList.contains("hidden"), false);
  dialog.close("other");
  assert.equal(await answer, "other");
  console.log("kilin dialog passed");
})().catch((error) => { console.error(error); process.exit(1); });
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("kilin dialog passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
