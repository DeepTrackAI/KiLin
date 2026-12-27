"""Exercise the Copy, Branch from here, and time row under each message.

Run the production ``messageTime`` and ``answerCopyText`` functions in Node,
and check that saved and newly answered turns get the row under both the
question and the answer, shown on hover or keyboard focus. Rendering and the
clipboard are covered only by the Qt/WebEngine smoke test and manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import os
from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    extract_function as _function,
    run_node,
)
from tests.kilin.gui._page_support import PageFixture

_ROOT = Path(__file__).resolve().parents[3]
_APP = _ROOT / "kilin/gui/web/app.js"
_STYLES = _ROOT / "kilin/gui/web/styles.css"


class TestMessageActionsInThePage(PageFixture):

    def test_every_message_has_its_row(self) -> None:
        """Saved and new turns, under the question and under the answer."""

        self.page(r"""
send("opened", E.opened);
enter("question", "Why not?");
click("send");
send("answered", { ...E.answered, turn: { ...E.answered.turn,
  question: "Why not?", answer: "<think>So.</think>Because [2].",
  evidence: [1, 2].map((citation) => ({ citation, location: "a.md" })) } });
const turns = at("conversation").children;
assert.equal(turns.length, 3);
const texts = [];
for (const turn of turns) {
  assert.deepEqual(turn.children.map(
    (part) => part.className.split(" ")[0]), ["user-message",
    "message-actions", "answer-duration", "answer-message",
    "message-actions"]);
  for (const row of turn.querySelectorAll(".message-actions")) {
    assert.deepEqual(row.children.slice(0, 2).map((item) => item.title),
      ["Copy", "Branch from here"]);
    assert.equal(row.querySelectorAll(".message-feedback").length, 2);
    click(row.children[0]);
    texts.push(...asked("copyText").flat());
  }
}
// The page may not write the clipboard, so Qt does. An answer is copied
// without its thinking and with the numbers that the page shows.
assert.deepEqual(texts.slice(-2), ["Why not?", "Because [1]."]);
""")

    def test_branch_keeps_the_turns_up_to_the_message(self) -> None:
        self.page(r"""
send("opened", E.opened);
const branch = (turn, row) => at("conversation").children[turn]
  .querySelectorAll(".message-branch")[row];
for (const [turn, row, method, kept] of [
  [0, 0, "newConversation", []], [0, 1, "branchConversation", [1]],
  [1, 0, "branchConversation", [1]], [1, 1, "branchConversation", [2]],
]) {
  click(branch(turn, row));
  assert.deepEqual(asked(method), [kept]);
  // Nothing else can be branched meanwhile.
  assert.ok(busy && branch(0, 0).disabled);
  setBusy(false);
}
""")


class TestMessageActionsFrontend(unittest.TestCase):
    """Copy a message or see when it was sent."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_branch_keeps_turns_up_to_the_message(self):
        """An answer keeps its turn; a question keeps those before it."""

        source = _APP.read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const sent = [];
const bridge = {
  branchConversation: (count) => sent.push(count),
  newConversation: () => sent.push("new"),
};
const box = { value: "", style: {}, scrollHeight: 54, focus() {} };
const byId = (id) => {
  assert.equal(id, "question");
  return box;
};
let busy = false;
let branchDraft = null;
let reading = null;
const busyCalls = [];
const setBusy = (value, message) => {
  busy = value;
  busyCalls.push(message);
};
const first = {}, stopped = {}, second = {}, replaced = {}, third = {};
const shownTurns = new WeakMap([
  [first, { index: 0, earlier: [] }], [second, { index: 1, earlier: [] }],
  [replaced, { index: 2, earlier: [] }],
  [third, { index: 3, earlier: [{ index: 2 }] }],
]);
let shown = [first, stopped, second];
const conversation = {
  querySelector(selector) {
    assert.equal(selector, ".turn");
    return shown[0] || null;
  },
};
"""
        for name in ("resizeQuestionInput", "setQuestionDraft"):
            script += _function(source, name)
        script += _function(source, "openEmptyChat")
        script += _function(source, "branchFromMessage")
        script += r"""
// From the second answer: keep both turns.
branchFromMessage(second, true, "");
assert.deepEqual(sent, [2]);
assert.equal(branchDraft, "");
assert.deepEqual(busyCalls, ["Branching this conversation…"]);
// Busy: nothing more is sent.
branchFromMessage(first, true, "");
assert.deepEqual(sent, [2]);
busy = false;
// From the second question: keep the first turn, put the question back.
branchFromMessage(second, false, "Why?");
assert.deepEqual(sent, [2, 1]);
assert.equal(branchDraft, "Why?");
busy = false;
// From the first question: nothing to keep, so an empty chat, which the
// engine reuses if one is unused, with the question to edit.
branchFromMessage(first, false, "Hello");
assert.deepEqual(sent, [2, 1, "new"]);
assert.equal(branchDraft, "Hello");
busy = false;
// A stopped answer was never saved and cannot be branched from.
branchFromMessage(stopped, true, "");
assert.deepEqual(sent, [2, 1, "new"]);
// After a replaced answer: it is the last one of the branch.
branchFromMessage(replaced, true, "");
busy = false;
// After the answer that replaced it: both are kept.
branchFromMessage(third, true, "");
busy = false;
// From their question: without either of them.
branchFromMessage(third, false, "Which?");
busy = false;
assert.deepEqual(sent.splice(3), [3, 4, 2]);
// New chat on a chat with no turns stays there: no new file, and what is
// typed already stays as well.
shown = [];
box.value = "Again";
openEmptyChat("");
assert.deepEqual(sent, [2, 1, "new"]);
assert.equal(box.value, "Again");
console.log("branch from message passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("branch from message passed", result.stdout)

    def test_row_shows_on_hover_and_focus(self):
        """Hidden until the message is hovered or the row has focus."""

        styles = _STYLES.read_text(encoding="utf-8")
        start = styles.index(".message-actions {")
        self.assertIn("opacity: 0", styles[start : styles.index("}", start)])
        for selector in (
            ".user-message:hover + .message-actions",
            ".answer-message:hover + .message-actions",
            ".message-actions:focus-within",
        ):
            self.assertIn(selector, styles)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_time_and_copy_text(self):
        """Short times, and copied answers use the shown citations."""

        source = _APP.read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
"""
        script += source[
            source.index("const MESSAGE_MONTHS") : source.index(
                "\n", source.index("const MESSAGE_MONTHS")
            )
            + 1
        ]
        for name in ("messageTime", "messageDay", "splitThinking",
                     "answerCopyText"):
            script += _function(source, name)
        script += r"""
const now = new Date("2026-10-28T16:00:00Z");
assert.equal(messageTime("2026-10-28T14:05:09+00:00", now), "14:05");
assert.equal(messageTime("2026-03-02T09:30:00Z", now), "2 Mar 09:30");
assert.equal(
  messageTime("2025-10-28T23:59:00Z", now), "28 Oct 2025 23:59"
);
assert.equal(messageTime("", now), "");
assert.equal(messageTime("not a time", now), "");
// Copied answers drop thinking and use the numbers the user sees.
const labelsForTurn = () => ({
  labels: new Map([[143, 1], [7, 2], [422, 3]]), cited: 2,
});
assert.equal(
  answerCopyText({
    answer: "<think>plan</think>\nPipelines [143]. Both [143, 7]. "
      + "Year [2024].",
  }),
  "Pipelines [1]. Both [1, 2]. Year [2024].",
);
console.log("message actions passed");
"""
        result = run_node(script, env={**os.environ, "TZ": "UTC"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("message actions passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
