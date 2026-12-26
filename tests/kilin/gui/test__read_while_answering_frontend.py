"""Check that other chats can be read while an answer is generated.

The tests run the functions of the page with Node.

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


_READ = r"""
const [chat] = E.opened.conversations;
const conversations = [chat, { ...chat, conversation_id: "other",
  name: "Other" }];
const item = (name) => page.querySelectorAll(".conversation-item").find(
  (one) => text(one) === name);
const unread = () => page.querySelectorAll(".conversation-item.unread").map(
  text);
const read = () => {
  assert.equal(item("Other").disabled, false);
  click(item("Other"));
  assert.deepEqual(asked("viewConversation"), [["other"]]);
  send("conversation_viewed", { conversation_id: "other", turns: [{
    ...E.opened.turns[0], conversation_turn_uuid: "read",
    question: "Which laser?", answer: "This [1].",
    evidence: [{ citation: 1, location: "sources/a.md" }] }] });
};
send("projects", { projects: [{ name: "Mine", project: E.opened.project,
  type_id: "writing", available: true }] });
send("opened", { ...E.opened, conversations });
enter("question", "Why not?");
click("send");
"""


class TestReadingInThePage(PageFixture):

    def test_only_reading_is_possible_during_an_answer(self) -> None:
        self.page(_READ + r"""
for (const one of [".conversation-delete", ".project-item",
  ".message-branch"]) assert.ok(at(one).disabled, one);
assert.equal(at("send").disabled, false);
read();
assert.match(text(at("conversation").children[0]), /^Which laser\?/);
// Stop belongs to the chat that gets the answer.
assert.ok(at("send").disabled);
// Sources are looked up for the chat that is read, and it has no branches.
click(at("conversation").querySelector(".answer-message button"));
assert.deepEqual(asked("previewReference").map((values) => values.slice(0, 3)),
  [["other", "read", 0]]);
click(".message-branch");
branchFromMessage(at("conversation").children[0], true, "");
assert.deepEqual([asked("branchConversation"), asked("newConversation")],
  [[], []]);
""")

    def test_answer_marks_its_chat_as_unread(self) -> None:
        self.page(_READ + r"""
read();
const [other] = at("conversation").children;
const selected = selectedTurn;
send("answered", E.answered);
// The chat that is read stays as it is.
assert.deepEqual(at("conversation").children, [other]);
assert.equal(selectedTurn, selected);
assert.deepEqual(unread(), [chat.name]);
assert.equal(busy, false);
click(item(chat.name));
assert.deepEqual(unread(), []);
assert.equal(at("conversation").children.length, 3);
// Every way to a chat ends the reading.
for (const event of ["opened", "conversation_opened"]) {
  send(event, { ...E.opened, conversations });
  enter("question", "Why not?");
  click("send");
  read();
  send(event, { ...E.opened, conversations });
  assert.equal(at("conversation").children.length, 2);
  assert.equal(at("send").disabled, false);
}
""")


class TestReadWhileAnsweringFrontend(unittest.TestCase):
    """Show another chat read-only; keep the answer where it belongs."""

    def test_unread_chats_look_different(self):
        styles = (_WEB / "styles.css").read_text(encoding="utf-8")
        self.assertIn(".conversation-item.unread", styles)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_read_another_chat_and_come_back(self):
        """Ask Qt for the chat, show it, then restore the answering one."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const asked = [];
const bridge = { viewConversation: (id) => asked.push(id) };
let answeringConversationId = "a";
let activeConversationId = "a";
let reading = null;
let currentTurnCount = 3;
let lastConversationData = { conversations: [] };
const unreadConversations = new Set(["a"]);
let shown = ["answer in a"];
const conversation = {
  get childNodes() { return shown; },
  replaceChildren(...nodes) { shown = nodes; },
};
const conversationScroll = { scrollTop: 40 };
const addTurn = (turn) => shown.push(turn.question);
const clearReferences = () => {};
const highlightMemoryOrigin = () => {};
const renderConversations = () => {};
const updateChatSummary = (count) => { currentTurnCount = count; };
const updateSendButton = () => {}, requestRegeneration = () => {};
"""
        for name in (
            "readConversation", "showReadConversation", "returnToAnswer",
            "addTurns",
        ):
            script += _function(source, name)
        script += r"""
// The answering chat itself opens as usual.
assert.equal(readConversation({ conversation_id: "a" }), false);
// Another chat is asked for once, from Qt.
assert.equal(readConversation({ conversation_id: "b", name: "B" }), true);
readConversation({ conversation_id: "b", name: "B" });
assert.deepEqual(asked, ["b"]);
showReadConversation([
  { question: "Q in b", conversation_turn_uuid: "1" },
  { question: "Again", conversation_turn_uuid: "2", parameters: {} },
  { question: "Again", conversation_turn_uuid: "3",
    parameters: { replaces_turn_uuid: "2" } },
]);
// A replaced answer is no turn of its own.
assert.deepEqual(shown, ["Q in b", "Again"]);
assert.equal(currentTurnCount, 2);
// Clicking the answering chat goes back, and it is no longer unread.
assert.equal(readConversation({ conversation_id: "a" }), true);
assert.deepEqual(shown, ["answer in a"]);
assert.equal(currentTurnCount, 3);
assert.equal(conversationScroll.scrollTop, 40);
assert.equal(reading, null);
assert.equal(unreadConversations.has("a"), false);
// Once the answer is done, other chats open through the engine again.
answeringConversationId = "";
assert.equal(readConversation({ conversation_id: "b", name: "B" }), false);
console.log("reading passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("reading passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
