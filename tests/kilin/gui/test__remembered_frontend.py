"""Verify what the desktop page does with the entries that KíLín remembers.

These Node.js tests execute the production class with a small DOM. The core
keeps the entries and decides where they hold; the page draws them and sends
what the user clicks. The layout is covered only by manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    PAGE_DOM,
    run_node,
)
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"

_PAGE = r"""
let idle = true;
const sent = [], asked = [], told = [], turns = [];
document.querySelectorAll = (x) => conversation.querySelectorAll(x);
const page = new globalThis.RememberedEntries({
  changeRemembered: (raw) => sent.push(JSON.parse(raw)) }, {
  chat: () => ({ project: "/project", conversation_id: "chat" }),
  idle: () => idle, turns: () => turns, ask: (item) => asked.push(item),
  changed: (data) => told.push(data.error ?? data.revision),
});
// A turn as app.js draws it: message, its icons, answer, its icons.
const add = (id, parameters = {}, earlier = []) => {
  const element = new Node("article"), user = new Node("div");
  const answer = new Node("div"), below = new Node("div");
  const turn = { conversation_turn_uuid: id, question: "Q", parameters };
  element.className = "turn"; answer.className = "answer-message";
  element.dataset.turnIndex = String(turns.length);
  user.className = "message-actions user-actions";
  below.className = "message-actions";
  user.append(page.icon(turn, "user"));
  below.append(...[page.icon(turn, "assistant")].filter(Boolean));
  page.below(answer, turn);
  element.append(user, answer, below); conversation.append(element);
  turns.push({ element, turn, earlier: earlier.map(
    (uuid) => ({ conversation_turn_uuid: uuid })) });
  return element;
};
const entry = (turn_uuid, text, values = {}) => ({ turn_uuid, role: "user",
  number: 1, text, project: false, question: 1, conversation_id: "",
  name: "", ...values });
const show = (remembered, forgotten = [], revision = "r1") =>
  page.show({ remembered, forgotten, revision });
const reply = (values = {}) => page.changed({ project: "/project",
  request_id: sent.at(-1).request_id, operation: sent.at(-1).operation,
  remembered: [], forgotten: [], revision: "r2", ...values });
const buttons = (node) => node.querySelectorAll(
  ".remembered-change, .remembered-instead");
const names = (node) => buttons(node).map((x) => x.textContent);
const press = (node, name) => buttons(node).find(
  (x) => x.textContent === name).click();
const icon = (node, role) => node.querySelector(
  `.message-remember[data-role=${role}]`);
const notes = (node) => node.querySelectorAll(".remembered-note").map(
  (x) => [x.dataset.role, ...x.querySelectorAll("span").map(
    (label) => label.textContent)]);
"""


class TestRememberedInTheRows(PageFixture):

    def test_message_is_remembered_from_its_row(self) -> None:
        """The outline has it then, and its icon takes it back."""

        self.page(r"""
send("opened", E.opened);
const [[request]] = asked("requestOutline");
send("outline", { ...E.outline, ...JSON.parse(request) });
const icon = () => at(".message-remember");
assert.equal(icon().title, "Remember this");
click(icon());
const [[change]] = asked("changeRemembered");
const { operation, turn_uuid, role, request_id } = JSON.parse(change);
assert.deepEqual([operation, turn_uuid, role],
  ["remember", E.opened.turns[0].conversation_turn_uuid, "user"]);
const entry = { conversation_id: E.opened.active_conversation_id, turn_uuid,
  role, number: 1, question: 1, text: "What is RFE?", project: false };
send("remembered", { project: E.opened.project, request_id, operation,
  conversation_id: entry.conversation_id, remembered: [entry],
  forgotten: [], revision: "next" });
assert.match(text("outline-remembered-list"), /What is RFE\?/);
assert.notEqual(icon().title, "Remember this");
setBusy(true);
assert.ok(icon().disabled);
setBusy(false);
click(icon());
assert.equal(JSON.parse(asked("changeRemembered")[0][0]).operation, "forget");
""")

    def test_answer_says_what_it_was_asked_to_remember(self) -> None:
        self.page(r"""
send("opened", E.opened);
enter("question", "Remember <b>that</b>.");
click("send");
send("answered", { ...E.answered, turn: { ...E.answered.turn, parameters: {
  remembered: { shown: ["Always use <b>metres</b>."] } } } });
const quote = at("conversation").children.at(-1).querySelector(
  ".remembered-shown blockquote");
assert.equal(quote.textContent, "Always use <b>metres</b>.");
""")


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestRememberedEntries(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (_WEB / "remembered_entries.js").read_text(
            encoding="utf-8").replace('"use strict";', "")

    def _run(self, script: str) -> None:
        """Run a script with the production class and a small page."""

        result = run_node(PAGE_DOM + self.source + _PAGE + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_buttons_below_a_confirmation(self) -> None:
        self._run(r"""
const made = [{ text: "Use metres.", project: false }];
const turn = add("a", { intent: "remembering", remembered: { made } });
const box = () => turn.querySelector(".remembered-confirmed");
const state = () => box().querySelectorAll("span").map((x) => x.textContent);
const all = ["For the whole project", "Remove", "Answer this instead"];
show([entry("a", "Use metres.")]);
assert.deepEqual([names(box()), state()], [all, []]);
assert.equal(turn.querySelector(".answer-message").contains(box()), true);
// There is no icon below the answer, and no second note with the words.
assert.equal(icon(turn, "assistant"), null);
assert.deepEqual(notes(turn), []);
press(box(), "For the whole project");
assert.deepEqual(sent, [{ project: "/project", conversation_id: "chat",
  operation: "for_project", turn_uuid: "a", role: "user", number: null,
  revision: "r1", request_id: 1 }]);
assert.ok(buttons(box()).every((x) => x.disabled));
reply({ remembered: [entry("a", "Use metres.", { project: true })] });
assert.deepEqual([names(box()), state()],
  [all.slice(1), ["Now for the whole project."]]);
assert.deepEqual([told, page.revision], [["r2"], "r2"]);
press(box(), "Remove");
assert.deepEqual([sent[1].operation, sent[1].revision], ["forget", "r2"]);
reply({ forgotten: [1], revision: "r3" });
assert.deepEqual([names(box()), state()],
  [all.slice(2), ["No longer remembered."]]);
""")

    def test_answer_this_instead(self) -> None:
        self._run(r"""
const made = [{ text: "Use metres.", project: false }];
const one = add("a", { intent: "remembering", remembered: { made } });
const full = add("b", { intent: "remembering" });
show([entry("a", "Use metres.")], [2]);
press(one, "Answer this instead");
// First the entry goes: it must not reach the answer.
assert.deepEqual([sent[0].operation, sent[0].number, asked.length],
  ["forget", null, 0]);
reply({ error: "Changed." }); assert.deepEqual(asked, []);
press(one, "Answer this instead"); reply({ forgotten: [1, 2] });
assert.deepEqual(asked, [one]);
// Nothing to remove, neither a second time nor where there was no place.
press(one, "Answer this instead"); press(full, "Answer this instead");
assert.deepEqual([asked, sent.length], [[one, one, full], 2]);
assert.deepEqual(full.querySelectorAll("span"), []);
""")

    def test_what_is_remembered_of_a_message_that_is_answered(self) -> None:
        self._run(r"""
const turn = add("a", { intent: "question_answering" });
show([entry("a", "Two lasers."), entry("a", "Use metres.",
  { number: 2, project: true }), entry("other", "Elsewhere.")]);
assert.deepEqual(notes(turn), [["user",
  "Remembered for this chat: “Two lasers.”",
  "Remembered for the whole project: “Use metres.”"]]);
const note = turn.querySelector(".remembered-note");
assert.equal(turn.children.indexOf(note), 1);
assert.deepEqual(names(note), ["For the whole project", "Remove", "Remove"]);
// Each line changes its own entry.
buttons(note)[2].click(); assert.equal(sent[0].number, 2);
reply({ remembered: [entry("a", "Two lasers.")] });
assert.deepEqual(notes(turn),
  [["user", "Remembered for this chat: “Two lasers.”"]]);
// Unchanged lines stay, and with them the focus.
const line = turn.querySelector(".remembered-controls");
page.refresh();
assert.equal(turn.querySelector(".remembered-controls"), line);
show([]); assert.deepEqual(notes(turn), []);
""")

    def test_icon_remembers_a_message_and_takes_it_back(self) -> None:
        self._run(r"""
const turn = add("b", {}, ["a"]);
show([]);
const on = (role) => icon(turn, role).classList.contains("feedback-active");
assert.deepEqual([on("user"), icon(turn, "user").title,
  icon(turn, "assistant").disabled], [false, "Remember this", false]);
icon(turn, "assistant").click();
assert.deepEqual([sent[0].operation, sent[0].turn_uuid, sent[0].role,
  sent[0].number], ["remember", "b", "assistant", null]);
reply({ remembered: [entry("b", "It is 25 ms.", { role: "assistant" }),
  entry("a", "Use metres.")] });
assert.deepEqual([on("user"), on("assistant")], [true, true]);
const rows = turn.children.filter((x) => x.matches(".message-actions"));
assert.ok(rows.every((x) => x.classList.contains("feedback-selected")));
assert.deepEqual(notes(turn), [
  ["user", "Remembered for this chat: “Use metres.”"],
  ["assistant", "Remembered for this chat: “It is 25 ms.”"]]);
// An entry can belong to the answer that this one replaced.
icon(turn, "user").click();
assert.deepEqual([sent[1].operation, sent[1].turn_uuid, sent[1].number],
  ["forget", "a", null]);
// Nothing was saved: everything stays, and the page tells why.
reply({ error: "KíLín can remember 40 things." });
assert.deepEqual([on("user"), icon(turn, "user").disabled, told],
  [true, false, ["r2", "KíLín can remember 40 things."]]);
""")

    def test_entries_that_an_answer_is_about(self) -> None:
        self._run(r"""
const turn = add("a", { remembered: { given: ["Two sites.", "In German."],
  shown: ["Two sites."] } });
const box = turn.querySelector(".remembered-shown");
assert.deepEqual(box.children.map((x) => [x.tag, x.textContent]),
  [["p", "You asked KíLín to remember:"], ["blockquote", "Two sites."]]);
// These are part of the saved answer: a change does not touch them.
show([]); assert.equal(box.children.length, 2);
const other = add("b", { remembered: { given: ["In German."] } });
assert.equal(other.querySelector(".remembered-shown"), null);
""")

    def test_list(self) -> None:
        self._run(r"""
const opened = [];
page.show({ remembered: [], forgotten: [], revision: "r1" });
const lines = page.list([entry("a", "Use metres.", { conversation_id: "x" }),
  entry("b", "Old <b>lasers</b>.", { question: 0, project: true })],
  (item) => (item.project ? "Whole project" : "This chat"),
  (item) => opened.push(item.text));
conversation.append(...lines);
assert.deepEqual(lines.map((x) => [x.children[0].tag,
  x.children[0].textContent, x.querySelector("span").textContent, names(x)]),
  [["button", "Use metres.", "This chat", ["For the whole project", "Remove"]],
    ["p", "Old <b>lasers</b>.", "Whole project", ["Remove"]]]);
lines[0].children[0].click(); assert.deepEqual(opened, ["Use metres."]);
// The chat of the entry, not the one on screen.
press(lines[0], "Remove");
assert.deepEqual([sent[0].conversation_id, sent[0].number], ["x", 1]);
""")

    def test_nothing_can_be_changed_during_an_answer(self) -> None:
        self._run(r"""
const made = [{ text: "Use metres.", project: false }];
const turn = add("a", { intent: "remembering", remembered: { made } });
const locked = () => [icon(turn, "user"), ...buttons(turn)].map(
  (x) => x.disabled);
// Nothing is known yet about a chat that was just opened.
page.show(null); assert.deepEqual(locked(), [true, true]);
show([entry("a", "Use metres.")]);
assert.deepEqual(locked(), [false, false, false, false]);
idle = false; page.refresh();
assert.deepEqual(locked(), [true, true, true, true]);
press(turn, "Remove"); assert.deepEqual(sent, []);
idle = true; page.refresh(); press(turn, "Remove");
// Another request does not end it, nor the switch of the overview.
page.changed({ request_id: 9, operation: "forget" });
page.changed({ request_id: 1, operation: "keep_out" });
assert.deepEqual([told, locked()[0]], [[], true]);
reply(); assert.deepEqual([told, locked()[0]], [["r2"], false]);
""")


class TestRememberedInThePage(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (_WEB / "app.js").read_text(encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
