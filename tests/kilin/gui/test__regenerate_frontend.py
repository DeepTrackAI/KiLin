"""Verify how the desktop page regenerates answers and folds earlier ones.

These Node.js tests execute production ``app.js`` functions with a small DOM.
The page decides nothing by itself: it asks the core whether the last answer
can be regenerated, sends the settings of the question box, and shows what a
saved chat says about replaced answers.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import extract_function, run_node

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"

# Elements with the few features and selectors that the functions use.
_DOM = r"""
const assert = require("node:assert/strict");
class Node {
  constructor(tag) {
    Object.assign(this, {
      tag, children: [], parent: null, dataset: {}, textContent: "",
      className: "", title: "", attributes: {}, handlers: {}, open: false,
    });
    const names = () => this.className.split(" ").filter(Boolean);
    const set = (list) => { this.className = list.join(" "); };
    this.classList = {
      add: (...added) => set([...new Set([...names(), ...added])]),
      remove: (...gone) => set(names().filter((x) => !gone.includes(x))),
      contains: (name) => names().includes(name),
      toggle: (name, on) => this.classList[on ? "add" : "remove"](name),
    };
  }
  setAttribute(name, value) { this.attributes[name] = value; }
  getAttribute(name) { return this.attributes[name] ?? null; }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  click() { this.handlers.click({ stopPropagation() {} }); }
  append(...items) {
    for (const item of items) {
      item.remove(); item.parent = this; this.children.push(item);
    }
  }
  remove() {
    const { parent } = this;
    if (parent) parent.children = parent.children.filter((x) => x !== this);
    this.parent = null;
  }
  place(items, offset) {
    const { parent } = this;
    items.forEach((x) => x.remove());
    const index = parent.children.indexOf(this) + offset;
    parent.children.splice(index, 0, ...items);
    items.forEach((x) => { x.parent = parent; });
  }
  after(...items) { this.place(items, 1); }
  replaceWith(...items) { this.place(items, 0); this.remove(); }
  replaceChildren(...items) {
    [...this.children].forEach((x) => x.remove());
    this.append(...items);
  }
  contains(node) {
    return node === this || this.children.some((x) => x.contains(node));
  }
  closest(selector) {
    return this.matches(selector) ? this
      : this.parent?.closest(selector) ?? null;
  }
  scrollIntoView() {}
  all() { return this.children.flatMap((x) => [x, ...x.all()]); }
  matches(selector) {
    const has = (name) => this.classList.contains(name);
    return selector.split(", ").some((one) => {
      const excluded = [...one.matchAll(/:not\(\.([\w-]+)\)/g)];
      const simple = one.replace(/:not\(.*?\)/g, "");
      const index = simple.match(/\[data-turn-index="(\d+)"\]/);
      return !excluded.some(([, name]) => has(name))
        && [...simple.matchAll(/\.([\w-]+)/g)].every(([, x]) => has(x))
        && (!index || this.dataset.turnIndex === index[1]);
    });
  }
  querySelectorAll(selector) {
    return selector.startsWith(":scope > ")
      ? this.children.filter((x) => x.matches(selector.slice(9)))
      : this.all().filter((x) => x.matches(selector));
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}
const document = { createElement: (tag) => new Node(tag) };
const fields = {};
const byId = (id) => (fields[id] ||= new Node("div"));
const conversation = new Node("div"), activity = new Node("div");
const conversationScroll = {}, error = byId("error");
"""

# The parts of the page that other tests cover.
_PAGE = _DOM + r"""
let ready = true, busy = false, reading = null;
let pendingTurn = null, stoppedTurn = null;
let openProjectPath = "/project", activeConversationId = "chat";
let answeringConversationId = "", currentTurnCount = 0, phaseTimer = null;
let selectedModelLevel = 2, selectedDepthStep = 1;
let unansweredQuestion = "", unansweredSeed = "";
let memoryNavigation = null, chosen = null, lastConversationData = null;
const unreadConversations = new Set();
const shownTurns = new WeakMap();
const regeneration = {
  requestId: 0, timer: null, turnUuid: "", reason: null,
};
const sent = [], asked = [], branches = [];
const bridge = {
  regenerateAnswer: (...values) => sent.push(values),
  requestRegeneration: (raw) => asked.push(JSON.parse(raw)),
};
byId("effort-button").textContent = "Lagom · 10";
const refreshFeedbackControls = () => {}, selectTurn = () => {};
const bindAnswerSelection = () => {}, appendMemoryProvenance = () => {};
const pointToSourceControls = () => {}, renderConversations = () => {};
const stopPhaseAnimation = () => {}, resetAnswerStages = () => {};
const paintPendingTurn = () => {}, queueAnswerStage = () => {};
const answerCopyText = (turn) => turn.answer, messageTime = (time) => time;
const fillQuestion = (node, text) => { node.textContent = text; };
const renderAnswer = (node, turn) => { node.textContent = turn.answer; };
const splitAttached = (question) => ({ question });
const usageSum = () => 0, formatDuration = () => "1s";
const timelineSteps = () => [];
// Only a stopped answer gets a line of its own here.
const renderTimeline = (record) => {
  if (!record) return null;
  const line = new Node("details"), list = new Node("ol");
  list.className = "answer-timeline";
  list.insertBefore = (x) => list.append(x);
  line.append(new Node("summary"), list);
  line.querySelector = (x) => line.children[x === "summary" ? 0 : 1];
  return line;
};
const appendFeedbackActions = (row) => row.append(new Node("save"));
const updateChatSummary = (count) => { currentTurnCount = count; };
const branchFromMessage = (item, withAnswer) => {
  branches.push([item.dataset.turnIndex, withAnswer]);
};
const messageActions = (text, time, label, onBranch) => {
  const row = new Node("div"), branch = new Node("button");
  row.className = "message-actions"; branch.className = "message-branch";
  branch.addEventListener("click", onBranch); row.append(branch);
  return row;
};
const questionSettings = () => chosen;
const setQuestionSeed = (seed) => { byId("effort-seed").value = seed; };
const setQuestionDraft = (text) => { byId("question").value = text; };
byId("question").value = "";
const setBusy = (value) => { busy = value; requestRegeneration(); };
globalThis.setInterval = () => 1;
let waiting = [];
globalThis.setTimeout = (task) => waiting.push(task);
globalThis.clearTimeout = (id) => { if (id) waiting[id - 1] = null; };
const later = () => {
  const tasks = waiting;
  waiting = []; regeneration.timer = null;
  tasks.forEach((task) => task?.());
};
const turn = (uuid, question, answer, replaces) => ({
  conversation_turn_uuid: uuid, question, answer, timestamp: `time ${uuid}`,
  parameters: replaces ? { replaces_turn_uuid: replaces } : {},
});
const own = (item, name) => item.querySelector(`:scope > .${name}`);
const indexes = (items) => items.map((x) => x.dataset.turnIndex);
const page = () => conversation.children.map((x) => [
  x.className, x.dataset.turnIndex, own(x, "user-message")?.textContent ?? "",
  indexes(x.querySelectorAll(":scope > .earlier-answer")),
  own(x, "answer-message").textContent,
]);
const buttons = () => conversation.querySelectorAll(".message-regenerate");
const reply = (values) => receiveRegeneration({
  request_id: regeneration.requestId, project: "/project",
  conversation_id: "chat", reason: null, changes: [], ...values,
});
const chat = [turn("a", "One?", "1"), turn("b", "Two?", "first"),
  turn("c", "Two?", "second", "b"), turn("d", "Two?", "third", "c")];
"""

_FUNCTIONS = (
    "addTurns", "addTurn", "earlierAnswer", "turnWithEarlier",
    "savedTurnCount", "lastSavedTurn", "addMessageActions",
    "refreshRegenerate", "requestRegeneration", "receiveRegeneration",
    "regenerateAnswer", "restoreReplacedTurn", "addPendingTurn",
    "completePendingTurn", "keepStoppedTurn", "restoreUnansweredQuestion",
    "highlightMemoryOrigin",
)


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestRegenerateFrontend(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (_WEB / "app.js").read_text(encoding="utf-8")

    def _run(self, script: str) -> None:
        """Run a script with the page's functions for regenerating."""

        functions = "".join(
            extract_function(self.source, name) for name in _FUNCTIONS)
        result = run_node(_PAGE + functions + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_saved_chat_folds_replaced_answers(self) -> None:
        self._run(r"""
assert.equal(addTurns(chat), 2);
assert.deepEqual(page(), [
  ["turn", "0", "One?", [], "1"], ["turn", "3", "Two?", ["1", "2"], "third"],
]);
const [first, second] = conversation.querySelectorAll(".earlier-answer");
assert.deepEqual([first, second].map((x) => [
  x.tag, x.open, x.children[0].textContent,
  own(x, "answer-message").textContent,
]), [
  ["details", false, "Earlier answer · time b", "first"],
  ["details", false, "Earlier answer · time c", "second"],
]);
// Only the answer in use can be saved, liked or disliked.
const marks = (item) => item.all().filter((x) => x.tag === "save").length;
assert.deepEqual([marks(conversation), marks(first)], [4, 0]);
first.querySelector(".message-branch").click();
assert.deepEqual(branches, [["1", true]]);
""")

    def test_chat_that_ends_with_an_earlier_answer(self) -> None:
        """A branch can stop before the answer that replaced it."""

        self._run(r"""
assert.equal(addTurns(chat.slice(0, 3)), 2);
assert.deepEqual(page()[1], ["turn", "2", "Two?", ["1"], "second"]);
conversation.replaceChildren();
assert.equal(addTurns([]), 0);
assert.deepEqual(page(), []);
""")

    def test_button_is_under_the_last_answer_and_explains_itself(
        self,
    ) -> None:
        self._run(r"""
addTurns(chat); requestRegeneration();
assert.equal(buttons().length, 1);
const [button] = buttons();
assert.equal(button.closest(".turn"), lastSavedTurn());
assert.equal(button.parent, lastSavedTurn().children.at(-1));
const shown = () => [button.getAttribute("aria-disabled"), button.title];
// Until the core has answered, it cannot be used.
assert.deepEqual(shown(), ["true", "Regenerate"]);
later(); reply({ turn_uuid: "d" });
assert.deepEqual(shown(), [
  "false", "Regenerate with the current settings: Lagom · 10"]);
reply({ turn_uuid: "d", reason: "same_answer" });
assert.deepEqual(shown(), ["true", "The answer would be the same. "
  + "Change a setting below to get another one."]);
// An answer about another turn does not count.
reply({ turn_uuid: "c" });
assert.deepEqual(shown(), ["true", "Regenerate"]);
reply({ turn_uuid: "d" }); busy = true; refreshRegenerate();
assert.deepEqual(shown(), ["true", "Regenerate"]);
busy = false;
// A new last answer takes the button over.
addTurn(turn("e", "Three?", "3")); refreshRegenerate();
assert.deepEqual(indexes(buttons().map((x) => x.closest(".turn"))), ["4"]);
// None in a chat that is only read, or while an answer is generated.
reading = {}; refreshRegenerate(); assert.equal(buttons().length, 0);
reading = null; refreshRegenerate(); assert.equal(buttons().length, 1);
pendingTurn = {}; refreshRegenerate(); assert.equal(buttons().length, 0);
""")

    def test_core_is_asked_once_about_several_changes(self) -> None:
        self._run(r"""
requestRegeneration(); later();
assert.deepEqual(asked, []);  // Nothing to ask about in an empty chat.
addTurns(chat);
requestRegeneration(); selectedModelLevel = 4; requestRegeneration();
later();
assert.deepEqual(asked, [{ project: "/project", conversation_id: "chat",
  effort: { model: 4, search_depth: 1 }, request_id: 1 }]);
// A late answer to an earlier request, or about another chat, is ignored.
requestRegeneration(); later();
for (const other of [
  { request_id: 1 }, { project: "/other" }, { conversation_id: "x" },
]) {
  reply({ turn_uuid: "d", ...other });
  assert.equal(regeneration.turnUuid, "");
}
reply({ turn_uuid: "d" }); assert.equal(regeneration.turnUuid, "d");
reply({ error: "The chat is not open." });
assert.equal(regeneration.turnUuid, "");
// Not while the engine is busy, also if it became busy in between.
requestRegeneration(); busy = true; later();
requestRegeneration(); later();
assert.equal(asked.length, 2);
""")

    def test_settings_of_the_question_box_are_sent(self) -> None:
        self._run(r"""
currentTurnCount = addTurns(chat); requestRegeneration(); later();
const press = () => buttons()[0].click();
press(); assert.deepEqual(sent, []);  // Not usable yet.
reply({ turn_uuid: "d" });
press(); assert.deepEqual(sent, []);  // The settings are not ready.
chosen = { settings: { temperature: 0.7 }, seed: "77", effort: "{}" };
press();
const [uuid, effort, raw] = sent[0];
assert.deepEqual([uuid, effort, JSON.parse(raw)], ["d", "{}", {
  temperature: 0.7, _title_question: "Two?", _seed: "77" }]);
assert.equal(busy, true);
assert.equal(answeringConversationId, "chat");
assert.equal(byId("effort-seed").value, "");
assert.deepEqual(page()[1].slice(0, 4), [
  "turn pending", "4", "Two?", ["1", "2", "3"]]);
assert.equal(buttons().length, 0);
completePendingTurn(turn("e", "Two?", "fourth", "d"));
assert.deepEqual(page(), [["turn", "0", "One?", [], "1"],
  ["turn", "4", "Two?", ["1", "2", "3"], "fourth"]]);
// It is still the same question.
assert.equal(currentTurnCount, 2);
later(); reply({ turn_uuid: "e" }); chosen.seed = "";
press();
assert.equal("_seed" in JSON.parse(sent[1][2]), false);
""")

    def test_stop_brings_the_earlier_answer_back(self) -> None:
        self._run(r"""
addTurns(chat); requestRegeneration(); later(); reply({ turn_uuid: "d" });
const before = page();
chosen = { settings: {}, seed: "77", effort: "{}" };
buttons()[0].click();
// Stopped before any text: nothing is left of it.
keepStoppedTurn(pendingTurn); pendingTurn = null;
restoreUnansweredQuestion();
assert.deepEqual(page(), before);
assert.deepEqual([byId("question").value, byId("effort-seed").value],
  ["", "77"]);
setBusy(false); later(); reply({ turn_uuid: "d" });
buttons()[0].click();
// Stopped later: what was written stays below it, without the question.
Object.assign(pendingTurn, {
  streaming: true, body: { textContent: "Half" },
});
pendingTurn.answer.textContent = "Half";
keepStoppedTurn(pendingTurn); pendingTurn = null;
assert.deepEqual(page(), [...before,
  ["turn stopped", "4", "", [], "Half"]]);
assert.equal(conversation.children.at(-1).querySelector(
  ".stopped-note").textContent, "Interrupted, not saved");
assert.equal(lastSavedTurn().dataset.turnIndex, "3");
assert.equal(savedTurnCount(), 4);
// It goes with the next attempt. A stopped question stays.
addPendingTurn("Three?");
Object.assign(pendingTurn, {
  streaming: true, body: { textContent: "Part" },
});
pendingTurn.answer.textContent = "Part";
keepStoppedTurn(pendingTurn); pendingTurn = null;
setBusy(false); later(); reply({ turn_uuid: "d" });
buttons()[0].click();
assert.deepEqual(page().map((x) => [x[0], x[2]]), [
  ["turn", "One?"], ["turn pending", "Two?"], ["turn stopped", "Three?"]]);
""")

    def test_failure_brings_the_earlier_answer_back(self) -> None:
        failed = extract_function(self.source, "showError")
        start = failed.index("  if (pendingTurn) {")
        self._run(r"""
addTurns(chat); requestRegeneration(); later(); reply({ turn_uuid: "d" });
const before = page();
chosen = { settings: {}, seed: "", effort: "{}" };
const fail = () => {
""" + failed[start:failed.index("\n  }\n", start) + 5] + r"""
};
buttons()[0].click(); fail();
assert.deepEqual(page(), before);
assert.equal(pendingTurn, null);
// The same while another chat is read: its own turns are kept aside.
setBusy(false); later(); reply({ turn_uuid: "d" }); buttons()[0].click();
reading = { live: [...conversation.children] };
conversation.replaceChildren();
fail();
assert.equal(own(reading.live[1], "answer-message").textContent, "third");
// A failed question stays on screen, as before.
reading = null; conversation.replaceChildren();
addPendingTurn("Three?"); fail();
assert.equal(page()[0][0], "turn pending failed");
""")

    def test_answer_that_arrives_while_another_chat_is_read(self) -> None:
        self._run(r"""
addTurns(chat); requestRegeneration(); later(); reply({ turn_uuid: "d" });
chosen = { settings: {}, seed: "", effort: "{}" };
buttons()[0].click();
reading = { live: [...conversation.children], count: 2 };
completePendingTurn(turn("e", "Two?", "fourth", "d"));
assert.equal(reading.count, 2);
assert.equal(unreadConversations.has("chat"), true);
""")

    def test_remembered_turn_is_found_at_its_saved_position(self) -> None:
        self._run(r"""
addTurns([...chat, turn("e", "Three?", "3")]);
const visit = (number) => {
  memoryNavigation = { conversationId: "chat", turnNumber: number };
  highlightMemoryOrigin();
  const found = conversation.querySelector(".memory-origin-highlight");
  return found?.dataset.turnIndex;
};
assert.equal(visit(5), "4");
assert.equal(visit(1), "0");
// It was replaced after it had been remembered.
assert.equal(visit(2), "1");
assert.equal(conversation.querySelector(".earlier-answer").open, true);
""")

    def test_page_is_connected(self) -> None:
        for name, call in (
            ("setBusy", "requestRegeneration();"),
            ("renderEffortPicker", "requestRegeneration();"),
            ("returnToAnswer", "requestRegeneration();"),
            ("onEvent", "receiveRegeneration(data);"),
        ):
            with self.subTest(name=name):
                self.assertIn(call, extract_function(self.source, name))
        styles = (_WEB / "styles.css").read_text(encoding="utf-8")
        self.assertIn('.message-action[aria-disabled="true"]', styles)
        self.assertIn(".earlier-answer", styles)


if __name__ == "__main__":
    unittest.main()
