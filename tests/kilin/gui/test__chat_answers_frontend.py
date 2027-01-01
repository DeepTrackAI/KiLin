"""Verify how the desktop page shows answers that come from the chat itself.

These Node.js tests render the core's text with the page's own Markdown and
execute the production class with a small DOM. The core writes the answer; the
page links its quotes and lines, adds the days, and offers to answer from the
documents instead. The layout is covered only by manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    PAGE_DOM,
    extract_function,
    run_node,
)
from tests.kilin.gui._markdown_support import markdown_renderer
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"

_ANSWERS = r"""
let idle = true;
const opened = [], asked = [], shown = [];
const answers = new globalThis.ChatAnswers({
  open: (reference) => opened.push(reference.number),
  day: (time) => (time ? `day ${time}` : ""),
  ask: (item) => asked.push(item), idle: () => idle, turns: () => shown,
});
const show = (text, about, numbers, question = "Which laser?") => {
  const item = new Node("article"), answer = new Node("div");
  const body = new Node("div");
  renderMarkdown(body, text); answer.append(body); item.append(answer);
  const turn = { question, answer: text, parameters: { ...about && {
    about_chat: { kind: about }, chat_references: numbers.map((item) => (
      typeof item === "object" ? item : {
        conversation_id: "chat", turn_uuid: `t${item}`, number: item,
        timestamp: about === "topic" ? item : undefined })) } } };
  answers.show(answer, body, item, turn);
  shown.push({ element: item, turn });
  return { item, answer, body, button: item.querySelector(
    ".chat-answer-documents") };
};
// Text of an element with that of everything in it.
const text = (node) => (node.children.length
  ? node.children.map(text).join("") : node.textContent);
const quotes = [
  "**What was said about \u201claser\u201d**",
  "**Question 2**", "> We use `532` nm.\n>\n> - *Really*, 2 * 3 * 4",
  "The laser is chosen.",
  "**This chat, question 7**", "> The laser is new.",
  "*These are quotes from this chat. The documents were not searched.*",
].join("\n\n");
"""


class TestAnswerFromTheChatInThePage(PageFixture):

    def test_question_can_go_to_the_documents(self) -> None:
        self.page(r"""
const turn = { ...E.opened.turns[0], question: "Which laser?",
  answer: "**Question 1**\n\n> We use 532 nm.", parameters: {
    about_chat: { kind: "topic" }, chat_references: [{ number: 1,
      conversation_id: E.opened.active_conversation_id, turn_uuid: "a" }] } };
send("opened", { ...E.opened, turns: [turn] });
const [answer] = page.querySelectorAll(".chat-answer");
assert.equal(text(answer.querySelector(".chat-answer-link")), "Question 1");
const button = at(".chat-answer-documents");
setBusy(true);
assert.equal(button.disabled, true);
setBusy(false);
click(button);
const [[question, , settings]] = asked("askQuestion");
assert.equal(question, "Which laser?");
assert.equal(JSON.parse(settings)._from_documents, true);
""")


class TestAnswersFromTheChat(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (_WEB / "app.js").read_text(encoding="utf-8")
        cls.markdown = markdown_renderer()
        cls.module = (_WEB / "chat_answers.js").read_text(encoding="utf-8")

    def _run(self, script: str) -> None:
        if not shutil.which("node"):
            self.skipTest("Node.js is not available")
        result = run_node(PAGE_DOM + self.markdown + self.module
                          + _ANSWERS + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_quotes_are_linked_and_have_a_day(self) -> None:
        self._run(r"""
const { body } = show(quotes, "topic", [2, 7]);
assert.ok(body.classList.contains("chat-answer"));
const places = body.querySelectorAll(".chat-answer-place");
assert.deepEqual(places.map(text),
  ["Question 2day 2", "This chat, question 7day 7"]);
places.forEach((place) => place.querySelector(".chat-answer-link").click());
assert.deepEqual(opened, [2, 7]);
// The user's words as they were written, not as Markdown shows them.
assert.deepEqual(body.querySelectorAll("blockquote").map(
  (quote) => quote.textContent),
  ["We use `532` nm.\n\n- *Really*, 2 * 3 * 4", "The laser is new."]);
// Only what came out of a question is smaller, not the heading, the places
// and the last line. The second question has nothing.
assert.deepEqual(body.querySelectorAll(".chat-answer-said").map(text),
  ["The laser is chosen."]);
""")

    def test_short_answers_and_what_was_told_later(self) -> None:
        self._run(r"""
const told = ["**What was said about \u201claser\u201d**",
  "**Question 2**", "> Which lasers are there?",
  "- 488 nm\n- 532 nm", "Both are new.",
  "**Question 3**", "> We use 532 nm.", "plan.md has 488 nm.",
  "**What you told me after that**",
  "- The lamp is broken. (question 5)\n- We take 488 nm. (question 8)",
  "2 more not listed here.",
  "*These are quotes from this chat. The documents were not searched.*",
];
const { body } = show(told.join("\n\n"), "topic", [2, 3, 5, 8]);
assert.deepEqual(body.querySelectorAll(".chat-answer-said").map(text),
  ["488 nm532 nm", "Both are new.", "plan.md has 488 nm."]);
// A list right below a quote does not make a title of it.
assert.deepEqual(body.querySelectorAll(".chat-answer-heading").map(text),
  ["What you told me after that"]);
// Only the last list has links.
const linked = body.querySelectorAll("li").filter(
  (line) => line.querySelector(".chat-answer-link"));
assert.deepEqual(linked.map(text), ["The lamp is broken. (question 5)",
  "We take 488 nm. (question 8)"]);
body.querySelectorAll(".chat-answer-link").forEach((x) => x.click());
assert.deepEqual(opened.sort(), [2, 3, 5, 8]);
// Without such a list, the one of an answer stays as it is.
const only = show([...told.slice(0, 4), told.at(-1)].join("\n\n"),
  "topic", [2]).body;
assert.ok(!only.querySelector("li").querySelector(".chat-answer-link"));
assert.deepEqual(only.querySelectorAll(".chat-answer-said").map(text),
  ["488 nm532 nm"]);
""")

    def test_an_arrow_in_an_answer_or_in_what_was_told_stays(self) -> None:
        self._run(r"""
const told = (number) => ({ conversation_id: "chat", told: true,
  turn_uuid: `t${number}`, number });
const list = "- Boxes: `old` \u2192 `new` shelf. (question 5)";
const { body } = show(["**What was said about \u201cshelf\u201d**",
  "**Question 2**", "> How do I print the list?", "Two steps:",
  "- Open the menu \u2192 **Print**\n- Wait.",
  "**Question 4**", "> The shelf is full.",
  "**What you told me after that**", list,
  "*These are quotes from this chat.*"].join("\n\n"), "topic",
  [2, 4, told(5)]);
assert.deepEqual(body.querySelectorAll("li").map(text),
  ["Open the menu \u2192 Print", "Wait.",
   "Boxes: old \u2192 new shelf. (question 5)"]);
// What stands above a list in an answer is no title of ours.
assert.deepEqual(body.querySelectorAll(".chat-answer-heading").map(text),
  ["What you told me after that"]);
assert.deepEqual(body.querySelectorAll(".chat-answer-said").map(text),
  ["Two steps:", "Open the menu \u2192 PrintWait."]);
// The same in a list of its own.
const line = show(`**What you told me in this chat**\n\n${list}`,
  "decided", [told(5)]).body.querySelector("li");
assert.equal(text(line), "Boxes: old \u2192 new shelf. (question 5)");
assert.equal(line.querySelectorAll(".chat-answer-outcome").length, 0);
opened.length = 0;
line.querySelector(".chat-answer-link").click();
assert.deepEqual(opened, [5]);
""")

    def test_lines_are_linked(self) -> None:
        self._run(r"""
const list = ["**Outline of this chat**", [
  "- **Which laser?** \u2192 The 532 nm laser.",
  "  - Why this one? \u2192 It fits \u2192 best.",
  "- **We use it.**"].join("\n"), "**Not found in the documents**",
  "- At which temperature?", "*The documents were not searched.*",
].join("\n\n");
const { body } = show(list, "summary", [1, 4, 5, 3]);
// Each link is the first thing in its line, and has nothing of the list with
// the further questions below it.
const lines = body.querySelectorAll("li"), links = lines.map(
  (line) => line.children[0]);
assert.ok(links.every((link) => link.className === "chat-answer-link"));
assert.deepEqual(links.map((link) => link.querySelectorAll(
  ".chat-answer-outcome").map(text)),
  [["The 532 nm laser."], ["It fits \u2192 best."], [], []]);
assert.deepEqual(links.map((link) => text(link).replace(
  text(link.querySelector(".chat-answer-outcome") ?? new Node("#text")), "")),
  ["Which laser?", "Why this one?", "We use it.", "At which temperature?"]);
assert.deepEqual(lines.map((line) => line.querySelectorAll("li")),
  [[lines[1]], [], [], []]);
links.forEach((link) => link.click());
assert.deepEqual(opened, [1, 4, 5, 3]);
// The heading of the answer is none of a list.
assert.deepEqual(body.querySelectorAll(".chat-answer-heading").map(text),
  ["Not found in the documents"]);
// A question whose chat is gone has no link, but all of its words.
const gone = show(list, "summary", []).body.querySelectorAll("li")[0];
assert.ok(!gone.querySelector(".chat-answer-link"));
assert.deepEqual(gone.children.map(text), ["Which laser?",
  "The 532 nm laser.", "Why this one?It fits \u2192 best."]);
""")

    def test_what_is_remembered_is_linked_as_it_was_said(self) -> None:
        self._run(r"""
const said = (number) => ({ conversation_id: number ? "chat" : "",
  turn_uuid: `t${number}`, number, remembered: true });
const list = ["**Outline of this chat**", "**Always remembered**", [
  "- Steps: A \u2192 B.", "- Use metres. *(whole project)*"].join("\n"),
  "**Topics**", "- **Which laser?** \u2192 532 nm.",
  "*This comes from the outline of this chat.*"].join("\n\n");
const { body } = show(list, "summary", [said(2), said(0), 1]);
const lines = body.querySelectorAll("li");
assert.deepEqual(lines.map(text), ["Steps: A \u2192 B.",
  "Use metres. (whole project)", "Which laser?532 nm."]);
// Its chat is no longer there, so it is no link.
assert.deepEqual(lines.map((x) => Boolean(x.querySelector(
  ".chat-answer-link"))), [true, false, true]);
lines[0].querySelector(".chat-answer-link").click();
assert.deepEqual(opened, [2]);
assert.deepEqual(body.querySelectorAll(".chat-answer-heading").map(text),
  ["Always remembered", "Topics"]);
// Above quotes, whose references come after it.
const topic = show(["**Always remembered about \u201claser\u201d**",
  "- We use 532 nm.", quotes].join("\n\n"), "topic", [said(5), 2, 7]).body;
assert.equal(topic.querySelectorAll("li")[0].querySelectorAll(
  ".chat-answer-link").length, 1);
assert.deepEqual(topic.querySelectorAll(".chat-answer-place").map(text),
  ["Question 2day 2", "This chat, question 7day 7"]);
opened.length = 0;
topic.querySelectorAll(".chat-answer-link").forEach((x) => x.click());
assert.deepEqual(opened, [5, 2, 7]);
""")

    def test_documents_can_be_asked_instead(self) -> None:
        self._run(r"""
const first = show(quotes, "topic", [2, 7]);
assert.equal(first.button.textContent, "Answer from the documents instead");
first.button.click(); assert.deepEqual(asked, [first.item]);
idle = false; first.button.click(); assert.equal(asked.length, 1);
const list = show("Every question in this chat was answered.", "open", [],
  "What is still open?");
assert.equal(list.button.disabled, true);
// Not under other answers. The documents have answered one question.
const other = show("An answer.\n\n> A quote.", null, []);
assert.equal(other.button, null);
assert.ok(!other.body.classList.contains("chat-answer"));
assert.ok(!first.button.classList.contains("hidden"));
answers.show(new Node("div"), new Node("div"), new Node("article"), {
  question: "Which laser?", parameters: { from_documents: true } });
assert.ok(first.button.classList.contains("hidden"));
assert.ok(!list.button.classList.contains("hidden"));
""")

    def test_reference_opens_the_chat_on_screen_first(self) -> None:
        """A branch keeps the turns that it was made from."""

        if not shutil.which("node"):
            self.skipTest("Node.js is not available")
        result = run_node(PAGE_DOM + r"""
let reading = null, activeConversationId = "branch";
const shownTurns = new Map(), opened = [];
const lastConversationData = { conversations: [
  { conversation_id: "branch" }, { conversation_id: "first" }] };
const openMemoryOrigin = (origin, select) => opened.push(
  [origin.conversation_id, origin.turn_number, select]);
error.classList.add("hidden");
for (const [index, uuid] of ["a", "b"].entries()) {
  const item = new Node("article"); item.className = "turn";
  shownTurns.set(item, { index, turn: { conversation_turn_uuid: uuid } });
  conversation.append(item);
}
""" + extract_function(self.source, "openChatReference") + r"""
const open = (conversation_id, turn_uuid, number) => openChatReference(
  { conversation_id, turn_uuid, number });
open("first", "b", 2); open("first", "c", 3);
assert.deepEqual(opened, [["branch", 2, true], ["first", 3, true]]);
assert.ok(error.classList.contains("hidden"));
open("deleted", "d", 1); assert.equal(opened.length, 2);
assert.match(error.textContent, /no longer in the project/);
assert.ok(!error.classList.contains("hidden"));
""")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_same_question_goes_to_the_documents(self) -> None:
        if not shutil.which("node"):
            self.skipTest("Node.js is not available")
        result = run_node(PAGE_DOM + r"""
let unansweredQuestion = "?", unansweredSeed = "", ready = true;
let answeringConversationId = "", activeConversationId = "chat";
let chosen = { effort: { model: 1 }, settings: { temperature: 0.5 },
  seed: "7" };
const question = "Which laser?\n\nAttached files:\n- sources/a.md";
const item = {}, done = [];
const shownTurns = new Map([[item, { turn: { question } }]]);
const questionSettings = () => chosen;
const addPendingTurn = (text) => done.push(["pending", text]);
const setQuestionSeed = (text) => done.push(["seed", text]);
const setBusy = (value) => done.push(["busy", value]);
const splitAttached = (text) => ({ question: text.split("\n")[0] });
const bridge = { askQuestion: (text, effort, settings) => done.push(
  ["ask", text, effort, JSON.parse(settings)]) };
""" + extract_function(self.source, "askTheDocuments") + r"""
askTheDocuments(item);
assert.deepEqual(done, [["pending", question], ["seed", ""], ["busy", true],
  ["ask", question, { model: 1 }, { temperature: 0.5, _from_documents: true,
    _title_question: "Which laser?", _seed: "7" }]]);
// Stop must not put this question in place of a draft.
assert.equal(unansweredQuestion, "");
assert.equal(answeringConversationId, "chat");
chosen = null; done.length = 0; askTheDocuments(item);
assert.deepEqual(done, []);
""")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
