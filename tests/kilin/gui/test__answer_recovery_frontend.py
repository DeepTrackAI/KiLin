"""Exercise what the chat shows when an answer fails or is stopped.

A failed or stopped answer puts its question back in the message box, Stop
keeps moving until KíLín is ready again, and thinking that arrives finished in
one piece is not labelled "Thought for 0s". The whole page runs in Node, or
single functions of it with stub elements. Rendering is covered only by the
Qt/WebEngine smoke test and manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from kilin._model_completion import IncompleteModelResponse
from kilin.rag import _incomplete_answer
from tests.kilin.gui._frontend_support import (
    PAGE_DOM,
    extract_function as _function,
    run_node as _node,
)
from tests.kilin.gui._page_support import PageFixture

_APP = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"
_ASK = r"""
const last = () => at("conversation").children.at(-1);
const ask = () => { enter("question", "Why not?"); click("send"); };
const empty = { ...E.opened, turns: [] };
"""


class TestAnswerInThePage(PageFixture):
    """Ask in the page, and stop or fail before the answer is there."""

    def test_answered_question_does_not_come_back(self) -> None:
        self.page(_ASK + r"""
send("opened", E.opened);
ask();
const [[question, effort, settings]] = asked("askQuestion");
assert.equal(question, "Why not?");
assert.deepEqual(Object.keys(JSON.parse(effort)), ["model", "search_depth"]);
assert.equal(JSON.parse(settings)._title_question, "Why not?");
assert.match(text(last()), /^Why not\?/);
send("answered", E.answered);
send("error", { message: "No memory." });
assert.equal(at("question").value, "");
""")

    def test_question_comes_back_without_an_answer(self) -> None:
        self.page(_ASK + r"""
for (const [event, data] of [
  ["error", { message: "No memory." }], ["answer_cancelled"], ["stopped"],
  ["backend_restarted", { message: "Restarted." }],
]) {
  send("opened", E.opened);
  ask();
  assert.equal(at("question").value, "");
  send(event, data);
  assert.equal(at("question").value, "Why not?", event);
}
""")

    def test_engine_that_ends_by_itself_leaves_no_stopped_answer(self) -> None:
        self.page(_ASK + r"""
send("opened", empty);
ask();
send("answer_delta", { text: "It is" });
send("backend_restarted", { message: "Restarted." });
send("opened", empty);
assert.doesNotMatch(text("conversation"), /It is|your request/);
assert.equal(at("question").value, "Why not?");
""")

    def test_stopped_answer_keeps_its_text_and_steps(self) -> None:
        self.page(_ASK + r"""
send("opened", E.opened);
ask();
send("answer_delta", { text: "It is" });
pass(5000);
click("send");
// The engine ends the answer by itself, and is not restarted.
assert.deepEqual([asked("cancelAnswer"), asked("stopOperation")], [[[]], []]);
assert.equal(text(last()), "Why not?StoppingIt is");
assert.ok(at("send").classList.contains("waiting"));
// What it was still doing does not undo "Stopping".
send("answer_phase", { phase: "generating" });
assert.equal(text(last()), "Why not?StoppingIt is");
send("answer_cancelled");
assert.equal(text(last()), "Why not?Stopped after 5sStopped at your request"
  + "It isInterrupted, not saved");
assert.ok(last().classList.contains("stopped"));
assert.ok(!at("send").classList.contains("waiting"));
assert.equal(busy, false);
assert.deepEqual(asked("resumeProjectConversation"), []);
""")

    def test_stop_before_any_text_removes_the_turn(self) -> None:
        self.page(_ASK + r"""
send("opened", E.opened);
ask();
send("answer_phase", { phase: "generating" });
click("send");
assert.equal(text(last()), "Why not?Stopping");
send("answer_cancelled");
// Nor does a step that is reported late bring it back.
send("answer_phase", { phase: "saving" });
assert.equal(at("conversation").children.length, E.opened.turns.length);
""")

    def test_stop_that_restarts_the_engine(self) -> None:
        """"Stopping" stays until the chat is open again."""

        self.page(_ASK + r"""
send("opened", empty);
ask();
send("answer_delta", { text: "It is" });
click("send");
send("stopped");
assert.deepEqual(asked("resumeProjectConversation"),
  [[E.opened.project, E.opened.active_conversation_id]]);
assert.deepEqual([busy, text(last())], [true, "Why not?StoppingIt is"]);
// The answer is shown in its place, not the welcome of an empty chat.
send("opened", empty);
assert.match(text("conversation"), /^Why not\?Stopped .* not saved$/);
// It is shown once, and only in its own chat.
for (const event of ["opened", "conversation_opened"]) {
  send(event, empty);
  assert.equal(last().className, "conversation-empty");
}
""")

    def test_what_an_incomplete_answer_had_can_be_unfolded(self) -> None:
        self.page(r"""
const parts = (parameters, answer = "No reliable result was produced.") => {
  send("opened", { ...E.opened,
    turns: [{ ...E.opened.turns[0], answer, parameters }] });
  return at(".answer-message").children;
};
// Folded, as text, and before the answer.
const folded = (part, title, words) => {
  assert.deepEqual([part.tag, part.open, text(part.children[0])],
    ["details", false, title]);
  assert.equal(part.children[1].textContent, words);
};
const incomplete = { finish_reason: "length",
  completion: { status: "incomplete" } };
const incomplete_thinking = "Reasoning [99] <b>literal</b>";
const incomplete_answer = "First point [99].\n\n2. ** <b>literal</b>";
const THINKING = "Thinking from incomplete generation";
const PARTIAL = "Partial answer from incomplete generation";
let [first, second, third] = parts({ ...incomplete, incomplete_thinking });
folded(first, THINKING, incomplete_thinking);
assert.equal(text(second), "No reliable result was produced.");
[first, second] = parts({ ...incomplete, incomplete_answer });
folded(first, PARTIAL, incomplete_answer);
assert.equal(text(second), "No reliable result was produced.");
[first, second, third] = parts({ ...incomplete, incomplete_thinking,
  incomplete_answer });
folded(first, THINKING, incomplete_thinking);
folded(second, PARTIAL, incomplete_answer);
assert.equal(text(third), "No reliable result was produced.");
// The second attempt succeeded: there are thoughts of both.
[first, second, third] = parts({ incomplete_thinking },
  "<think>Successful</think>Final answer");
assert.equal(text(first.children[0]), "Show thinking");
folded(second, THINKING, incomplete_thinking);
assert.equal(text(third), "Final answer");
for (const nothing of [undefined, "", "  ", 123]) {
  assert.equal(parts({ incomplete_answer: nothing,
    incomplete_thinking: nothing }, "Complete answer").length, 1);
}
""")


class TestAnswerRecoveryFrontend(unittest.TestCase):
    """Keep the question, and say only what is known about thinking."""

    def test_stopped_answers_look_different(self):
        """Its text is gray. The button moves as long as it is stopping."""

        styles = _APP.with_name("styles.css").read_text(encoding="utf-8")
        self.assertRegex(
            styles, r"\.turn\.stopped > \.answer-message \{[^}]*"
            r"color: var\(--muted\);",
        )
        self.assertIn(".send-button.waiting span", styles)
        self.assertIn("@keyframes send-waiting", styles)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_a_stopped_answer_is_shown_once_and_only_in_its_chat(self):
        """The chat drawn after a restart has the answer below its turns."""

        script = r"""
let stoppedTurn = null, activeConversationId = "one";
const item = new Node("article");
restoreStoppedTurn();
stoppedTurn = { item, conversationId: "one" };
restoreStoppedTurn();
assert.deepEqual(conversation.children, [item]);
conversation.replaceChildren(); restoreStoppedTurn();
stoppedTurn = { item, conversationId: "another" };
restoreStoppedTurn();
assert.deepEqual([conversation.children, stoppedTurn], [[], null]);
"""
        result = _node(PAGE_DOM + _function(
            _APP.read_text(encoding="utf-8"), "restoreStoppedTurn") + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_stopping_label_cycles_its_dots(self):
        """"Stopping" replaces the timer and keeps animating."""

        source = _APP.read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
let clock = 0;
const performance = { now: () => clock };
const usageSum = () => 0;
let pendingTurn = {
  phase: "Stopping", stopping: true, started: 0, elapsedMs: 5000,
  label: { textContent: "" }, timer: { textContent: "" },
};
"""
        script += _function(source, "paintPendingTurn")
        script += r"""
const seen = new Set();
for (clock = 0; clock < 1600; clock += 400) {
  paintPendingTurn();
  seen.add(pendingTurn.timer.textContent);
}
assert.deepEqual(
  [...seen], ["Stopping", "Stopping.", "Stopping..", "Stopping..."]
);
console.log("stopping passed");
"""
        result = _node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("stopping passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_restore_never_replaces_a_new_question(self):
        """Fill an empty box once; leave text the user typed."""

        source = _APP.read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const box = { value: "", style: {}, scrollHeight: 54 };
const seed = { value: "" };
const byId = (id) => {
  assert.ok(["question", "effort-seed"].includes(id));
  return id === "question" ? box : seed;
};
const renderEffortPicker = () => {};
let unansweredQuestion = "Why?";
let unansweredSeed = "77";
"""
        for name in (
            "resizeQuestionInput", "setQuestionDraft", "setQuestionSeed",
            "restoreUnansweredQuestion",
        ):
            script += _function(source, name)
        script += r"""
restoreUnansweredQuestion();
assert.equal(box.value, "Why?");
// The seed typed for it comes back with it.
assert.equal(seed.value, "77");
// Restored once: a second failure does not bring it back again.
box.value = "";
seed.value = "";
restoreUnansweredQuestion();
assert.equal(box.value, "");
assert.equal(seed.value, "");
// A question typed while the answer ran is kept, without the old seed.
unansweredQuestion = "Old";
unansweredSeed = "77";
box.value = "New question";
restoreUnansweredQuestion();
assert.equal(box.value, "New question");
assert.equal(seed.value, "");
console.log("restore passed");
"""
        result = _node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("restore passed", result.stdout)

    def test_repetition_notice_uses_the_titles_of_the_page(self):
        """The saved notice sends the user to a section by its title."""

        page = _function(_APP.read_text(encoding="utf-8"), "renderAnswer")
        for raw, title in (
            ("Draft", "Partial answer from incomplete generation"),
            ("<think>Idea", "Thinking from incomplete generation"),
        ):
            with self.subTest(title=title):
                notice = _incomplete_answer(IncompleteModelResponse(
                    "Stopped.", reason="repetition", raw_text=raw,
                ))
                self.assertIn(f"**{title}**", notice)
                self.assertIn(f'"{title}"', page)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_thinking_received_whole_shows_no_time(self):
        """Only thinking the page saw happen gets "Thought for"."""

        source = _APP.read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
let clock = 0;
const performance = { now: () => clock };
function element() {
  return {
    textContent: "", open: false, className: "", scrollTop: 0,
    scrollHeight: 0, classList: { add() {}, remove() {} },
    children: [], append(...items) { this.children.push(...items); },
    prepend(item) { this.children.unshift(item); },
    replaceChildren() { this.children = []; },
  };
}
const document = { createElement: () => element() };
function thoughtsBlock(text, label, open) {
  const block = element();
  const summary = element();
  summary.textContent = label;
  const body = element();
  block.open = open;
  block.querySelector = (selector) => (
    selector === "summary" ? summary : body
  );
  return block;
}
const resetAnswerStages = () => {};
const markTimelineStep = () => {};
const paintPendingTurn = () => {};
const renderMarkdown = () => {};
const conversationScroll = {
  scrollHeight: 0, scrollTop: 0, clientHeight: 0,
};
let pendingTurn = null;
let reading = null;
"""
        for name in ("formatDuration", "splitThinking", "appendAnswerText"):
            script += _function(source, name)
        script += r"""
const summary = () => pendingTurn.thoughts.querySelector("summary");
// A tool's model call: the whole thinking block arrives at once.
pendingTurn = { answer: element() };
appendAnswerText("<think>Model call 1:\nPlan</think>\n\n");
assert.equal(summary().textContent, "Show thinking");
assert.equal(pendingTurn.thinkingMs, undefined);
appendAnswerText("The answer.");
assert.equal(summary().textContent, "Show thinking");
// Streamed thinking: the page sees it start and end.
pendingTurn = { answer: element() };
appendAnswerText("<think>Let me");
clock = 12000;
appendAnswerText(" check.</think>The answer.");
assert.equal(summary().textContent, "Thought for 12s");
assert.equal(pendingTurn.thinkingMs, 12000);
console.log("thinking passed");
"""
        result = _node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("thinking passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
