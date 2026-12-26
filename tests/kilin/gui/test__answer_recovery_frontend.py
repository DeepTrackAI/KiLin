"""Exercise what the chat shows when an answer fails or is stopped.

Run the production ``restoreUnansweredQuestion``, ``paintPendingTurn`` and
``appendAnswerText`` functions in Node with stub page elements: a failed or
stopped answer puts its question back in the message box, Stop keeps moving
until KíLín is ready again, and thinking that arrives finished in one piece
is not labelled "Thought for 0s". Rendering is covered only by the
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

_APP = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"


def _branch(source: str, event: str) -> str:
    """Return the ``onEvent`` branch handling one event."""

    start = source.index(f'data.event === "{event}"')
    return source[start : source.index("data.event ===", start + 1)]


class TestAnswerRecoveryFrontend(unittest.TestCase):
    """Keep the question, and say only what is known about thinking."""

    def test_question_is_kept_until_the_answer_arrives(self):
        """Retain pending text while asking and clear it on completion."""

        source = _APP.read_text(encoding="utf-8")
        if not shutil.which("node"):
            self.assertIn(
                "unansweredQuestion = ask.question;",
                _function(source, "sendQuestion"),
            )
            self.assertIn(
                'unansweredQuestion = "";',
                _function(source, "completeAfterAnswerStages"),
            )
            return
        script = r"""
const assert = require("node:assert/strict");
const calls = [];
const answerSettingsSave = { pending: null, uncertain: false };
const activeConversationId = "conversation-1";
let answeringConversationId = "";
let unansweredQuestion = "";
let pendingTurn = { started: 100, elapsedMs: null };
const performance = { now: () => 350 };
const bridge = {
  askQuestion(text, effort, settings) {
    calls.push(["ask", text, effort, JSON.parse(settings)]);
  },
};
const error = { textContent: "", classList: { remove() {} } };
function addPendingTurn(text) { calls.push(["pending", text]); }
function showAskingConversation(text) { calls.push(["show", text]); }
function setBusy(busy, message) { calls.push(["busy", busy, message]); }
function resetAnswerStages() { calls.push(["reset"]); }
function completePendingTurn(turn) { calls.push(["complete", turn]); }
"""
        script += _function(source, "sendQuestion")
        script += _function(source, "completeAfterAnswerStages")
        script += r"""
sendQuestion({
  question: "What changed?", files: ["sources/a.py"], leftOut: [],
  effort: 2, settings: { temperature: 0.1 },
});
assert.equal(unansweredQuestion, "What changed?");
assert.equal(answeringConversationId, "conversation-1");
assert.deepEqual(calls[0], ["pending",
  "What changed?\n\nAttached files:\n- sources/a.py"]);
assert.deepEqual(calls[1], ["show", "What changed?"]);
assert.deepEqual(calls[3], ["ask",
  "What changed?\n\nAttached files:\n- sources/a.py", 2,
  { temperature: 0.1, _title_question: "What changed?" },
]);
const turn = { answer: "Documented answer" };
completeAfterAnswerStages(turn);
assert.equal(unansweredQuestion, "");
assert.equal(pendingTurn.elapsedMs, 250);
assert.deepEqual(calls.slice(-2), [["reset"], ["complete", turn]]);
console.log("question lifecycle passed");
"""
        result = _node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("question lifecycle passed", result.stdout)

    def test_failure_stop_and_restart_put_the_question_back(self):
        """An error, Stop, and a backend restart each restore it."""

        source = _APP.read_text(encoding="utf-8")
        failed = _function(source, "showError")
        start = failed.index("if (pendingTurn) {")
        self.assertIn(
            "restoreUnansweredQuestion();",
            failed[start : failed.index("\n  }\n", start)],
        )
        for event in ("stopped", "backend_restarted"):
            with self.subTest(event=event):
                self.assertIn(
                    "restoreUnansweredQuestion();", _branch(source, event)
                )

    def test_stop_keeps_moving_until_kilin_is_ready(self):
        """Stop shows "Stopping…" and spins until the answer has ended."""

        source = _APP.read_text(encoding="utf-8")
        start = source.index('byId("send").addEventListener("click"')
        stop = source[start : source.index("});", start)]
        self.assertIn('byId("send").classList.add("waiting");', stop)
        self.assertIn("pendingTurn.stopping = true;", stop)
        # "Stopping" shows once, in the summary line: the "Generating" lines
        # go, and later steps cannot bring them back.
        self.assertIn("resetAnswerStages();", stop)
        self.assertIn(
            'pendingTurn.label.closest(".answer-phase-header")?.remove();',
            stop,
        )
        self.assertIn("pendingTurn.detail.remove();", stop)
        self.assertIn(
            "if (!pendingTurn || pendingTurn.stopping) return;",
            _function(source, "showTurnPhase"),
        )
        busy = _function(source, "setBusy")
        self.assertIn('byId("send").classList.remove("waiting");', busy)
        # "Stopping…" stays until the project is open again; the reopening
        # steps stay hidden, as during the answer.
        stopped = _branch(source, "stopped")
        self.assertNotIn("keepStoppedTurn(", stopped)
        self.assertNotIn('remove("answer-progress")', stopped)
        for event in ("opened", "conversation_opened"):
            with self.subTest(event=event):
                self.assertIn("finishStopping();", _branch(source, event))
        finish = _function(source, "finishStopping")
        self.assertIn("if (!pendingTurn?.stopping) return;", finish)
        self.assertIn("keepStoppedTurn(pendingTurn);", finish)
        styles = (_APP.parent / "styles.css").read_text(encoding="utf-8")
        self.assertIn(".send-button.waiting span", styles)
        self.assertIn("@keyframes send-waiting", styles)

    def test_stop_is_clean_and_finishes_without_a_restart(self):
        """Stop sends cancel_answer; answer_cancelled ends it in place."""

        source = _APP.read_text(encoding="utf-8")
        start = source.index('byId("send").addEventListener("click"')
        stop = source[start : source.index("});", start)]
        self.assertIn("bridge.cancelAnswer();", stop)
        self.assertNotIn("bridge.stopOperation();", stop)
        cancelled = _branch(source, "answer_cancelled")
        for step in (
            "resumeAfterStop = false;",
            "finishStopping();",
            "stoppedTurn = null;",
            "restoreUnansweredQuestion();",
            "setBusy(false);",
        ):
            with self.subTest(step=step):
                self.assertIn(step, cancelled)
        self.assertNotIn("resumeProjectConversation", cancelled)

    def test_a_stopped_answer_keeps_its_steps(self):
        """The steps stay, ending with the Stop, like a "Took …" line."""

        source = _APP.read_text(encoding="utf-8")
        kept = _function(source, "keepStoppedTurn")
        self.assertIn("renderTimeline(record,", kept)
        self.assertIn('stop.textContent = "Stopped at your request";', kept)
        self.assertIn("`Stopped after ${formatDuration(elapsed)}`", kept)

    def test_a_stopped_answer_cannot_be_taken_for_a_saved_one(self):
        """Its text is gray, and the line below it says why it ends there."""

        source = _APP.read_text(encoding="utf-8")
        kept = _function(source, "keepStoppedTurn")
        self.assertIn('note.textContent = "Interrupted, not saved";', kept)
        self.assertIn("current.answer.after(note);", kept)
        # Nothing was written yet: the turn goes, and there is no line.
        self.assertLess(
            kept.index("current.item.remove();"), kept.index("stopped-note"),
        )
        styles = _APP.with_name("styles.css").read_text(encoding="utf-8")
        self.assertRegex(
            styles, r"\.turn\.stopped > \.answer-message \{[^}]*"
            r"color: var\(--muted\);",
        )

    def test_a_stopped_first_answer_is_not_replaced_by_the_welcome(self):
        """Reopening shows the stopped answer, not the empty-chat screen."""

        source = _APP.read_text(encoding="utf-8")
        for event in ("opened", "conversation_opened"):
            with self.subTest(event=event):
                branch = _branch(source, event)
                self.assertIn(
                    "if (!conversation.children.length) "
                    "renderConversationEmpty();",
                    branch,
                )
                self.assertNotIn(
                    "if (!data.turns.length) renderConversationEmpty();",
                    branch,
                )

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

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_saved_incomplete_thinking_remains_collapsible(self):
        """Render diagnostic thinking separately from the answer body."""

        source = _APP.read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
class Element {
  constructor(tag) { this.tag = tag; this.children = []; }
  append(...items) { this.children.push(...items); }
  addEventListener() {}
  setAttribute(name, value) { this[name] = value; }
}
const document = { createElement: (tag) => new Element(tag) };
const renderMarkdown = (host, text) => { host.textContent = text; };
const citationLabels = () => new Map();
const turnCitationLabels = new WeakMap();
"""
        for name in ("splitThinking", "thoughtsBlock", "renderAnswer"):
            script += _function(source, name)
        script += r"""
for (const finish of ["length", "stop"]) {
  const host = new Element("div");
  const turn = {
    answer: "No reliable result was produced.", evidence: [],
    parameters: {
      finish_reason: finish,
      completion: {status: "incomplete"},
      incomplete_thinking: "Reasoning [99] <b>literal</b>",
    },
  };
  renderAnswer(host, turn, {});
  const [diagnostic, body] = host.children;
  assert.equal(diagnostic.tag, "details");
  assert.equal(diagnostic.open, false);
  assert.equal(diagnostic.children[0].tag, "summary");
  assert.equal(diagnostic.children[0].textContent,
    "Thinking from incomplete generation");
  assert.equal(diagnostic.children[1].textContent,
    "Reasoning [99] <b>literal</b>");
  assert.equal(body.textContent, turn.answer);
  assert.equal(host.children.length, finish === "length" ? 3 : 2);
}
// A successful retry may have both completed and rejected thoughts.
const host = new Element("div");
renderAnswer(host, {
  answer: "<think>Successful reasoning</think>Final answer",
  evidence: [], parameters: {incomplete_thinking: "Failed first attempt"},
}, {});
assert.equal(host.children[0].children[0].textContent, "Show thinking");
assert.equal(host.children[1].children[0].textContent,
  "Thinking from incomplete generation");
assert.equal(host.children[2].textContent, "Final answer");
const plain = new Element("div");
renderAnswer(plain, {answer: "Plain answer", evidence: []}, {});
assert.equal(plain.children.length, 1);
console.log("saved diagnostic thinking passed");
"""
        result = _node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("saved diagnostic thinking passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_saved_incomplete_answer_remains_collapsible(self):
        """Show a rejected draft literally, with an independent triangle."""

        source = _APP.read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
class Element {
  constructor(tag) { this.tag = tag; this.children = []; }
  append(...items) { this.children.push(...items); }
  addEventListener() {}
  setAttribute(name, value) { this[name] = value; }
}
const document = { createElement: (tag) => new Element(tag) };
const renderMarkdown = (host, text) => { host.textContent = text; };
const citationLabels = () => new Map();
const turnCitationLabels = new WeakMap();
"""
        for name in ("splitThinking", "thoughtsBlock", "renderAnswer"):
            script += _function(source, name)
        script += r"""
const draft = "First point [99].\n\n2. ** <b>literal</b>";
for (const hasThinking of [false, true]) {
  const host = new Element("div");
  const turn = {
    answer: "No reliable result was produced.", evidence: [],
    parameters: {
      finish_reason: "length", completion: {status: "incomplete"},
      incomplete_answer: draft,
      ...(hasThinking ? {incomplete_thinking: "Checked"} : {}),
    },
  };
  renderAnswer(host, turn, {});
  const index = hasThinking ? 1 : 0;
  const diagnostic = host.children[index];
  assert.equal(diagnostic.tag, "details");
  assert.equal(diagnostic.open, false);
  assert.equal(diagnostic.children[0].tag, "summary");
  assert.equal(diagnostic.children[0].textContent,
    "Partial answer from incomplete generation");
  assert.equal(diagnostic.children[1].textContent, draft);
  assert.equal(host.children[index + 1].textContent, turn.answer);
  if (hasThinking) {
    assert.equal(host.children[0].children[0].textContent,
      "Thinking from incomplete generation");
    assert.equal(host.children[0].open, false);
  }
}
// Old, empty or malformed diagnostic fields create no extra panel.
for (const value of [undefined, "", "  ", 123]) {
  const host = new Element("div");
  renderAnswer(host, {
    answer: "Complete answer", evidence: [],
    parameters: {incomplete_answer: value},
  }, {});
  assert.equal(host.children.length, 1);
}
console.log("saved diagnostic answer passed");
"""
        result = _node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("saved diagnostic answer passed", result.stdout)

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
