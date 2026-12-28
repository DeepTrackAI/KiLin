"""Verify how the desktop page shows, saves and sends seeds.

These Node.js tests execute production ``app.js`` functions with a minimal
DOM. Seeds stay text in the page, because JavaScript rounds numbers with more
than sixteen digits.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import extract_function, run_node
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"
_LARGEST = str(2**63 - 1)

_DOM = r"""
const assert = require("node:assert/strict");
const fields = {};
const byId = (id) => (fields[id] ||= {
  text: "", textContent: "", hidden: null,
  get value() { return this.text; },
  set value(raw) { this.text = String(raw); },
  classList: {
    remove: () => {}, add: () => {},
    toggle: (name, on) => { fields[id].hidden = name === "hidden" && on; },
  },
});
"""

_SETTINGS = _DOM + r"""
let ready = true, busy = false, openProjectPath = "/project";
let savedAnswerNumbers = {temperature: 0.7, nonthinking_temperature: 0.7,
  thinking_temperature: 1, max_new_tokens: null, seed: "11"};
let savedAnswerThinking = false;
const answerSettingsSave = {
  nextId: 0, pending: null, queued: null, uncertain: false,
};
const calls = [];
const bridge = {saveAnswerSettings: (raw) => calls.push(JSON.parse(raw))};
const updateSendButton = () => {}, renderEffortPicker = () => {};
"""


class TestSeedInThePage(PageFixture):

    def test_seed_of_the_next_question_is_shown_and_sent_once(self) -> None:
        self.page(r"""
send("opened", E.opened);
const name = text("effort-button");
enter("effort-seed", "77");
assert.equal(text("effort-button"), `${name} · seed`);
const ask = () => {
  enter("question", "Why not?");
  click("send");
  send("answered", E.answered);
  return JSON.parse(asked("askQuestion")[0][2])._seed;
};
assert.deepEqual([ask(), ask()], ["77", undefined]);
assert.equal(text("effort-button"), name);
""")


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestSeedFrontend(unittest.TestCase):
    """The project's seed, the next question's, and the one of an answer."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.source = (_WEB / "app.js").read_text(encoding="utf-8")
        cls.page = (_WEB / "index.html").read_text(encoding="utf-8")

    def _run(self, start: str, names: tuple[str, ...], script: str) -> None:
        """Run a script with the named production functions.

        Parameters
        ----------
        start: str
            Stand-ins for the page.
        names: tuple[str, ...]
            Functions of ``app.js`` to include.
        script: str
            Assertions.

        """

        functions = "".join(
            extract_function(self.source, name) for name in names
        )
        result = run_node(start + functions + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def _handler(self, start: str) -> str:
        """Return one event handler of the page.

        Parameters
        ----------
        start: str
            Beginning of the statement that registers it.

        """

        index = self.source.index(start)
        return self.source[index:self.source.index("\n});\n", index) + 5]

    def test_only_whole_numbers_in_range_are_seeds(self) -> None:
        cases = json.dumps([
            ["", True], ["0", True], ["42", True], [_LARGEST, True],
            [str(2**63), False], ["-1", False], ["1.5", False],
            ["1e3", False], ["seven", False], ["0x10", False],
        ])
        self._run("", ("seedProblem",), f"""
const assert = require("node:assert/strict");
for (const [seed, valid] of {cases}) {{
  assert.equal(seedProblem(seed) === "", valid, seed);
}}
""")

    def test_new_random_seed_is_drawn_by_the_engine(self) -> None:
        self._run(_SETTINGS, (
            "confirmedAnswerSettings", "sameAnswerSettings", "seedProblem",
            "displayAnswerSettings", "queueAnswerSettings",
            "matchesAnswerSettingsSave", "confirmAnswerSettings",
            "answerSettingsSaved",
            "saveAnswerNumbers",
        ), r"""
let click;
byId("new-project-seed").addEventListener = (_, handler) => {
  click = handler;
};
""" + self._handler('byId("new-project-seed").addEventListener') + r"""
displayAnswerSettings(confirmedAnswerSettings());
assert.equal(byId("project-seed").value, "11");
assert.equal(byId("new-project-seed").hidden, false);
click();
assert.equal(calls.length, 1);
assert.equal(calls[0].settings.seed, "");
assert.equal(calls[0].settings.temperature, 0.7);
answerSettingsSaved({request_id: 1, project: "/project", thinking: false,
  temperature: 0.7, nonthinking_temperature: 0.7, thinking_temperature: 1,
  max_new_tokens: null, seed: "2863311530"});
assert.equal(byId("project-seed").value, "2863311530");
// The engine's number is the saved one: nothing is sent again.
saveAnswerNumbers();
assert.equal(calls.length, 1);
""")

    def test_typed_project_seed_keeps_all_digits(self) -> None:
        self._run(_SETTINGS, (
            "confirmedAnswerSettings", "sameAnswerSettings", "seedProblem",
            "displayAnswerSettings", "queueAnswerSettings",
            "saveAnswerNumbers",
        ), f"""
displayAnswerSettings(confirmedAnswerSettings());
byId("project-seed").value = " {_LARGEST} ";
saveAnswerNumbers();
assert.equal(calls[0].settings.seed, "{_LARGEST}");
// A refused seed goes back to the latest one.
answerSettingsSave.pending = null;
byId("project-seed").value = "minus one";
saveAnswerNumbers();
assert.equal(calls.length, 1);
assert.equal(byId("project-seed").value, "11");
assert.match(byId("model-download-status").textContent, /whole number/);
""")

    def test_start_screen_has_no_seed_to_replace(self) -> None:
        self._run(_SETTINGS, (
            "confirmedAnswerSettings", "displayAnswerSettings",
            "confirmAnswerSettings", "resetAnswerSettings",
        ), r"""
ready = false;
resetAnswerSettings({temperature: 0, nonthinking_temperature: 0,
  thinking_temperature: 1, thinking: false, max_new_tokens: null, seed: null});
assert.equal(byId("project-seed").value, "");
assert.equal(byId("new-project-seed").hidden, true);
""")
        self.assertIn('id="project-seed"', self.page)
        self.assertIn('placeholder="Drawn at random"', self.page)

    def test_question_seed_is_sent_once_with_the_question(self) -> None:
        self._run(_DOM + r"""
const answerSettingsSave = {pending: null, uncertain: false};
let unansweredQuestion = "", unansweredSeed = "", answeringConversationId = "";
const activeConversationId = "chat";
const addPendingTurn = () => {}, showAskingConversation = () => {};
const setBusy = () => {};
const sent = [];
const bridge = {askQuestion: (...values) => sent.push(values)};
""", ("sendQuestion",), f"""
const ask = {{question: "Why?", files: [], leftOut: [], effort: "{{}}",
  settings: {{temperature: 0.7, thinking: false}}}};
sendQuestion({{...ask, seed: "{_LARGEST}"}});
assert.deepEqual(JSON.parse(sent[0][2]), {{temperature: 0.7, thinking: false,
  _title_question: "Why?", _seed: "{_LARGEST}"}});
assert.equal(unansweredSeed, "{_LARGEST}");
sendQuestion({{...ask, seed: ""}});
assert.equal("_seed" in JSON.parse(sent[1][2]), false);
assert.equal(unansweredSeed, "");
""")
        self.assertIn('form="effort-settings" aria-label="Seed for the next',
                      self.page)

    def test_typed_seed_leaves_its_field_when_the_question_is_sent(
        self,
    ) -> None:
        self._run(_SETTINGS + r"""
let messageAttachments = [], attachedAsk = null, submit;
const selectedModelLevel = 2, selectedDepthStep = 2;
const error = byId("error"), sent = [], refused = [];
const showError = (message) => refused.push(message);
const setQuestionDraft = (text) => { byId("question").value = text; };
const returnToAnswer = () => {}, renderAttachments = () => {};
const sendQuestion = (ask) => sent.push(ask);
byId("question-form").addEventListener = (_, handler) => { submit = handler; };
""", (
            "confirmedAnswerSettings", "sameAnswerSettings", "seedProblem",
            "setQuestionSeed", "questionSettings",
        ), self._handler(
            'byId("question-form").addEventListener("submit"'
        ) + r"""
byId("temperature").value = "0.7";
byId("thinking").checked = false;
const send = (question, seed) => {
  byId("question").value = question; byId("effort-seed").value = seed;
  submit({preventDefault: () => {}});
};
send("Why?", " 77 ");
assert.equal(sent[0].seed, "77");
assert.equal(byId("effort-seed").value, "");
// The project's own seed is no setting of the question.
assert.equal("seed" in sent[0].settings, false);
send("And now?", "");
assert.equal(sent[1].seed, "");
// A refused seed sends nothing and loses nothing.
send("Again?", "1.5");
assert.equal(sent.length, 2);
assert.match(refused[0], /whole number/);
assert.deepEqual([byId("question").value, byId("effort-seed").value],
  ["Again?", "1.5"]);
""")

    def test_answer_details_show_a_seed_that_had_an_effect(self) -> None:
        self._run(r"""
const assert = require("node:assert/strict");
class Node {
  constructor(tag) {
    this.tag = tag; this.children = []; this.textContent = "";
  }
  append(...items) { this.children.push(...items); }
}
const document = {createElement: (tag) => new Node(tag)};
const usageSum = () => 0, formatDuration = () => "1s", formatTokens = String;
const appendTimelineRows = () => {};
const texts = (node) => [node.textContent, ...node.children.flatMap(texts)];
""", ("renderTimeline",), f"""
const record = {{elapsed_ms: 10, steps: []}};
const shown = renderTimeline(record, {{parameters: {{}}, seed: "{_LARGEST}"}});
assert.ok(texts(shown).includes("Seed: {_LARGEST}"));
const silent = renderTimeline(record, {{parameters: {{seed: 5}}, seed: null}});
assert.equal(texts(silent).some((text) => text.startsWith("Seed")), false);
""")


if __name__ == "__main__":
    unittest.main()
