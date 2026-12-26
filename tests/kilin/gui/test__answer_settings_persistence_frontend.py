"""Verify answer-settings save acknowledgements in the desktop page.

These Node.js tests execute production ``app.js`` functions and the actual
answer-event branches without Qt. They cover serialized save requests,
correlated replies, authoritative failure recovery, and submission gating.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import extract_function, run_node
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"


class TestAnswerSettingsInThePage(PageFixture):

    def test_question_waits_until_the_settings_are_saved(self) -> None:
        self.page(r"""
send("opened", E.opened);
const change = (value) => {
  enter("temperature", value);
  const [[request]] = asked("saveAnswerSettings");
  assert.ok(at("send").disabled);
  return JSON.parse(request);
};
const { settings, ...request } = change("0.5");
send("answer_settings_saved", { ...request, ...settings });
assert.equal(at("send").disabled, false);
// Without knowing what was saved, no answer may use it.
send("answer_settings_failed",
  { ...change("0.6"), verified: false, message: "The disk is full." });
assert.ok(at("send").disabled);
assert.match(text("error"), /The disk is full/);
""")


class TestAnswerSettingsPersistenceFrontend(unittest.TestCase):
    """Keep pending UI edits separate from saved answer configuration."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the production JavaScript once for isolated execution."""

        cls.source = _WEB.read_text(encoding="utf-8")

    @classmethod
    def _save_harness(cls) -> str:
        """Build a minimal DOM and extract the real save/event handlers."""

        script = r"""
const assert = require("node:assert/strict");
const fields = {};
const byId = (id) => (fields[id] ||= {
  _value: "", checked: false, textContent: "",
  set value(raw) { this._value = String(raw); },
  get value() { return this._value; },
  classList: { add: () => {}, remove: () => {}, toggle: () => {} },
});
const error = byId("error");
const calls = [];
let ready = true;
let busy = false;
let openProjectPath = "/saved/alpha";
let savedAnswerNumbers = { temperature: 0, nonthinking_temperature: 0.2,
  thinking_temperature: 0, max_new_tokens: 8192, seed: "11" };
let savedAnswerThinking = true;
const answerSettingsSave = {
  nextId: 0, pending: null, queued: null, uncertain: false,
};
const bridge = {
  saveAnswerSettings: (json) => calls.push(JSON.parse(json)),
};
let updates = 0;
const updateSendButton = () => { updates++; };
const renderEffortPicker = () => {};
const keepNewProjectValue = () => {};
byId("temperature").value = "0";
byId("max-new-tokens").value = "8192";
byId("project-seed").value = "11";
byId("thinking").checked = true;
byId("question").style = {};
byId("question").scrollHeight = 54;
"""
        for name in (
            "resizeQuestionInput", "setQuestionDraft",
            "confirmedAnswerSettings", "sameAnswerSettings",
            "seedProblem", "setQuestionSeed",
            "displayAnswerSettings", "confirmAnswerSettings",
            "resetAnswerSettings",
            "queueAnswerSettings", "matchesAnswerSettingsSave",
            "answerSettingsSaved", "answerSettingsFailed",
            "saveAnswerNumbers", "onEvent",
        ):
            script += extract_function(cls.source, name)
        return script

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_switch_restores_other_temperature_while_save_pending(self):
        """Use each mode's own edited value despite delayed acknowledgments."""

        start = self.source.index(
            'byId("thinking").addEventListener("change"'
        )
        handler = self.source[start:self.source.index("\n});\n", start)+4]
        script = self._save_harness() + r"""
let toggle;
byId("thinking").addEventListener = (_, callback) => {toggle = callback;};
""" + handler + r"""
byId("temperature").value = "1.4";
saveAnswerNumbers();
byId("thinking").checked = false;
toggle();
assert.equal(byId("temperature").value, "0.2");
byId("temperature").value = "0.5";
saveAnswerNumbers();
byId("thinking").checked = true;
toggle();
assert.equal(byId("temperature").value, "1.4");
assert.equal(answerSettingsSave.queued.thinking_temperature, 1.4);
assert.equal(answerSettingsSave.queued.nonthinking_temperature, 0.5);
assert.equal(calls.length, 1);
answerSettingsSaved({request_id: calls[0].request_id,
  project: openProjectPath, ...calls[0].settings});
assert.equal(calls.length, 2);
assert.equal(calls[1].settings.nonthinking_temperature, 0.5);
assert.equal(calls[1].settings.thinking_temperature, 1.4);
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_serialized_acks_and_failure_reconciliation(self) -> None:
        """Retain latest edits and ignore mismatched or obsolete events."""

        script = self._save_harness() + r"""
byId("temperature").value = "0.5";
saveAnswerNumbers();
assert.equal(calls.length, 1);
assert.deepEqual(calls[0], {
  request_id: 1, project: "/saved/alpha",
  settings: { temperature: 0.5, thinking: true, max_new_tokens: 8192,
    nonthinking_temperature: 0.2, thinking_temperature: 0.5, seed: "11" },
});
assert.equal(savedAnswerNumbers.temperature, 0);
assert.match(byId("model-download-status").textContent, /Saving/);

// More edits while one request is running replace the queued snapshot.
byId("max-new-tokens").value = "2048";
saveAnswerNumbers();
byId("thinking").checked = false;
byId("temperature").value = answerSettingsSave.queued.nonthinking_temperature;
saveAnswerNumbers();
assert.equal(calls.length, 1);
assert.equal(answerSettingsSave.queued.max_new_tokens, 2048);
assert.equal(answerSettingsSave.queued.thinking, false);

onEvent(JSON.stringify({
  event: "answer_settings_saved", request_id: 1,
  project: "/wrong", temperature: 0.9, thinking: false,
  max_new_tokens: 123,
}));
assert.equal(calls.length, 1);
assert.equal(savedAnswerNumbers.temperature, 0);

onEvent(JSON.stringify({
  event: "answer_settings_saved", request_id: 1,
  project: "/saved/alpha", temperature: 0.5, thinking: true,
  nonthinking_temperature: 0.2, thinking_temperature: 0.5,
  max_new_tokens: 8192, seed: "11",
}));
assert.equal(savedAnswerNumbers.temperature, 0.5);
assert.equal(calls.length, 2);
assert.deepEqual(calls[1], {
  request_id: 2, project: "/saved/alpha",
  settings: { temperature: 0.2, thinking: false, max_new_tokens: 2048,
    nonthinking_temperature: 0.2, thinking_temperature: 0.5, seed: "11" },
});

// A failed second save can report a post-write profile, not old memory.
onEvent(JSON.stringify({
  event: "answer_settings_failed", request_id: 2,
  project: "/saved/alpha", verified: true,
  message: "Could not finish save", temperature: 0.2,
  nonthinking_temperature: 0.2, thinking_temperature: 0.5,
  thinking: false, max_new_tokens: 2048, seed: "11",
}));
assert.equal(answerSettingsSave.pending, null);
assert.equal(answerSettingsSave.queued, null);
assert.equal(answerSettingsSave.uncertain, false);
assert.equal(savedAnswerThinking, false);
assert.equal(byId("max-new-tokens").value, "2048");
assert.match(error.textContent, /Could not finish/);

// If reconciliation fails, do not accept new edits or permit an answer.
byId("temperature").value = "0.8";
saveAnswerNumbers();
assert.equal(calls.length, 3);
onEvent(JSON.stringify({
  event: "answer_settings_failed", request_id: 3,
  project: "/saved/alpha", verified: false,
  message: "Cannot read profile",
}));
assert.equal(answerSettingsSave.uncertain, true);
assert.equal(byId("temperature").value, "0.2");
byId("thinking").checked = true;
saveAnswerNumbers();
assert.equal(calls.length, 3);
assert.match(error.textContent, /Reopen the project/);

// A different project resets the queue; late acknowledgements are ignored.
resetAnswerSettings({
  temperature: 0.2, thinking: true, max_new_tokens: 512,
  nonthinking_temperature: 0.4, thinking_temperature: 0.2, seed: "11",
});
openProjectPath = "/saved/beta";
byId("temperature").value = "0.3";
saveAnswerNumbers();
assert.equal(calls.length, 4);
onEvent(JSON.stringify({
  event: "answer_settings_saved", request_id: 3,
  project: "/saved/alpha", temperature: 1.0, thinking: false,
  max_new_tokens: 99,
}));
assert.equal(savedAnswerNumbers.temperature, 0.2);
onEvent(JSON.stringify({
  event: "answer_settings_saved", request_id: 4,
  project: "/saved/beta", temperature: 0.3, thinking: true,
  nonthinking_temperature: 0.4, thinking_temperature: 0.3,
  max_new_tokens: 512, seed: "11",
}));
assert.equal(savedAnswerNumbers.temperature, 0.3);
assert.equal(answerSettingsSave.pending, null);
console.log("answer settings queue passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("answer settings queue passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_submit_waits_for_persisted_settings(self) -> None:
        """Never clear a question or send it with unconfirmed settings."""

        script = self._save_harness()
        start = self.source.index(
            'byId("question-form").addEventListener("submit"'
        )
        end = self.source.index("\n});\n", start) + 4
        script += r"""
let questionSubmit = null;
const form = byId("question-form");
form.addEventListener = (name, handler) => { questionSubmit = handler; };
let sent = [];
const sendQuestion = (ask) => { sent.push(ask); };
let refused = "";
const showError = (message) => { refused = message; };
const returnToAnswer = () => {};
const renderAttachments = () => {};
let messageAttachments = [];
let selectedModelLevel = 2;
let selectedDepthStep = 3;
"""
        script += extract_function(self.source, "questionSettings")
        script += self.source[start:end]
        script += r"""
const submit = () => questionSubmit({ preventDefault: () => {} });
byId("question").value = "What changed?";
byId("temperature").value = "0.8";
submit();
assert.equal(sent.length, 0);
assert.equal(byId("question").value, "What changed?");
assert.equal(calls.length, 1);
assert.equal(answerSettingsSave.pending.id, 1);

submit();
assert.equal(sent.length, 0);
onEvent(JSON.stringify({
  event: "answer_settings_saved", request_id: 1,
  project: "/saved/alpha", temperature: 0.8,
  nonthinking_temperature: 0.2, thinking_temperature: 0.8,
  max_new_tokens: 8192, thinking: true, seed: "11",
}));
submit();
assert.equal(sent.length, 1);
assert.deepEqual(sent[0].settings, {
  temperature: 0.8, max_new_tokens: 8192, thinking: true,
  nonthinking_temperature: 0.2, thinking_temperature: 0.8,
});
assert.equal(sent[0].seed, "");
assert.equal(byId("question").value, "");

// A typed seed is checked, sent with one question and then gone.
byId("question").value = "Once more";
byId("effort-seed").value = "9223372036854775808";
submit();
assert.equal(sent.length, 1);
assert.match(refused, /whole number from 0 to 9223372036854775807/);
byId("effort-seed").value = " 9223372036854775807 ";
submit();
assert.equal(sent.length, 2);
assert.equal(sent[1].seed, "9223372036854775807");
assert.equal("seed" in sent[1].settings, false);
assert.equal(byId("effort-seed").value, "");

byId("question").value = "Another question";
answerSettingsSave.uncertain = true;
submit();
assert.equal(sent.length, 2);
assert.equal(byId("question").value, "Another question");
console.log("answer submit gating passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("answer submit gating passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_delayed_attachment_question_is_restored(self) -> None:
        """A delayed attached question is not lost during a save."""

        script = self._save_harness()
        script += r"""
let messageAttachments = [];
const renderAttachments = () => {};
"""
        script += extract_function(self.source, "sendQuestion")
        script += r"""
byId("question").value = "";
answerSettingsSave.pending = {
  id: 1, project: "/saved/alpha", settings: confirmedAnswerSettings(),
};
sendQuestion({
  question: "Use this source", attachments: ["/tmp/a.txt"],
  files: [], leftOut: [], effort: "{}", settings: confirmedAnswerSettings(),
  seed: "77",
});
assert.equal(byId("question").value, "Use this source");
assert.equal(byId("effort-seed").value, "77");
assert.deepEqual(messageAttachments, ["/tmp/a.txt"]);
assert.match(error.textContent, /Confirm answer settings/);
console.log("attached answer preserved");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("attached answer preserved", result.stdout)


if __name__ == "__main__":
    unittest.main()
