"""Characterize project-local Intents and indexing settings UI in Node.

The tests exercise serialization and project identity without Qt, while
engine tests check core validation and index recovery.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import extract_function, run_node
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"


class TestIntentsInThePage(PageFixture):

    def test_values_of_a_scope_are_changed_saved_and_restored(self) -> None:
        self.page(r"""
send("opened", E.opened);
click("open-models");
click('.settings-tab[data-tab="intents"]');
send("project_behavior", E.project_behavior);
const { behavior } = E.project_behavior;
const [first] = behavior.intents;
const editors = () => at("intent-settings").querySelectorAll(
  ".behavior-editor");
assert.deepEqual(editors().map((editor) => editor.dataset.intentId),
  ["", ...behavior.intents.map(({ id }) => id)]);
const button = (editor, name) => editor.querySelectorAll("button").find(
  (item) => text(item) === name);
const change = () => enter(editors()[1].querySelector(
  '[data-behavior-path="description"]'), "Answer <b>briefly</b>");
change();
click(button(editors()[1], "Save settings"));
const [request] = asked("saveProjectBehavior");
assert.deepEqual(request.slice(0, 3), [E.opened.project, "intent", first.id]);
assert.equal(JSON.parse(request[3]).description, "Answer <b>briefly</b>");
assert.equal(request[4], behavior.revision);
// The saved values are shown as text.
const saved = structuredClone(behavior);
saved.intents[0].values.description = "Answer <b>briefly</b>";
send("project_behavior", { behavior: saved, request_id: request[5],
  saved: true, scope: "intent", intent_id: first.id });
assert.equal(editors()[1].querySelector(
  '[data-behavior-path="description"]').value, "Answer <b>briefly</b>");
assert.equal(at("intent-settings").querySelector("b"), null);
click(button(editors()[1], "Restore defaults"));
assert.equal(asked("saveProjectBehavior")[0][2], first.id);
""")

    def test_capabilities_of_the_index_are_saved(self) -> None:
        self.page(r"""
send("opened", E.opened);
send("project_behavior", E.project_behavior);
const { values } = E.project_behavior.behavior.capabilities;
assert.equal(values.code_graph, "auto");
assert.equal(at("code-graph").value, "auto");
assert.equal(at("document-headers").checked, values.document_headers);
enter("code-graph", "off");
click("save-index-capabilities");
await answer("confirm");
const [request] = asked("saveProjectBehavior");
assert.deepEqual(request.slice(0, 3),
  [E.opened.project, "capabilities", ""]);
assert.deepEqual(JSON.parse(request[3]), { ...values, code_graph: false });
assert.ok(busy);
""")

    def test_fields_of_an_editor_are_sent_as_the_core_reads_them(self):
        self.page(r"""
send("opened", E.opened);
click("open-models");
send("project_behavior", E.project_behavior);
const editor = () => at('[data-behavior-scope="global"]');
const change = (path, value) => enter(
  editor().querySelector(`[data-behavior-path="${path}"]`), value);
const save = () => {
  click(editor().querySelectorAll("button").find(
    (button) => text(button) === "Save settings"));
  return asked("saveProjectBehavior").map(([,,, values]) => {
    send("project_behavior", { ...E.project_behavior, error: "Not now." });
    return JSON.parse(values);
  })[0];
};
change("history.compact_context.enabled", false);
change("history.compact_context.max_tokens", "0");
for (const kind of ["_conditional", "_conditional_answer"]) {
  change(`${kind}_mode.evidence_available`, "custom");
  change(`${kind}_text.evidence_available`, "  My text. ");
  change(`${kind}_mode.evidence_unavailable`, "off");
  change(`${kind}_mode.multiple_sources`, "inherit");
}
change("_conditional_mode.incomplete_coverage", "default");
const { history, conditional_prompts, conditional_answer_guidance } = save();
assert.deepEqual(history.compact_context, { enabled: false, max_tokens: 0 });
const { global } = E.project_behavior.behavior;
const own = { evidence_available: "My text.", evidence_unavailable: false };
assert.deepEqual(conditional_prompts, { ...own, incomplete_coverage: true });
assert.deepEqual(conditional_answer_guidance, { ...own, incomplete_coverage:
  global.values.conditional_answer_guidance.incomplete_coverage });
// What cannot be read is refused, and nothing is sent.
for (const [path, value, message] of [
  ["history.compact_context.max_tokens", "1.5", /valid whole number/],
  ["_conditional_text.evidence_available", " ", /cannot be empty/],
  ["_conditional_answer_text.evidence_available", " ", /cannot be empty/],
]) {
  send("project_behavior", E.project_behavior);
  change(path, value);
  const mode = path.replace("_text.", "_mode.");
  if (mode !== path) change(mode, "custom");
  assert.equal(save(), undefined);
  assert.match(text(editor()), message);
}
""")

    def test_a_project_is_asked_for_only_while_none_is_open(self) -> None:
        self.page(r"""
const parts = ["index-capabilities-status", "memory-policy-status"];
const asking = () => parts.map((id) => /^Open a project/.test(text(id)));
send("settings", E.settings);
assert.deepEqual(asking(), [true, true]);
send("opened", E.opened);
send("project_behavior", E.project_behavior);
assert.deepEqual(parts.map((id) => text(id)), ["", ""]);
// What was saved is still said when the values are drawn again.
at("memory-policy-status").textContent = "Saved.";
setBusy(false);
assert.equal(text("memory-policy-status"), "Saved.");
click("home-logo");
click("leave-project-confirm");
send("settings", E.settings);
assert.deepEqual(asking(), [true, true]);
""")

    def test_descriptions_say_what_they_describe(self) -> None:
        self.page(r"""
send("opened", E.opened);
click("open-models");
send("project_behavior", E.project_behavior);
const labels = ["global", "intent"].map((scope) => text(at(
  `[data-behavior-scope="${scope}"] [data-behavior-path="description"]`)
  .closest("label")));
assert.deepEqual(labels, ["Project description (for routing)",
  "Intent description (for routing)"]);
""")


class TestIntentSettingsFrontend(unittest.TestCase):

    @unittest.skipUnless(shutil.which("node"), "Node.js unavailable")
    def test_editor_values_and_revision_aware_saving(self):
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r'''
const assert = require("node:assert/strict");
let openProjectPath = "/one";
let ready = true;
let projectBehaviorData = {project: "/one", revision: "rev"};
let behaviorSave = {nextId: 0, pending: null};
const calls = [];
const bridge = { saveProjectBehavior(...args) {calls.push(args);} };
function settingLabel(key) { return key; }
function field(path, kind, value) {
  return { dataset: {behaviorPath: path, behaviorKind: kind},
    value: String(value), checked: Boolean(value),
    checkValidity() {return true;} };
}
const controls = [
  field("description", "text", "Personal"),
  field("thinking", "select", "off"),
  field("retrieval.mode", "select", "search"),
  field("retrieval.strategy", "select", "hybrid"),
  field("retrieval.max_sources", "number", "3"),
  field("shortcuts", "lines", "^hello$\n^hi$"),
  field("_guidance_mode", "select", "inherit"),
  field("answer_guidance", "multiline", "Ignored"),
];
const base = {description: "Base", thinking: null,
  answer_guidance: null, shortcuts: [], retrieval: {
    mode: "search", strategy: "source_first", max_sources: 3,
    passages_per_source: 2, max_passages: 8,
    evidence_tokens: 5000, coverage: "bounded"}};
const status = {textContent: "", classList: {remove() {}, add() {}}};
const editor = {dataset: {initial: JSON.stringify(base),
    behaviorScope: "intent", intentId: "question_answering"},
  querySelectorAll() {return controls;},
  querySelector(selector) {
    if (selector.includes("_guidance_mode")) return controls[6];
    if (selector === ".behavior-status") return status;
    return null;
  }};
'''
        script += extract_function(source, 'behaviorValues')
        script += extract_function(source, 'saveBehaviorEditor')
        script += r'''
const values = behaviorValues(editor);
assert.equal(values.thinking, false);
assert.equal(values.answer_guidance, null);
assert.deepEqual(values.shortcuts, ["^hello$", "^hi$"]);
assert.equal(values.retrieval.strategy, "hybrid");
assert.equal(values.retrieval.max_sources, undefined);
saveBehaviorEditor(editor, values);
assert.deepEqual(calls[0], ["/one", "intent", "question_answering",
  JSON.stringify(values), "rev", 1]);
saveBehaviorEditor(editor, values);
assert.equal(calls.length, 1);
behaviorSave.pending = null;
openProjectPath = "/different";
saveBehaviorEditor(editor, values);
assert.equal(calls.length, 1);
console.log("intent editor passed");
'''
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("intent editor passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js unavailable")
    def test_indexing_capabilities_are_confirmed_and_serialized(self):
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r'''
const assert = require("node:assert/strict");
const fields = {
  "code-graph": {value: "off"},
  "document-headers": {checked: true},
  "index-capabilities-status": {textContent: ""},
};
const byId = (id) => fields[id];
let ready = true;
let busy = false;
let applyingIndexing = false;
let openProjectPath = "/one";
let projectBehaviorData = {project: "/one", revision: "rev",
  capabilities: {values: {code_graph: "auto", document_headers: false},
    defaults: {code_graph: "auto", document_headers: false}}};
let behaviorSave = {nextId: 0, pending: null};
const calls = [];
const bridge = {saveProjectBehavior(...args) {calls.push(args);}};
let approved = false;
async function askKilin() { return approved; }
function setBusy(value) {busy = value;}
function showIndexingCapabilities() {}
'''
        script += extract_function(source, 'indexingCapabilityValues')
        script += extract_function(source, 'saveIndexCapabilities').replace(
            'function saveIndexCapabilities(',
            'async function saveIndexCapabilities(', 1,
        )
        script += r'''
(async () => {
  assert.deepEqual(indexingCapabilityValues(),
    {code_graph: false, document_headers: true});
  await saveIndexCapabilities();
  assert.equal(calls.length, 0);
  approved = true;
  await saveIndexCapabilities();
  assert.deepEqual(calls[0], ["/one", "capabilities", "",
    JSON.stringify({code_graph: false, document_headers: true}),
    "rev", 1]);
  assert.equal(busy, true);
  assert.equal(applyingIndexing, true);
  await saveIndexCapabilities();
  assert.equal(calls.length, 1);
  console.log("indexing capabilities passed");
})().catch((error) => {console.error(error); process.exitCode = 1;});
'''
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("indexing capabilities passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
