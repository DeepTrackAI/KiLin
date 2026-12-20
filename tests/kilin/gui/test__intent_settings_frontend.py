"""Characterize project-local Intents and indexing settings UI in Node.

The tests exercise serialization and project identity without Qt, while
engine tests check core validation and index recovery.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import re
import shutil
import unittest

from tests.kilin.gui._frontend_support import extract_function, run_node

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"


class TestIntentSettingsFrontend(unittest.TestCase):

    def test_editor_panel_and_protocol_are_connected(self):
        page = (_WEB / "index.html").read_text(encoding="utf-8")
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        self.assertIn('data-tab="intents">Intents</button>', page)
        self.assertIn('data-settings-tab="intents"', page)
        self.assertIn('id="intent-settings"', page)
        self.assertIn('bridge.requestProjectBehavior()', source)
        self.assertIn('bridge.saveProjectBehavior(', source)
        self.assertIn('data.event === "project_behavior"', source)
        self.assertIn('save.textContent = "Save settings"', source)
        self.assertIn('restore.textContent = "Restore defaults"', source)
        self.assertNotIn(
            'innerHTML', extract_function(source, 'renderProjectBehavior')
        )
        for key in (
            'code-graph', 'document-headers', 'save-index-capabilities',
            'reset-index-capabilities', 'index-capabilities-status',
        ):
            self.assertIn(f'id="{key}"', page)

    @unittest.skipUnless(shutil.which("node"), "Node.js unavailable")
    def test_description_labels_are_specific_to_editor_scope(self):
        """Check the actual GUI label expression for both editor scopes."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        editor = extract_function(source, "createBehaviorEditor")
        match = re.search(
            r'const descriptionLabel = scope === "global".*?;',
            editor,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(match)
        self.assertIn(
            'behaviorField("description", descriptionLabel', editor
        )
        script = r"""
const assert = require("node:assert/strict");
for (const [scope, expected] of [
  ["global", "Project description (for routing)"],
  ["intent", "Intent description (for routing)"],
]) {
"""
        script += match.group(0) + "\n"
        script += r"""
  assert.equal(descriptionLabel, expected);
}
console.log("description labels passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("description labels passed", result.stdout)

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
    def test_compact_context_global_editor_serialization(self):
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        self.assertIn(
            'behaviorField("history.compact_context.enabled"', source
        )
        self.assertIn(
            'behaviorField("history.compact_context.max_tokens"', source
        )
        script = r"""
const assert = require("node:assert/strict");
const controls = [
  {dataset: {behaviorPath: "history.compact_context.enabled",
    behaviorKind: "checkbox"}, checked: false},
  {dataset: {behaviorPath: "history.compact_context.max_tokens",
    behaviorKind: "number"}, value: "0", checkValidity: () => true},
];
const editor = {dataset: {behaviorScope: "global", initial: JSON.stringify({
  history: {recent_turns: 2,
    compact_context: {enabled: true, max_tokens: 512}},
})}, querySelectorAll: () => controls};
function settingLabel(key) { return key; }
"""
        script += extract_function(source, "behaviorValues")
        script += r"""
assert.deepEqual(behaviorValues(editor), {
  history: {recent_turns: 2, compact_context: {enabled: false, max_tokens: 0}},
});
controls[1].value = "1.5";
assert.throws(() => behaviorValues(editor), /valid whole number/);
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node.js unavailable")
    def test_conditional_editor_serializes_all_four_modes(self):
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const controls = new Map();
function field(name, value) {
  controls.set(name, {dataset: {behaviorPath: name, behaviorKind: "text"},
    value});
}
field("_conditional_mode.evidence_available", "custom");
field("_conditional_text.evidence_available", "  My citation text.  ");
field("_conditional_mode.evidence_unavailable", "off");
field("_conditional_mode.multiple_sources", "inherit");
field("_conditional_mode.incomplete_coverage", "default");
const base = {conditional_prompts: {multiple_sources: true}};
const editor = {dataset: {initial: JSON.stringify(base),
  behaviorScope: "global"}, querySelectorAll: () => [...controls.values()],
  querySelector: (selector) => controls.get(selector.split('"')[1])};
"""
        script += extract_function(source, "behaviorValues")
        script += r"""
assert.deepEqual(behaviorValues(editor), {conditional_prompts: {
  evidence_available: "My citation text.", evidence_unavailable: false,
  incomplete_coverage: true}});
controls.get("_conditional_text.evidence_available").value = " ";
assert.throws(() => behaviorValues(editor), /cannot be empty/);
console.log("conditional editor passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("conditional editor passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js unavailable")
    def test_conditional_guidance_editor_serializes_text_and_false(self):
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const controls = new Map();
function field(name, value) {
  controls.set(name, {dataset: {behaviorPath: name, behaviorKind: "text"},
    value});
}
field("_conditional_answer_mode.evidence_available", "custom");
field("_conditional_answer_text.evidence_available", "  My guidance. ");
field("_conditional_answer_mode.evidence_unavailable", "off");
field("_conditional_answer_mode.multiple_sources", "inherit");
const base = {conditional_prompts: {multiple_sources: true},
  conditional_answer_guidance: {multiple_sources: "Old text"}};
const editor = {dataset: {initial: JSON.stringify(base),
  behaviorScope: "global"}, querySelectorAll: () => [...controls.values()],
  querySelector: (selector) => controls.get(selector.split('"')[1])};
"""
        script += extract_function(source, "behaviorValues")
        script += r"""
assert.deepEqual(behaviorValues(editor), {
  conditional_prompts: {multiple_sources: true},
  conditional_answer_guidance: {
    evidence_available: "My guidance.", evidence_unavailable: false}});
controls.get("_conditional_answer_text.evidence_available").value = " ";
assert.throws(() => behaviorValues(editor), /cannot be empty/);
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)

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
