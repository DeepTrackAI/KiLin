"""Exercise the model settings editor and exact sparse bridge requests."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
from unittest import TestCase, skipUnless

from tests.kilin.gui._frontend_support import run_node

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"
_HARNESS = r'''
const assert = require("node:assert/strict");
const fs = require("node:fs");
class Element {
  constructor() {
    this.children = []; this.textContent = ""; this.dataset = {};
    this.handlers = {}; this.value = ""; this.attributes = {};
  }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  setAttribute(name, value) { this.attributes[name] = value; }
  append(...nodes) { this.children.push(...nodes); }
  prepend(...nodes) { this.children.unshift(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  querySelectorAll(selector) {
    const key = selector.includes("-field") ? "modelOverrideField"
      : "modelOverrideAction";
    const matches = this.dataset[key] === undefined ? [] : [this];
    return [...matches, ...this.children.flatMap(n =>
      n.querySelectorAll(selector))];
  }
  set innerHTML(value) { throw Error("Editor must render plain text"); }
}
const elements = new Map();
const get = id => {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
};
const el = id => get(`model-generation-${id}`);
globalThis.document = {getElementById: get,
  createElement: () => new Element()};
eval(fs.readFileSync(process.argv[1], "utf8"));
const requests = [], snapshots = [], confirms = [];
let busy = false, visible = true, discard = false;
const context = {project: "/project", available: true, backend: "mlx",
  model_id: "example/active", thinking: false,
  temperatures: [0.2, 1], models: {mlx: ["example/active", "example/other"],
    torch: ["example/torch"]}};
const panel = new globalThis.ModelGenerationPanel(
  {modelGenerationSettings: raw => requests.push(JSON.parse(raw))},
  () => context, () => busy, () => visible,
  async (...args) => { confirms.push(args); return discard; },
  snapshot => snapshots.push(snapshot));
const top = {name: "top_p", kind: "number", group: "Sampling",
  value: 0.9, inherited: 0.9, recommended: 0.9, minimum: 0, maximum: 1,
  effective: 0.9, source: "model_native",
  recommendation_source: "model_native",
  overridden: false, supported: true, activity: "active"};
const seed = {name: "seed", kind: "integer",
  group: "Other generation settings",
  value: "9223372036854775807", inherited: null, recommended: null,
  minimum: "0", maximum: "9223372036854775807", nullable: true,
  effective: "9223372036854775807", source: "project_override",
  overridden: true, supported: true, activity: "inactive"};
const obsolete = {name: "old_key", value: "True", supported: false,
  overridden: true, error: "Unsupported saved override"};
const preview = {implementation: "kilin.llm.GenericLLM", metadata_known: true,
  model_type: "example", thinking_capability: "unknown", revision: "abc",
  standard_temperature: 0.2, selection_reason: "generic_no_match",
  mode_active: true, parameters: [top, seed, obsolete],
  record_revision: "rev"};
const reply = (extra = {}) => panel.accept({ ...requests.at(-1), preview,
  saved: false, llm_settings: {}, ...extra });
const text = element => [element.textContent,
  ...element.children.map(text)].join(" ");
'''


class TestModelGenerationFrontend(TestCase):
    @skipUnless(shutil.which("node"), "Node.js is not available")
    def test_sparse_edits_and_stale_acknowledgements(self):
        script = r'''
(async () => {
  panel.opened();
  assert.equal(requests.length, 1);
  assert.equal(requests[0].model_id, context.model_id);
  reply({model_id: "stale"});
  assert.ok(panel.request);
  reply();
  assert.equal(el("save").disabled, true);
  assert.match(text(el("parameters")), /Unsupported saved override/);
  assert.match(text(el("parameters")), /9223372036854775807/);
  assert.match(text(el("parameters")), /model native; active/);
  assert.equal(el("parameters").querySelectorAll(
    "[data-model-override-field]")[0].disabled, true);
  panel.send("save");
  assert.equal(requests.length, 1);
  panel.toggleOverride(top);
  assert.equal(el("save").disabled, false);
  panel.send("save");
  assert.deepEqual(requests.at(-1).changes, {top_p: 0.9});
  assert.deepEqual(requests.at(-1).remove, []);
  assert.equal(requests.at(-1).revision, "rev");
  assert.equal(await panel.confirmDiscard(), false);
  reply({request_id: 1});
  assert.ok(panel.saving());
  reply({error: "Model settings changed. Refresh first."});
  assert.equal(panel.dirty(), true);
  assert.match(el("status").textContent, /Refresh first/);
  panel.discard();
  panel.toggleOverride(seed);
  panel.send("save");
  assert.deepEqual(requests.at(-1).changes, {});
  assert.deepEqual(requests.at(-1).remove, ["seed"]);
  reply({saved: true, preview: {...preview, parameters: [top, obsolete],
    record_revision: "rev2"}, llm_settings: {example: {}}});
  assert.equal(panel.dirty(), false);
  assert.deepEqual(snapshots.at(-1), {example: {}});
  panel.resetAll();
  assert.deepEqual([...panel.removals], ["old_key"]);
  el("model").value = "example/other";
  await panel.select("model");
  assert.equal(panel.selection.model_id, "example/active");
  assert.equal(panel.dirty(), true);
  discard = true;
  el("model").value = "example/other";
  await panel.select("model");
  assert.equal(requests.at(-1).model_id, "example/other");
  assert.equal(context.model_id, "example/active");
  assert.equal(panel.dirty(), false);
  assert.equal(confirms.length, 2);
  const stale = {...requests.at(-1), preview};
  context.project = "/new";
  panel.refreshIfOpen();
  panel.accept(stale);
  assert.ok(panel.request);
  assert.equal(requests.at(-1).project, "/new");
})().catch(error => { console.error(error); process.exitCode = 1; });
'''
        result = run_node(_HARNESS + script, args=(str(
            _WEB / "model_generation_panel.js"
        ),))
        self.assertEqual(result.returncode, 0, result.stderr)

    @skipUnless(shutil.which("node"), "Node.js is not available")
    def test_creation_draft_and_exact_seed_input(self):
        script = r'''
context.project = "";
panel.opened();
assert.equal(requests[0].draft, "{}");
assert.equal(requests[0].standard_temperature, 0.2);
reply({draft: "{}"});
const input = el("parameters").querySelectorAll(
  "[data-model-override-field]")[1];
assert.equal(input.type, "text");
assert.equal(input.value, "9223372036854775807");
input.value = "9223372036854775806";
input.handlers.input();
panel.send("save");
assert.deepEqual(requests.at(-1).changes, {seed: "9223372036854775806"});
const draft = '{"example/active":{"mlx":{"nonthinking":'
  + '{"seed":9223372036854775806}}}}';
reply({draft, saved: true});
assert.equal(panel.creationDraft, draft);
panel.closed();
panel.opened();
assert.equal(requests.at(-1).draft, draft);
context.project = "/created";
panel.refreshIfOpen();
assert.equal(panel.creationDraft, "{}");
assert.ok(!("draft" in requests.at(-1)));
'''
        result = run_node(_HARNESS + script, args=(str(
            _WEB / "model_generation_panel.js"
        ),))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_models_tab_and_quick_controls_are_connected(self):
        page = (_WEB / "index.html").read_text(encoding="utf-8")
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        self.assertIn('src="model_generation_panel.js"', page)
        models = page[page.index('class="settings-section models-section"'):]
        self.assertIn('id="model-generation-save"', models)
        self.assertIn('id="effort-max-new-tokens"', page)
        self.assertIn('id="effort-model-settings"', page)
        self.assertIn('data.event === "model_generation_settings"', source)
        self.assertIn('generation_provenance', source)
        self.assertIn('Recorded generation settings', source)
