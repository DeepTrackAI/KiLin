"""Exercise the complete plugin panel in Node without native Qt."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import subprocess
import unittest

_ROOT = Path(__file__).resolve().parents[3] / "kilin/gui/web"

# A minimal DOM supplies only the operations used by the production panel.
# Reject HTML insertion to keep candidate names and diagnostics inert.
_HARNESS = r'''
const assert = require("node:assert/strict");
class Element {
  constructor(tag = "div") {
    this.tag = tag;
    this.children = [];
    this.dataset = {};
    this.handlers = {};
    this.attributes = {};
    this.disabled = false;
    this.open = false;
    this.textContent = "";
    const classes = new Set();
    this.classList = {
      add: (value) => classes.add(value),
      remove: (value) => classes.delete(value),
      contains: (value) => classes.has(value),
    };
  }
  set innerHTML(_) { throw Error("Do not inject candidate HTML"); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener(name, callback) { this.handlers[name] = callback; }
  setAttribute(name, value) { this.attributes[name] = value; }
  querySelectorAll(selector) {
    const found = [];
    for (const child of this.children) {
      if (selector === "[data-plugin-action]" &&
          "pluginAction" in child.dataset) found.push(child);
      if (selector === "details[data-plugin-group]" &&
          child.tag === "details" &&
          "pluginGroup" in child.dataset) found.push(child);
      found.push(...child.querySelectorAll(selector));
    }
    return found;
  }
  click() { if (!this.disabled) return this.handlers.click?.(); }
}
const elements = new Map();
const document = globalThis.document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  },
  createElement: (tag) => new Element(tag),
};
const get = (id) => document.getElementById(id);
const section = get("plugin-panel");
for (const id of ["plugin-refresh", "plugin-choose-tool", "plugin-choose-type",
                  "plugin-structure", "plugin-validate", "plugin-stage",
                  "plugin-clear"]) {
  get(id).dataset.pluginAction = "";
  section.append(get(id));
}
section.append(get("plugin-inventory"));
get("models-panel").classList.add("hidden");
get("plugin-candidate").classList.add("hidden");
const sent = [], confirmations = [], selected = [], busyChanges = [];
let busy = false, approval = false;
let candidatePath = "";
const bridge = {
  managePlugins: (raw) => sent.push(JSON.parse(raw)),
  choosePluginPath: (kind, callback) => {
    selected.push(kind); callback(candidatePath);
  },
};
require(process.argv[1]);
const panel = new globalThis.PluginPanel(bridge, () => busy,
  (value) => { busy = value; busyChanges.push(value); panel.refreshIfOpen(); },
  async (...args) => { confirmations.push(args); return approval; });
const reply = (extra = {}) => {
  const {request_id, operation} = sent.at(-1);
  panel.handleEvent({event: "plugins", request_id, operation, ...extra});
};
const inventory = {
  directory: "/plugins", errors: {},
  tools: [{name: "bundled", origin: "distribution", available: true,
           version: "1.0.0", api_version: 1},
          {name: "bundled", origin: "user", available: false,
           error: "conflicting user copy"},
          {name: "broken", origin: "user", available: false,
           error: "<script>unsafe diagnostic</script>"}],
  project_types: [{type_id: "missing", origin: "user", available: false,
                   version: "0.1.0", schema_version: 1,
                   required_tools: ["not_installed"],
                   error: "Missing tool"}],
  installed: [{kind: "tool", name: "bundled", path: "/plugins/bundled"},
              {kind: "tool", name: "broken", path: "/plugins/broken"},
              {kind: "project_type", name: "missing",
               path: "/plugins/missing.json"},
              {kind: "tool", name: "disk_only", path: "/plugins/disk_only"}],
  pending: [{kind: "tool", name: "broken", action: "remove", error: "retry"}],
};
const groups = () => get("plugin-inventory")
  .querySelectorAll("details[data-plugin-group]");
const group = (id) => groups().find((node) => node.dataset.pluginGroup === id);
const buttons = (node) => node.querySelectorAll("[data-plugin-action]");
const allText = (node) =>
  [node.textContent, ...node.children.map(allText)].join(" ");
'''


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestPluginPanel(unittest.TestCase):
    """Keep trust, correlation and runtime availability distinct."""

    def run_script(self, script):
        result = subprocess.run(
            [shutil.which("node"), "-e",
             "eval(require('node:fs').readFileSync(0, 'utf8'))",
             str(_ROOT / "plugin_panel.js")],
            input=_HARNESS + script, text=True, encoding="utf-8",
            capture_output=True, timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("passed", result.stdout)

    def test_inventory_and_busy_controls(self):
        self.run_script(r'''
section.open = true;
panel.opened();
assert.equal(sent.length, 0); // Closed Settings never sends requests.
get("models-panel").classList.remove("hidden");
busy = true;
panel.opened();
assert.equal(sent.length, 0);
assert.equal(get("plugin-refresh").disabled, true);
busy = false;
panel.refreshIfOpen();
assert.equal(sent[0].operation, "list");
reply({inventory});
assert.equal(get("plugin-summary").textContent, "1 pending");
assert.match(allText(get("plugin-inventory")), /every KíLín application/);
assert.match(allText(group("tool:user")), /disk_only/);
assert.match(allText(group("tool:user")), /<script>unsafe diagnostic/);
assert.equal(buttons(group("tool:distribution")).length, 0);
assert.equal(buttons(group("tool:user")).length, 4);
assert.match(allText(group("project_type:user")), /not_installed/);
assert.match(allText(group("project_type:user")), /Version 0\.1\.0/);
assert.equal(busy, false);
busy = true;
panel.refreshIfOpen();
assert.ok(buttons(group("tool:user")).every((button) => button.disabled));
console.log("inventory passed");
''')

    def test_candidate_trust_and_response_correlation(self):
        self.run_script(r'''
(async () => {
  await panel.choose("tool");
  assert.equal(panel.candidate, null); // Dialog canceled.
  candidatePath = "/drafts/example";
  panel.choose("tool");
  assert.equal(sent.length, 0); // Choosing never runs candidate code.
  await panel.candidateAction("structure");
  assert.equal(confirmations.length, 0);
  assert.equal(sent.at(-1).trusted, false);
  assert.equal(busy, true);
  reply({validation: {name: "example", runtime_checked: false, error: null}});
  assert.match(get("plugin-validation").textContent, /not executed/);
  assert.equal(busy, false);
  await panel.candidateAction("validate");
  assert.equal(sent.length, 1); // Trust canceled.
  assert.match(confirmations[0][1], /\/drafts\/example/);
  assert.match(confirmations[0][1], /not a security sandbox/);
  approval = true;
  await panel.candidateAction("validate");
  assert.equal(sent.at(-1).trusted, true);
  const id = sent.at(-1).request_id;
  panel.handleEvent({event: "plugins", request_id: "stale",
                     operation: "validate", error: "wrong"});
  assert.equal(panel.request.request_id, id);
  assert.equal(busy, true);
  reply({validation: {name: "example", runtime_checked: true,
                      version: "1.0.0", api_version: 1,
                      warnings: ["Bad optional help"]}});
  assert.match(get("plugin-validation").textContent, /Bad optional help/);
  assert.match(get("plugin-validation").textContent, /API 1/);
  approval = false;
  await panel.candidateAction("install");
  assert.equal(sent.length, 2); // Validate trust is not reused.
  approval = true;
  await panel.candidateAction("install");
  reply({change: {name: "example", action: "install"}, inventory});
  assert.equal(panel.candidate, null);
  assert.equal(busy, false);
  assert.match(get("plugin-status").textContent, /queued/);
  candidatePath = "/drafts/example.json";
  panel.choose("project_type");
  const count = confirmations.length;
  await panel.candidateAction("install");
  assert.equal(confirmations.length, count);
  assert.equal(sent.at(-1).kind, "project_type");
  assert.equal(sent.at(-1).trusted, false);
  console.log("trust passed");
})().catch((error) => { console.error(error); process.exitCode = 1; });
''')

    def test_update_remove_cancel_and_interruption(self):
        self.run_script(r'''
(async () => {
  panel.render(inventory);
  candidatePath = "/drafts/bundled";
  await buttons(group("tool:user"))[0].click();
  assert.equal(panel.candidate.operation, "update");
  assert.equal(panel.candidate.name, "bundled");
  approval = true;
  await panel.candidateAction("update");
  assert.equal(sent.at(-1).name, "bundled");
  const interrupted = sent.at(-1);
  assert.equal(panel.blocking(), true);
  panel.interrupted();
  busy = false;
  panel.handleEvent({event: "plugins", ...interrupted,
                     change: {name: "bundled", action: "update"}});
  assert.match(get("plugin-status").textContent, /interrupted/);
  assert.equal(sent.length, 1);
  panel.refresh();
  assert.equal(sent.at(-1).operation, "list");
  reply({inventory});
  assert.equal(panel.blocking(), false);
  await panel.entryAction("remove", "tool", "disk_only");
  assert.equal(sent.at(-1).operation, "remove");
  reply({error: "Denied", inventory});
  assert.equal(get("plugin-status").textContent, "Denied");
  assert.equal(busy, false);
  const cancel = buttons(get("plugin-inventory")).find((button) =>
    button.textContent === "Cancel pending change…");
  await cancel.click();
  assert.equal(sent.at(-1).operation, "cancel");
  assert.equal(sent.at(-1).name, "broken");
  reply({canceled: true, inventory: {...inventory, pending: []}});
  assert.equal(get("plugin-summary").textContent, "4 user plugins");
  console.log("interruption passed");
})().catch((error) => { console.error(error); process.exitCode = 1; });
''')

    def test_settings_section_is_not_project_specific(self):
        html = (_ROOT / "index.html").read_text(encoding="utf-8")
        script = (_ROOT / "app.js").read_text(encoding="utf-8")
        self.assertLess(html.index('id="settings-plugins"'),
                        html.index('id="settings-project-region"'))
        self.assertLess(html.index('src="plugin_panel.js"'),
                        html.index('src="app.js"'))
        self.assertIn("new globalThis.PluginPanel(", script)
        self.assertIn("kilinPluginPanel?.handleEvent(data)", script)
        self.assertIn("kilinPluginPanel?.interrupted()", script)
        self.assertIn("kilinPluginPanel?.refreshIfOpen()", script)


if __name__ == "__main__":
    unittest.main()
