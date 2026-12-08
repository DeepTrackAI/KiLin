"""Exercise version reporting and stale-response handling without Qt."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import subprocess
import unittest


_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"
_HARNESS = r'''
const assert = require("node:assert/strict");
const fs = require("node:fs");
class Element {
  constructor() {
    this.children = []; this.textContent = ""; this.open = false;
    this.disabled = false; this.handlers = {}; this.attributes = {};
    this.classList = { contains: (name) => this.hidden && name === "hidden" };
  }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  setAttribute(name, value) { this.attributes[name] = value; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  set innerHTML(value) { throw Error("Do not render plugin text as HTML"); }
}
const elements = new Map();
const get = (id) => {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
};
const banners = [new Element(), new Element(), new Element()];
globalThis.document = {
  getElementById: get,
  createElement: () => new Element(),
  querySelectorAll: (selector) => selector === "[data-kilin-version]"
    ? banners : [],
};
eval(fs.readFileSync(process.argv[1], "utf8"));
const requests = [];
const copies = [];
const bridge = {
  requestVersions: (id) => requests.push(id),
  copyText: (text) => copies.push(JSON.parse(text)),
};
let busy = false;
let project = "";
const panel = new globalThis.VersionPanel(bridge, () => busy, () => project);
const inventory = {
  application: {version: "0.7.0b2"},
  contracts: {tool_api: 3, project_type_schema: 4, trace_format: 5},
  persistent_formats: {recording: 7, code_graph: "graph-v9"},
  tools: [{name: "active", origin: "user", available: true,
           version: "0.3.0", api_version: 3},
          {name: "broken", origin: "user", available: false, version: null,
           error: "<script>unsafe diagnostic</script>"}],
  project_types: [{type_id: "example", version: "0.2.0", schema_version: 4}],
  installed: [{name: "disk-only", kind: "tool", path: "/plugins/disk-only"}],
  pending: [{name: "active", kind: "tool", action: "update",
             version: "0.4.0", api_version: 3, sha256: "new-digest"}],
  directory: "/plugins", errors: {pending: "Example warning"},
};
const reply = (extra = {}) => panel.handleEvent({
  request_id: requests.at(-1), inventory, project, creation_provenance: null,
  ...extra,
});
const text = (element) =>
  [element.textContent, ...element.children.map(text)].join(" ");
'''


class TestVersionsFrontend(unittest.TestCase):
    """Keep version reporting in the application-wide Settings region."""

    def test_panel_and_banners_are_wired_without_version_literals(self):
        page = (_WEB / "index.html").read_text(encoding="utf-8")
        region = page.index('id="settings-versions"')
        self.assertLess(region, page.index('id="settings-project-region"'))
        section = page[region:page.index("</section>", region)]
        self.assertNotIn("data-settings-tab", section)
        self.assertIn('id="version-panel"', section)
        self.assertIn('id="version-copy"', section)
        self.assertEqual(page.count("data-kilin-version"), 3)
        self.assertIn('src="version_panel.js"', page)
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        self.assertIn('data.event === "versions"', source)
        self.assertIn("bridge.applicationVersion?", source)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_full_report_copy_busy_and_project_correlation(self):
        script = r'''
get("models-panel").hidden = true;
get("version-panel").open = true;
panel.opened();
assert.equal(requests.length, 0);
get("models-panel").hidden = false;
busy = true;
panel.refreshIfOpen();
assert.equal(requests.length, 0);
assert.equal(get("version-refresh").disabled, true);
busy = false;
panel.refreshIfOpen();
assert.equal(requests.length, 1);
assert.equal(get("version-copy").disabled, true);
reply({request_id: "stale"});
assert.ok(panel.request);
reply();
assert.equal(get("version-copy").disabled, false);
for (const banner of banners) assert.equal(banner.textContent, "0.7.0b2");
const content = text(get("version-inventory"));
for (const value of ["0.7.0b2", "0.3.0", "0.4.0", "0.2.0", "Active",
  "Unavailable", "Unknown", "disk-only", "No open project", "graph-v9",
  "Example warning", "new-digest", "<script>unsafe diagnostic</script>"]) {
  assert.ok(content.includes(value), value);
}
panel.copy();
assert.deepEqual(copies[0], {
  inventory, project: "", creation_provenance: null,
});
project = "/new/project";
panel.refreshIfOpen();
assert.equal(requests.length, 2);
assert.equal(get("version-copy").disabled, true);
reply({request_id: requests[0]});
assert.ok(panel.request);
const creation = {created_with_kilin: "0.0.1",
  created_with_project_type: "example",
  created_with_project_type_version: "0.0.2",
  created_with_project_type_schema_version: 1,
  created_with_project_type_sha256: "a".repeat(64)};
reply({creation_provenance: creation});
assert.ok(text(get("version-inventory")).includes("0.0.1"));
panel.copy();
assert.deepEqual(copies[1].creation_provenance, creation);
panel.invalidate();
assert.equal(requests.length, 3);
panel.interrupted();
reply();
assert.equal(get("version-copy").disabled, true);
assert.match(get("version-status").textContent, /interrupted/);
panel.refresh();
reply({error: "Failed to read report", inventory: undefined});
assert.equal(get("version-copy").disabled, true);
assert.equal(get("version-status").textContent, "Failed to read report");
const invalidOrigins = [null, undefined, [], "unknown", ...Object.keys(
  creation).map((key) => {
    const missing = { ...creation };
    delete missing[key];
    return missing;
  }), { ...creation, created_with_kilin: null },
  { ...creation, created_with_project_type_schema_version: "1" },
  { ...creation, obsolete: true }];
for (const origin of invalidOrigins) {
  panel.refresh();
  reply({ creation_provenance: origin });
  assert.equal(get("version-copy").disabled, true);
  assert.equal(get("version-status").textContent,
    "Version report unavailable.");
  assert.equal(panel.snapshot, null);
  assert.equal(text(get("version-inventory")).includes(
    "Unknown (no recorded creation metadata)"), false);
}
console.log("versions frontend passed");
'''
        result = subprocess.run(
            [shutil.which("node"), "-e",
             "eval(require('node:fs').readFileSync(0, 'utf8'))",
             str(_WEB / "version_panel.js")],
            input=_HARNESS + script, text=True, encoding="utf-8",
            capture_output=True, timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("versions frontend passed", result.stdout)
