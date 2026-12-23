"""Exercise the transactional source editor without Qt or model loading.

The Node harness uses the production controller and a real core inspection;
rendering is stubbed only for tests of state transitions and command framing.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from kilin.gui._source_organization import inspect_payload
from kilin.workspace import prepare_sources_workspace
from tests.kilin.gui._frontend_support import extract_function, run_node


_ROOT = Path(__file__).resolve().parents[3] / "kilin/gui/web"

_HARNESS = r'''
const assert = require("node:assert/strict");
const fixture = JSON.parse(process.argv[1]);
const panel = Object.create(SourceOrganizationPanel.prototype);
const fields = new Map();
let busy = false, project = fixture.project, selected = [], sent = [];
Object.assign(panel, {
  bridge: {sourceOrganization: raw => sent.push(JSON.parse(raw))},
  isBusy: () => busy, setBusy: value => { busy = value; },
  currentProject: () => project, confirm: async () => true,
  sequence: 0, epoch: 0, request: null, preview: null, edits: [],
  dialog: {open: false, close() {this.open = false;}},
  dropTargetsChanged() {},
  element(id) {
    if (!fields.has(id)) fields.set(id, {value: "", checked: false,
      type: ["adopt-type", "adopt-detectors"].includes(id)
        ? "checkbox" : "text"});
    return fields.get(id);
  },
  selection: () => selected,
  render() {}, renderPreview() {}, renderDraft() {}, renderSelection() {},
  updateControls() {},
});
panel.opened(project, fixture.payload);
const accepted = structuredClone(panel.inspection);
const latest = () => sent.at(-1);
function reply(extra = {}) {
  panel.handleEvent({...latest(), ...extra});
}
'''


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestSourceOrganizationFrontend(unittest.TestCase):
    """Protect the editor's authority, scope and protocol boundaries."""

    def _run(self, script):
        """Run the controller against a real reviewing-project inspection."""

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            files = []
            for name in ("manuscript.md", "supplement.md"):
                source = root / name
                source.write_text("Evidence.\n", encoding="utf-8")
                files.append(source)
            project = prepare_sources_workspace(
                files, "reviewing", root / "project"
            )
            fixture = {"project": str(project.root),
                       "payload": inspect_payload(project)}
            source = (_ROOT / "source_organization_panel.js").read_text(
                encoding="utf-8"
            )
            result = run_node(source + "\n" + _HARNESS + script,
                              args=[json.dumps(fixture)])
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_only_correlated_preview_can_authorize_apply(self):
        self._run(r'''
selected = ["manuscript.md", "supplement.md"];
panel.stageRoles("primary");
panel.requestPreview();
const preview = latest();
assert.deepEqual(preview, {operation: "preview", project, request_id: 1,
  revision: accepted.revision, sha256: accepted.sha256,
  edits: selected.map(path => ({kind: "role", path, role: "primary"}))});
for (const extra of [{project: "foreign"}, {request_id: 99},
                     {operation: "apply"}]) {
  reply({changed: true, preview_id: "wrong", ...extra});
  assert.equal(panel.preview, null);
  assert.equal(busy, true);
}
reply({changed: true, preview_id: "valid"});
assert.deepEqual(panel.inspection, accepted);
assert.equal(busy, false);
panel.apply();
assert.deepEqual(latest(), {operation: "apply", project,
  request_id: 2, preview_id: "valid"});
panel.apply();
assert.equal(sent.length, 2);
panel.handleEvent({...preview, changed: true, preview_id: "old"});
assert.equal(panel.request.operation, "apply");
reply({inspection: accepted, changed: true, revision: 1});
assert.equal(panel.preview, null);
assert.equal(panel.edits.length, 0);
''')

    def test_draft_and_lifecycle_invalidate_tokens(self):
        self._run(r'''
selected = ["manuscript.md"];
panel.stageRoles("primary");
panel.requestPreview();
reply({changed: true, preview_id: "first"});
panel.stageRoles("background");
panel.apply();
assert.equal(sent.length, 1);
panel.requestPreview();
const request = latest();
panel.lifecycle({project: "foreign", inspection: accepted});
assert.equal(panel.request.invalidated, undefined);
panel.lifecycle({project, inspection: accepted});
assert.equal(panel.request.invalidated, true);
assert.equal(busy, true);
panel.handleEvent({...request, changed: true, preview_id: "late"});
assert.equal(panel.preview, null);
assert.equal(panel.inspection, null);
assert.equal(busy, false);
panel.opened(project, fixture.payload);
panel.requestPreview();
assert.equal(latest().request_id, 3);
reply({error: "Invalid edit"});
assert.equal(panel.notice, "Invalid edit");
panel.requestPreview();
reply({changed: true, preview_id: "fresh"});
panel.apply();
reply({error: "Stale state", conflict: true});
assert.equal(panel.inspection, null);
assert.match(panel.notice, /Refresh inspection/);
''')

    def test_exact_scope_and_declaration_options(self):
        self._run(r'''
assert.equal(panel.workspaceSource("sources/manuscript.md"), "manuscript.md");
for (const path of ["outputs/manuscript.md", "sources/../manuscript.md",
                    "sources/missing.md"]) {
  assert.equal(panel.workspaceSource(path), null);
}
assert.deepEqual(panel.pendingAttachments(["sources/supplement.md"]),
                 ["supplement.md"]);
assert.deepEqual(panel.pendingAttachments(["templates/manuscript.md"]), []);
const base = panel.previewFields();
assert.deepEqual(Object.keys(base).sort(), ["edits", "revision", "sha256"]);
panel.element("roles").value += "\nnew_role";
panel.element("default-role").value = "new_role";
panel.element("role-mapping").value = '{"primary":"new_role"}';
const changed = panel.previewFields();
assert.equal(changed.organization.default_role, "new_role");
assert.deepEqual(changed.role_mapping, {primary: "new_role"});
assert.equal(Object.hasOwn(changed, "rebind"), false);
assert.equal(panel.settingsFields().includes("rebind"), false);
assert.deepEqual(panel.inspection, accepted);
panel.element("adopt-type").checked = true;
assert.equal(panel.previewFields().organization, undefined);
assert.equal(panel.previewFields().adopt_type_defaults, true);
panel.element("relation-mapping").value = "[]";
panel.requestPreview();
assert.equal(sent.length, 0);
assert.match(panel.notice, /Invalid declaration or mapping/);
''')

    def test_missing_state_and_uncertain_transport(self):
        self._run(r'''
(async () => {
  panel.opened(project, {error_type: "ValueError"});
  await panel.initialize();
  assert.equal(sent.length, 0);
  panel.opened(project, {error_type: "FileNotFoundError"});
  let confirm;
  panel.confirm = () => new Promise(resolve => {confirm = resolve;});
  const old = panel.initialize();
  panel.opened(project, {error_type: "FileNotFoundError"});
  confirm(true);
  await old;
  assert.equal(sent.length, 0);
  panel.confirm = async () => true;
  await panel.initialize();
  assert.equal(latest().operation, "initialize");
  panel.transportFailed("connection lost");
  assert.equal(panel.inspection, null);
  assert.equal(panel.request, null);
  assert.match(panel.notice, /outcome uncertain/);
  assert.equal(sent.length, 1);
})().catch(error => { console.error(error); process.exitCode = 1; });
''')

    def test_modal_blocks_native_drop_targets(self):
        source = (_ROOT / "app.js").read_text(encoding="utf-8")
        function = extract_function(source, "syncSourceDropTarget")
        result = run_node(function + r'''
const assert = require("node:assert/strict");
const bridge = {setSourceDropTarget() {}};
let bounds;
const sendSourceDropBounds = raw => {bounds = JSON.parse(raw);};
globalThis.kilinSourceOrganizationPanel = {dialog: {open: true}};
syncSourceDropTarget();
assert.deepEqual(bounds, {folders: []});
''')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pending_attachment_preserves_unsent_question(self):
        source = (_ROOT / "app.js").read_text(encoding="utf-8")
        function = extract_function(source, "sendQuestion")
        result = run_node(function + r'''
const assert = require("node:assert/strict");
const answerSettingsSave = {pending: false, uncertain: false};
let unansweredQuestion, unansweredSeed, answeringConversationId;
let draft, seed, opened;
const activeConversationId = "chat";
const setQuestionDraft = text => {draft = text;};
const setQuestionSeed = text => {seed = text;};
const error = {textContent: "", classList: {remove() {}}};
globalThis.kilinSourceOrganizationPanel = {
  pendingAttachments: () => ["manuscript.md"],
  open: section => {opened = section;},
};
sendQuestion({question: "Check this", files: ["sources/manuscript.md"],
  leftOut: ["missing.pdf"], seed: "77"});
assert.equal(draft, "Check this\n\nAttached files:\n- sources/manuscript.md");
assert.equal(seed, "77");
assert.equal(unansweredQuestion, "");
assert.equal(unansweredSeed, "");
assert.equal(answeringConversationId, "");
assert.equal(opened, "pending");
assert.match(error.textContent, /Not added: missing.pdf/);
''')
        self.assertEqual(result.returncode, 0, result.stderr)


    def test_workspace_shortcuts_use_current_accepted_state(self):
        self._run(r'''
const calls = [];
let submenu;
panel.open = (section, path) => {calls.push([section, path]); return true;};
panel.inspection.active_relations = [
  {key: {source: "supplement.md", target: "manuscript.md",
         type: "supplement_to"}, origin: "manual"},
];
const actions = Object.fromEntries(panel.workspaceActions("manuscript.md",
  items => {submenu = Object.fromEntries(items);}));
actions["Set role…"]();
assert(Object.hasOwn(submenu, "background"));
submenu.background();
assert.deepEqual(calls, [["quick", "manuscript.md"]]);
assert.deepEqual(latest().edits, [{kind: "role", path: "manuscript.md",
  role: "background"}]);
assert.equal(latest().operation, "preview");
assert.equal(sent.length, 1);
reply({inspection: accepted, changed: true, preview_id: "role"});
// A menu created before a lifecycle or project change has no authority.
panel.opened(project, fixture.payload);
actions["Set role…"](); submenu.background();
assert.equal(sent.length, 1);
panel.inspection.active_relations = [
  {key: {source: "supplement.md", target: "manuscript.md",
         type: "supplement_to"}, origin: "rule", rule: "example"},
];
const fresh = Object.fromEntries(panel.workspaceActions("manuscript.md",
  items => {submenu = Object.fromEntries(items);}));
fresh["Disconnect from…"]();
assert.match(Object.keys(submenu)[0],
  /Has dependent supplement.md.*automatic/);
Object.values(submenu)[0]();
assert.deepEqual(latest().edits, [{kind: "relation", source: "supplement.md",
  target: "manuscript.md", relation: "supplement_to", action: "unlink"}]);
assert.equal(latest().operation, "preview");
assert.equal(sent.length, 2);
''')

    def test_link_direction_and_association_preserve_exact_paths(self):
        self._run(r'''
selected = ["manuscript.md"];
panel.element("relation").value = "supplement_to";
panel.element("target").value = "supplement.md";
panel.element("direction").value = "incoming";
panel.stageLink();
assert.deepEqual(panel.edits, [{kind: "relation", source: "supplement.md",
  target: "manuscript.md", relation: "supplement_to", action: "link"}]);
panel.element("direction").value = "outgoing";
panel.stageLink();
assert.deepEqual(panel.edits.at(-1), {kind: "relation",
  source: "manuscript.md",
  target: "supplement.md", relation: "supplement_to", action: "link"});
panel.element("direction").value = "incoming";
panel.element("relation").value = "related_to";
panel.stageLink();
assert.deepEqual(panel.edits.at(-1), {kind: "relation",
  source: "manuscript.md",
  target: "supplement.md", relation: "related_to", action: "link"});
for (const path of ["missing.md", "manuscript.md", "../supplement.md"]) {
  panel.element("target").value = path;
  panel.stageLink();
}
assert.equal(panel.edits.length, 3);
assert.equal(sent.length, 0);
''')

    def test_pending_prompt_waits_for_opened_and_is_not_repeated(self):
        self._run(r'''
const prompts = [];
panel.open = (section, path, paths) => {
  prompts.push([section, paths]); return true;
};
panel.promptNewPending();
assert.deepEqual(prompts, []);
busy = true;
panel.lifecycle({project, inspection: accepted,
  new_pending_roles: ["supplement.md"]});
panel.lifecycle({project, inspection: accepted, new_pending_roles: []});
panel.promptNewPending();
assert.deepEqual(prompts, []);
panel.opened(project, fixture.payload);
busy = false;
panel.promptNewPending();
assert.deepEqual(prompts, [["pending", ["supplement.md"]]]);
panel.opened(project, fixture.payload);
panel.promptNewPending();
assert.equal(prompts.length, 1);
// A subsequent inspection can show that a queued path is no longer pending.
panel.lifecycle({project, inspection: accepted,
  new_pending_roles: ["manuscript.md"]});
const after = structuredClone(fixture.payload);
after.inspection.pending_roles = ["supplement.md"];
panel.opened(project, after); panel.promptNewPending();
assert.equal(prompts.length, 1);
// No delayed prompt following a failed physical operation or another project.
panel.lifecycle({project, inspection: accepted,
  new_pending_roles: ["supplement.md"]});
panel.transportFailed("index error");
panel.opened(project, fixture.payload); panel.promptNewPending();
panel.lifecycle({project: "foreign", inspection: accepted,
  new_pending_roles: ["supplement.md"]});
panel.opened(project, fixture.payload); panel.promptNewPending();
assert.equal(prompts.length, 1);
''')

    def test_workspace_decoration_uses_active_dependency_edges_only(self):
        self._run(r'''
function node(path = "") {
  const classes = new Set(), children = [], listeners = new Map();
  return {dataset: {path}, children, listeners, classes,
    classList: {remove: name => classes.delete(name),
      toggle: (name, value) => value ? classes.add(name) : classes.delete(name)
    },
    setAttribute() {},
    addEventListener: (name, callback) => listeners.set(name, callback),
    append(child) {
      children.push(child);
      child.remove = () => children.splice(children.indexOf(child), 1);
    },
    querySelector(selector) {
      return children.find(child => child.className?.split(" ")
        .includes(selector.slice(1)));
    }
  };
}
const parent = node("sources/manuscript.md");
const dependent = node("sources/supplement.md");
const unrelated = node("templates/supplement.md");
globalThis.document = {querySelectorAll: () => [parent, dependent, unrelated],
  createElement: () => node()};
const edges = [
  {key: {source: "supplement.md", target: "manuscript.md",
         type: "supplement_to"}, origin: "manual"},
  {key: {source: "manuscript.md", target: "supplement.md",
         type: "related_to"}, origin: "manual"}
];
panel.inspection.active_relations = edges;
panel.decorateWorkspace();
assert(dependent.classes.has("source-org-dependent"));
assert(!parent.classes.has("source-org-dependent"));
assert.equal(unrelated.children.length, 0);
const chain = dependent.querySelector(".source-org-chain");
assert.match(chain.title, /Depends on manuscript.md/);
assert.match(chain.title, /Associated with manuscript.md/);
assert.equal(chain.type, "button");
panel.decorateWorkspace();
assert.equal(dependent.children.filter(child =>
  child.className === "source-org-chain").length, 1);
panel.inspection.active_relations = [edges[1]];
panel.decorateWorkspace();
assert(!dependent.classes.has("source-org-dependent"));
assert(dependent.querySelector(".source-org-chain"));
panel.inspection.active_relations = [];
panel.decorateWorkspace();
assert.equal(dependent.querySelector(".source-org-chain"), undefined);
''')


    def test_pending_import_preserves_question_with_assigned_attachments(self):
        source = (_ROOT / "app.js").read_text(encoding="utf-8")
        function = extract_function(source, "sendQuestion")
        result = run_node(function + r'''
const assert = require("node:assert/strict");
const answerSettingsSave = {pending: false, uncertain: false};
let unansweredQuestion, unansweredSeed, answeringConversationId;
let draft, seed, opened;
const activeConversationId = "chat";
const setQuestionDraft = text => {draft = text;};
const setQuestionSeed = text => {seed = text;};
const error = {textContent: "", classList: {remove() {}}};
globalThis.kilinSourceOrganizationPanel = {
  pendingAttachments: () => [],
  newPendingPaths: () => ["supplement.md"],
  open: (...args) => {opened = args;},
};
sendQuestion({question: "Check this", files: ["sources/manuscript.md"],
  leftOut: []});
assert.equal(draft, "Check this\n\nAttached files:\n- sources/manuscript.md");
assert.deepEqual(opened, ["pending", "", ["supplement.md"]]);
assert.match(error.textContent, /Newly imported files need source roles/);
''')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_discovery_controls_edit_the_same_declaration_draft(self):
        self._run(r'''
function node() {
  return {children: [], value: "", append(item) {this.children.push(item);},
    replaceChildren() {this.children = [];},
    addEventListener(name, callback) {this[name] = callback;}};
}
const host = node();
fields.set("rule-controls", host);
const original = panel.element("rules").value;
const rule = JSON.parse(original)[0];
assert.equal(rule.mode, "apply");
let defaultChoices;
panel.options = (id, choices) => {defaultChoices = choices;};
globalThis.document = {createElement: node};
panel.renderOrdinarySettings();
assert(defaultChoices.some(([id]) => id === "unassigned"));
let control = host.children[0].children[0];
assert.equal(control.value, "apply");
control.value = "propose"; control.change();
assert.deepEqual(panel.previewFields().organization.automatic_rules,
  [{...rule, mode: "propose"}]);
control = host.children[0].children[0];
control.value = ""; control.change();
assert.deepEqual(panel.previewFields().organization.automatic_rules, []);
control = host.children[0].children[0];
control.value = "apply"; control.change();
assert.equal(panel.previewFields().organization, undefined);
assert.equal(sent.length, 0);
// An invalid advanced draft is reported, not silently replaced.
panel.element("rules").value = "not valid JSON";
panel.renderOrdinarySettings();
assert.equal(panel.element("rules").value, "not valid JSON");
assert.match(host.textContent, /Correct the discovery-rule JSON/);
''')


if __name__ == "__main__":
    unittest.main()
