"""Exercise the project's name, Delete project and saving in Settings.

The General tab of the Project region shows the open project's name,
which can be changed in place, and Delete project, which closes the
project and moves it to the deleted folder after a confirmation. On the
start screen the name is kept for the next new project. With a project
open, every other change is saved as soon as it is made: Indexing values
(which rebuild the index), answer numbers, models and search depth. A
refused or cancelled change is put back. Run the production page
functions in Node with stubs. Moving the folder and rebuilding are tested
in the core and the engine.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    extract_function,
    run_node,
)
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"


class TestProjectSettingsInThePage(PageFixture):

    def test_name_and_deletion_of_the_open_project(self) -> None:
        self.page(r"""
send("opened", { ...E.opened, project: "/projects/Mine" });
click("open-models");
// Settings begin with what belongs to the project as a whole.
assert.ok(shown("project-title") && shown("delete-project"));
assert.equal(at("project-title").value, "Mine");
enter("project-title", "Other");
assert.deepEqual(asked("renameProject"), [["Other"]]);
send("opened", { ...E.opened, project: "/projects/Other" });
assert.equal(at("project-title").value, "Other");
click("delete-project");
await answer("cancel");
assert.deepEqual(asked("deleteProject"), []);
click("delete-project");
await answer("confirm");
// It is closed first: an open project cannot be deleted.
const names = calls.map(([name]) => name);
assert.ok(names.indexOf("closeProject") < names.indexOf("deleteProject"));
assert.deepEqual(asked("deleteProject"), [["/projects/Other"]]);
assert.ok(shown("setup") && !shown("models-panel"));
""")

    def test_settings_of_the_index_are_applied_after_a_question(self):
        self.page(r"""
send("opened", E.opened);
click("open-models");
click('.settings-tab[data-tab="indexing"]');
const field = at("target-tokens");
field.focus();
enter(field, "350");
await wait();
// The arrows of the field change it too, so it is saved on Enter.
assert.equal(at("kilin-ask").open, false);
press(field, "Enter");
await wait();
assert.match(text("kilin-ask-message"), /index is rebuilt/);
await answer("confirm");
assert.deepEqual(asked("applyIndexingSettings"), [['{"target_tokens":350}']]);
assert.ok(busy);
send("indexing_applied",
  { profile: { ...E.opened.profile, target_tokens: 350 } });
assert.match(text("model-download-status"), /^Saved in profile\.ini/);
assert.deepEqual([field.value, busy], ["350", false]);
field.value = "400";
click("close-models");
await wait();
assert.equal(at("kilin-ask").open, false);
""")

    def test_settings_show_the_values_of_the_open_project(self) -> None:
        """Neither edits on the start screen nor an older message stay."""

        self.page(r"""
send("settings", E.settings);
click("open-models");
click('.settings-tab[data-tab="indexing"]');
enter("target-tokens", "123");
at("backend").value = "torch";
at("model-download-status").textContent = "Kept for the new project.";
const { target_tokens, backend } = E.opened.profile;
send("opened", E.opened);
assert.deepEqual([Number(at("target-tokens").value), at("backend").value],
  [target_tokens, backend]);
at("target-tokens").value = "456";
click("close-models");
click("open-models");
assert.equal(Number(at("target-tokens").value), target_tokens);
assert.equal(text("model-download-status"), "");
at("model-download-status").textContent = "Saved.";
click('.settings-tab[data-tab="models"]');
assert.equal(text("model-download-status"), "");
""")

    def test_every_change_of_the_models_is_saved_at_once(self) -> None:
        self.page(r"""
const { profile } = E.settings;
send("settings", E.settings);
send("settings", { ...E.settings, cached_models: [profile.embedding_mlx,
  profile.embedding_torch, ...currentLevels().map(({ model }) => model)] });
send("opened", E.opened);
click("open-models");
const field = (key) => at(`[data-focus-key="${key}"]`);
const sent = async (act) => {
  act();
  await wait();
  const [[settings]] = asked("applyModelSettings");
  setBusy(false);
  return JSON.parse(settings);
};
const type = (key, value) => () => {
  field(key).focus();
  enter(field(key), value);
  press(field(key), "Enter");
};
const pick = (key) => () => enter(field(key),
  field(key).options.at(-1).value);
let settings = await sent(type("name-0", "Quick"));
assert.equal(settings.effort_levels[0].name, "Quick");
settings = await sent(type("depth-0", "3"));
assert.equal(settings.search_depth[0], 3);
const { model } = settings.effort_levels[1];
settings = await sent(pick("model-1"));
assert.notEqual(settings.effort_levels[1].model, model);
const router = settings.router_model;
settings = await sent(pick("router"));
assert.notEqual(settings.router_model, router);
// The defaults are put back in the same way.
settings = await sent(() => click(
  at('[aria-label="Restore default effort levels"]')));
assert.deepEqual(settings.effort_levels, currentLevels());
""")


class TestProjectSettingsFrontend(unittest.TestCase):
    """Name, rename or delete the project from the Project region."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_rename_and_delete_the_open_project(self):
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const parts = {};
const byId = (id) => (parts[id] = parts[id] || {
  id, value: "", textContent: "", classes: new Set(),
  classList: { toggle(name, on) {
    parts[id].classes[on ? "add" : "delete"](name);
  } },
});
const calls = [];
const bridge = new Proxy({}, {
  get: (target, name) => (...args) => calls.push([name, ...args]),
});
let busy = false;
let ready = false;
let openProjectPath = "";
let projectsFolderInfo = null;
let answer = false;
const setBusy = (value) => { busy = value; };
const askKilin = async () => answer;
const hideModels = () => calls.push(["hideModels"]);
const showSetupConfirmations = () => {};
const returnToLaunch = () => {
  calls.push(["returnToLaunch"]);
  ready = false;
  openProjectPath = "";
};
"""
        for name in (
            "showProjectSettings",
            "projectName",
            "renameProjectFromSettings",
        ):
            script += extract_function(source, name)
        script += "async " + extract_function(source, "deleteOpenProject")
        script += r"""
(async () => {
  // Start screen: no project to delete; a typed name is kept for the
  // next new project, not sent as a rename.
  showProjectSettings();
  assert.ok(byId("delete-project").classes.has("hidden"));
  byId("project-title").value = "review";
  renameProjectFromSettings();
  showProjectSettings();
  assert.equal(byId("project-title").value, "review");
  assert.deepEqual(calls, []);

  // An open project shows its folder's name.
  ready = true;
  openProjectPath = "/Users/me/KiLin/papers/";
  showProjectSettings();
  assert.ok(!byId("delete-project").classes.has("hidden"));
  assert.equal(byId("project-title").value, "papers");

  // An empty or unchanged name is put back and nothing is sent.
  for (const value of ["  ", "papers"]) {
    byId("project-title").value = value;
    renameProjectFromSettings();
    assert.equal(byId("project-title").value, "papers");
  }
  assert.deepEqual(calls, []);
  // A new name renames the project.
  byId("project-title").value = " review ";
  renameProjectFromSettings();
  assert.equal(busy, true);
  assert.deepEqual(calls, [["renameProject", "review"]]);
  busy = false;

  // Cancel keeps the project.
  calls.length = 0;
  await deleteOpenProject();
  assert.deepEqual(calls, []);
  // Delete closes it first, then asks to move that folder.
  answer = true;
  await deleteOpenProject();
  assert.deepEqual(calls, [
    ["hideModels"], ["returnToLaunch"],
    ["deleteProject", "/Users/me/KiLin/papers/"],
  ]);
  console.log("project settings passed");
})().catch((error) => { console.error(error); process.exit(1); });
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("project settings passed", result.stdout)


    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_indexing_edits_rebuild_the_open_project(self):
        """Only an open project's changed values are sent, once valid."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const fields = {};
const byId = (id) => (fields[id] = fields[id] || { value: "" });
let ready = false;
let profile = {
  extensions: [".md", ".txt", ".html"], max_file_bytes: 1000,
  target_tokens: 300, max_tokens: 400, overlap_tokens: 40,
};
const supportedExtensions = new Set([".md", ".txt"]);
const fill = () => {
  byId("extensions").value = ".html";
  byId("max-file-bytes").value = "1000";
  byId("target-tokens").value = "300";
  byId("max-tokens").value = "400";
  byId("overlap-tokens").value = "40";
};
"""
        script += r"""
const calls = [];
const bridge = {
  applyIndexingSettings: (json) => calls.push(JSON.parse(json)),
};
let busy = false;
let applyingIndexing = false;
const showIndexingCapabilities = () => {};
const showMemoryPolicy = () => {};
const setBusy = (value) => { busy = value; };
let answer = true;
const asked = [];
const askKilin = async (title) => { asked.push(title); return answer; };
"""
        for name in (
            "fileTypes",
            "indexingEdits",
            "indexingProblem",
            "showIndexingFields",
            "keepNewProjectValue",
        ):
            script += extract_function(source, name)
        script += "async " + extract_function(source, "saveIndexingEdits")
        script += r"""
(async () => {
fill();
// Nothing to rebuild on the start screen: the values are for new projects.
byId("target-tokens").value = "350";
assert.equal(indexingEdits(), null);
// But a value Prepare project would refuse is refused at once.
const overlap = byId("overlap-tokens");
overlap.dataset = { before: "40" };
overlap.value = "500";
await saveIndexingEdits({ target: overlap });
assert.equal(overlap.value, "40");
assert.match(byId("model-download-status").textContent, /Overlap/);
assert.deepEqual(calls, []);
assert.deepEqual(asked, []);
byId("target-tokens").value = "300";
// An open project: unchanged values send nothing.
ready = true;
fill();
assert.equal(indexingEdits(), null);
// Only the changed values are sent; the field lists the extra types.
byId("target-tokens").value = "350";
byId("extensions").value = ".html, .css";
assert.deepEqual(indexingEdits(), {
  extensions: [".md", ".txt", ".html", ".css"], target_tokens: 350,
});
assert.equal(indexingProblem(), "");
// Cancelling the rebuild puts the value back.
answer = false;
await saveIndexingEdits();
assert.deepEqual(asked, ["Rebuild the index?"]);
assert.deepEqual(calls, []);
assert.equal(byId("target-tokens").value, 300);
// Agreeing saves the entered values and rebuilds.
answer = true;
byId("target-tokens").value = "350";
byId("extensions").value = ".html, .css";
await saveIndexingEdits();
assert.equal(busy, true);
assert.match(byId("model-download-status").textContent, /Applying/);
assert.doesNotMatch(byId("model-download-status").textContent, /Saved/);
assert.deepEqual(calls, [{
  extensions: [".md", ".txt", ".html", ".css"], target_tokens: 350,
}]);
// A refused value is put back without asking.
busy = false;
calls.length = 0;
asked.length = 0;
fill();
byId("overlap-tokens").value = "350";
assert.match(indexingProblem(), /Overlap/);
await saveIndexingEdits();
assert.deepEqual(calls, []);
assert.deepEqual(asked, []);
assert.equal(byId("overlap-tokens").value, 40);
assert.match(byId("model-download-status").textContent, /Overlap/);
console.log("indexing edits passed");
})().catch((error) => { console.error(error); process.exit(1); });
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("indexing edits passed", result.stdout)


    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_answer_numbers_are_saved_when_entered(self):
        """Temperature and the token limit save at once; bad ones revert."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const fields = {};
const byId = (id) => (fields[id] = fields[id] || {
  value: "", classList: { toggle: () => {} },
});
const calls = [];
const bridge = {
  saveAnswerSettings: (json) => calls.push(JSON.parse(json)),
};
let ready = true;
let busy = false;
let openProjectPath = "/saved/project";
let savedAnswerNumbers = { temperature: 0, max_new_tokens: null,
  nonthinking_temperature: 0.2, thinking_temperature: 0, seed: "11" };
let savedAnswerThinking = true;
const answerSettingsSave = {
  nextId: 0, pending: null, queued: null, uncertain: false,
};
const updateSendButton = () => {};
const renderEffortPicker = () => {};
const error = { textContent: "", classList: { remove: () => {} } };
"""
        for name in (
            "keepNewProjectValue", "confirmedAnswerSettings",
            "sameAnswerSettings", "seedProblem", "displayAnswerSettings",
            "queueAnswerSettings", "matchesAnswerSettingsSave",
            "confirmAnswerSettings", "answerSettingsSaved",
            "saveAnswerNumbers",
        ):
            script += extract_function(source, name)
        script += r"""
byId("temperature").value = "0.7";
byId("max-new-tokens").value = "";
byId("project-seed").value = "11";
byId("thinking").checked = true;
saveAnswerNumbers();
assert.deepEqual(calls, [{
  request_id: 1, project: "/saved/project",
  settings: { temperature: 0.7, thinking: true, max_new_tokens: null,
    nonthinking_temperature: 0.2, thinking_temperature: 0.7, seed: "11" },
}]);
assert.equal(savedAnswerNumbers.temperature, 0);
answerSettingsSaved({
  request_id: 1, project: "/saved/project", temperature: 0.7,
  nonthinking_temperature: 0.2, thinking_temperature: 0.7,
  max_new_tokens: null, thinking: true, seed: "11",
});
assert.equal(savedAnswerNumbers.temperature, 0.7);
// A refused value is put back to the saved one.
byId("temperature").value = "-1";
saveAnswerNumbers();
assert.equal(calls.length, 1);
assert.equal(byId("temperature").value, 0.7);
// On the start screen they wait for the new project: checked at once,
// but nothing is sent.
ready = false;
const field = byId("temperature");
field.dataset = { before: "0.7" };
field.value = "0.2";
saveAnswerNumbers({ target: field });
assert.equal(calls.length, 1);
assert.equal(
  byId("model-download-status").textContent, "Kept for the new project."
);
// A refused start-screen value is put back, as Prepare project would.
field.value = "-3";
saveAnswerNumbers({ target: field });
assert.equal(field.value, "0.7");
assert.match(byId("model-download-status").textContent, /temperature/);
assert.equal(calls.length, 1);
console.log("answer numbers passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("answer numbers passed", result.stdout)


    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_model_changes_save_when_made(self):
        """Saved as made; refused ones go back; Close only closes."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const fields = {};
const byId = (id) => (fields[id] = fields[id] || { value: "" });
let busy = false;
let ready = true;
let pending = true;
let sent = true;
let applyingModels = false;
let closeAfterModelsApply = false;
let folderConfirmed = true;
let termsAccepted = true;
const calls = [];
const modelEditsPending = () => pending;
const applyModelEdits = async () => {
  calls.push("apply");
  byId("model-download-status").textContent = sent ? "" : "Refused.";
  return sent;
};
const DEFAULT_LEVEL = 2;
let draftLevels = [];
let draftDepth = [];
let draftRouter = "";
const levels = [1, 2, 3].map((n) => ({ name: `L${n}`, model: `m${n}` }));
const cloneLevels = (items) => items.map((item) => ({ ...item }));
const currentLevels = () => levels;
const currentDepth = () => [5, 8, 10, 15, 20];
const currentRouter = () => "router";
let modelsBaseline = { embedding_model: "embed", query_format: "qwen3" };
const renderModelsPanel = () => calls.push("render");
const hideModels = () => calls.push("hide");
const document = { activeElement: null };
let activeBackend = "mlx";
let savedLevels = {};
let savedRouters = {};
let savedDepth = null;
const levelProblem = (items) => (items.some((item) => !item.name.trim())
  ? "Give effort level 1 a name." : "");
const saveModelFields = () => calls.push("fields");
const currentModelSettings = () => ({ depth: savedDepth });
const refreshRestoreButtons = () => {};
// KíLín setup is done, so Settings can close.
const setupLocked = () => false;
"""
        for name in (
            "showSavedModels", "closeModels", "keepNewProjectModels"
        ):
            script += extract_function(source, name)
        script += "async " + extract_function(source, "saveModelEdits")
        script += r"""
(async () => {
// A change that is sent stays as entered.
draftDepth = [5, 9, 10, 15, 20];
await saveModelEdits();
assert.deepEqual(calls, ["apply"]);
assert.deepEqual(draftDepth, [5, 9, 10, 15, 20]);
// A refused or cancelled one puts the saved values back, keeping why.
calls.length = 0;
sent = false;
byId("embedding-model").value = "other";
await saveModelEdits();
assert.deepEqual(calls, ["apply", "render"]);
assert.deepEqual(draftDepth, [5, 8, 10, 15, 20]);
assert.equal(byId("embedding-model").value, "embed");
assert.equal(byId("chat-model").value, "m3");
assert.equal(byId("model-download-status").textContent, "Refused.");
// Start screen: kept on the page for the new project; nothing is sent
// to the engine, so no preferences are written.
calls.length = 0;
ready = false;
draftLevels = cloneLevels(levels);
draftLevels[0].name = "Quick";
draftDepth = [2, 3, 4, 5, 6];
draftRouter = "small";
await saveModelEdits();
assert.deepEqual(calls, ["fields"]);
assert.equal(savedLevels.mlx[0].name, "Quick");
assert.equal(savedRouters.mlx, "small");
assert.deepEqual(savedDepth, [2, 3, 4, 5, 6]);
assert.equal(
  byId("model-download-status").textContent, "Kept for the new project."
);
// An empty level name is refused there too, and the values go back.
calls.length = 0;
draftLevels[0].name = " ";
await saveModelEdits();
assert.deepEqual(calls, ["render"]);
assert.match(byId("model-download-status").textContent, /name/);
ready = true;
// Close never applies; a save still running closes Settings afterwards.
calls.length = 0;
closeModels();
assert.deepEqual(calls, ["hide"]);
calls.length = 0;
applyingModels = true;
closeModels();
assert.deepEqual(calls, []);
assert.equal(closeAfterModelsApply, true);
console.log("model saves passed");
})().catch((error) => { console.error(error); process.exit(1); });
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("model saves passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
