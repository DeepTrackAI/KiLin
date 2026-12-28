"""Exercise the remembered projects folder in Settings.

The projects folder holds the projects. Run the production page functions
in Node with stubs: the field shows the folder in use, Use default is
offered only when a folder was chosen, a missing folder is explained, a
switch is offered and allowed only on the start screen (read-only from a
project). Automatically named projects delegate name allocation to the core.
Saving and the engine restart are tested on the Qt side.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    extract_function as _function,
    run_node,
)
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"


class TestNewProjectInThePage(PageFixture):

    def test_name_decides_the_folder_of_a_new_project(self) -> None:
        self.page(r"""
assert.equal(asked("requestProjectsFolder").length, 1);
const { profile: values } = E.settings;
send("settings", { ...E.settings,
  installed_backends: { mlx: true, torch: true },
  cached_models: ["chat_mlx", "chat_torch", "embedding_mlx",
    "embedding_torch"].map((name) => values[name]) });
send("projects_folder", { folder: "/projects", standard: "/standard",
  saved: "/projects", missing: false });
assert.equal(at("workspace-path").value, "/projects");
send("projects", { projects: [{ name: "Mine", project: "/projects/Mine",
  type_id: "writing", available: true }] });
kilinReady = true;
const create = (name) => {
  at("project-title").value = name;
  at("project-form").requestSubmit();
  settle();
  const [request] = asked("openProject");
  setBusy(false);
  return request?.[2];
};
// Without a name the core finds a free folder.
assert.deepEqual([create("New"), create("")], ["/projects/New", ""]);
assert.equal(create("Mine"), undefined);
assert.match(text("error"), /named Mine already exists/);
assert.equal(create("a/b"), undefined);
""")

    def test_output_is_copied_to_the_sources_of_the_open_project(self):
        self.page(r"""
send("projects_folder", { folder: "/projects", standard: "/projects",
  saved: "", missing: false });
send("opened", { ...E.opened, project: "/elsewhere/Mine/" });
copyToSources("outputs/a.md");
assert.deepEqual(asked("checkProjectSources"),
  [[JSON.stringify(["/elsewhere/Mine/outputs/a.md"])]]);
""")


class TestProjectsFolderFrontend(unittest.TestCase):
    """Remember the projects folder; Use default goes back."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_unnamed_project_submits_blank_destination(self):
        """Delegate unnamed creation to the core with or without sources."""
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        start = source.index('byId("project-form").addEventListener(')
        submit = source[start:source.index("\n});\n", start) + 5]
        script = r"""
const assert = require("node:assert/strict");
const fields = {
  "project-title": { value: "" },
  "chat-model": { value: "example/chat" },
  "embedding-model": { value: "example/embed" },
  "type-id": { value: "code" },
  "workspace-path": { value: "/projects" },
};
const events = {};
const byId = (id) => id === "project-form" ? {
  addEventListener(type, handler) { events[type] = handler; },
} : fields[id];
const error = { classList: { add() {} } };
const calls = [];
const failures = [];
const bridge = { openProject(...args) { calls.push(args); } };
const activity = { scrollIntoView() {} };
const requestAnimationFrame = (callback) => callback();
const cachedModels = new Set(["example/chat", "example/embed"]);
const modelChoices = [];
const installedBackends = { mlx: true };
const activeBackend = "mlx";
const selectedSources = [];
const checkedFiles = new Map();
const savedProjects = [{ name: "new-project" }];
const profile = {};
const showError = (message) => { failures.push(message); };
const sourceCardProblem = () => null;
const needsNewProjectSetup = () => false;
const compatibleChoices = () => [];
const collectSettings = () => ({});
const setBusy = () => {};
const openModels = () => {};
let busy = false;
"""
        script += _function(source, "projectPath")
        script += submit
        script += r"""
const run = () => events.submit({ preventDefault() {} });
run();
assert.equal(calls.length, 1);
assert.equal(calls[0][2], "");
assert.deepEqual(JSON.parse(calls[0][0]), []);
checkedFiles.set("/external/notes", ["notes.txt"]);
selectedSources.push("/external/notes");
run();
assert.equal(calls.length, 2);
assert.equal(calls[1][2], "");
assert.deepEqual(JSON.parse(calls[1][0]), ["/external/notes"]);
fields["project-title"].value = "new-project";
run();
assert.equal(calls.length, 2);
assert.match(failures.at(-1), /already exists/);
fields["project-title"].value = "custom";
run();
assert.equal(calls[2][2], "/projects/custom");
console.log("unnamed project delegation passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unnamed project delegation passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_folder_is_shown_and_switched_only_on_the_start_screen(self):
        """Show, explain a missing folder, refresh after a switch."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const parts = {};
const byId = (id) => (parts[id] = parts[id] || {
  id, value: "", title: "", textContent: "", disabled: false,
  hidden: new Set(),
  classList: { toggle(name, on) {
    parts[id].hidden[on ? "add" : "delete"](name);
  } },
});
const shown = (id) => !byId(id).hidden.has("hidden");
const calls = [];
const bridge = new Proxy({}, {
  get: (target, name) => (...args) => calls.push(name),
});
const error = {
  textContent: "", hidden: true,
  classList: { remove() { error.hidden = false; } },
};
let busy = false;
let ready = false;
let switchingProjectsFolder = false;
let savedProjects = [];
let projectsFolderInfo = null;
let openProjectPath = "";
const setBusy = (value) => { busy = value; };
const showError = (message) => { error.textContent = message; };
const refreshSavedProject = () => calls.push("refreshSavedProject");
const showSetupConfirmations = () => {};
"""
        for name in (
            "showProjectsFolder",
            "showProjectSettings",
            "projectName",
            "changeProjectsFolder",
            "finishProjectsFolderSwitch",
            "projectPath",
        ):
            script += _function(source, name)
        script += r"""
// The default folder: nothing to go back to.
showProjectsFolder({ folder: "/repo/sandbox", saved: "", missing: false });
assert.equal(byId("workspace-path").value, "/repo/sandbox");
assert.equal(byId("default-workspace").disabled, true);
// Nothing to explain, so no note.
assert.ok(!shown("workspace-note"));
assert.equal(byId("browse-workspace").disabled, false);
assert.deepEqual(calls, []);

// A chosen folder that is not mounted is explained.
showProjectsFolder({
  folder: "/repo/sandbox", saved: "/Cloud/Projects", missing: true,
});
assert.equal(byId("default-workspace").disabled, false);
assert.equal(byId("workspace-note").textContent,
  "/Cloud/Projects is not available, so KíLín uses the default folder.");
assert.ok(shown("workspace-note"));

// A saved folder is displayed normally, including a former location.
calls.length = 0;
showProjectsFolder({
  folder: "/older/workspaces", saved: "/older/workspaces",
  standard: "/repo/sandbox", missing: false,
});
assert.equal(byId("workspace-path").value, "/older/workspaces");
assert.equal(byId("default-workspace").disabled, false);
assert.ok(!shown("workspace-note"));
assert.deepEqual(calls, []);

// Failed changes restore the controls and permit a manual retry.
changeProjectsFolder(true);
assert.deepEqual(calls, ["useDefaultProjectsFolder"]);
assert.equal(busy, true);
finishProjectsFolderSwitch("Could not save folder");
assert.equal(busy, false);
assert.equal(switchingProjectsFolder, false);
assert.equal(error.textContent, "Could not save folder");
calls.length = 0;
// Use default on the start screen: Qt saves and restarts the engine.
changeProjectsFolder(true);
assert.deepEqual(calls, ["useDefaultProjectsFolder"]);
assert.equal(busy, true);
// After the restart the start screen lists that folder's projects.
showProjectsFolder({ folder: "/repo/sandbox", saved: "", missing: false });
assert.equal(busy, false);
assert.deepEqual(calls.slice(1),
  ["requestSettings", "requestReadiness", "refreshSavedProject"]);

// Browse asks Qt for a folder; nothing is busy until one is chosen.
calls.length = 0;
changeProjectsFolder(false);
assert.deepEqual(calls, ["chooseProjectsFolder"]);
assert.equal(busy, false);
assert.equal(switchingProjectsFolder, true);
finishProjectsFolderSwitch();
assert.equal(switchingProjectsFolder, false);
assert.equal(busy, false);

// With a project open the folder is read-only: the buttons stay but are
// disabled, saying where to change it; a switch is refused with a notice.
calls.length = 0;
switchingProjectsFolder = false;
ready = true;
showProjectSettings();
assert.equal(byId("browse-workspace").disabled, true);
assert.equal(byId("default-workspace").disabled, true);
assert.equal(byId("browse-workspace").title,
  "Change it from the start screen.");
changeProjectsFolder(true);
assert.deepEqual(calls, []);
assert.equal(error.hidden, false);
assert.match(error.textContent, /start screen/);
// Only explicitly named projects have their paths built in the page.
byId("workspace-path").value = "/Users/me/Desktop/";
// A name set in Settings goes in the same folder.
assert.equal(projectPath("review"), "/Users/me/Desktop/review");
console.log("projects folder passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("projects folder passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
