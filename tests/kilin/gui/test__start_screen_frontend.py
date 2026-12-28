"""Exercise the start screen: answer settings, thinking, and project lists.

Run the production page functions in Node with stubs: a new project is
created with the Answers settings chosen on the start screen, and a later
settings event does not reset them. Check that the home page and the left
panel show five projects and scroll for the rest. Rendering is covered only
by the Qt/WebEngine smoke test and manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import re
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    extract_function as _function,
    run_node,
)
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"


def _rule(styles: str, selector: str) -> str:
    """Return the declarations of one single-line CSS rule."""

    start = styles.index(f"\n{selector} {{") + 1
    return styles[start : styles.index("}", start)]


class TestStartScreenInThePage(PageFixture):

    def test_answer_settings_go_to_the_new_project_only(self) -> None:
        self.page(r"""
send("settings", E.settings);
const { profile } = E.settings, sent = () => {
  const { temperature, thinking_temperature } = collectSettings();
  return [temperature, thinking_temperature];
};
const defaults = [profile.temperature, profile.thinking_temperature];
assert.deepEqual(sent(), defaults);
enter("temperature", "0.7");
// Another project type sends its settings, but this one was chosen.
send("settings", E.settings);
assert.equal(at("temperature").value, "0.7");
assert.deepEqual(sent(), [0.7, profile.thinking_temperature]);
send("opened", E.opened);
click("home-logo");
click("leave-project-confirm");
send("settings", E.settings);
assert.deepEqual(sent(), defaults);
""")

    def test_no_source_can_be_edited_yet(self) -> None:
        self.page(r"""
const organization = globalThis.kilinSourceOrganizationPanel;
assert.equal(organization.canEditRole("a.md"), false);
assert.equal(organization.workspaceSource("sources/a.md"), null);
""")

    def test_models_tell_whether_thinking_can_be_switched(self) -> None:
        """For answers and intents, not for the embeddings."""

        self.page(r"""
send("settings", E.settings);
const { model } = currentLevels()[DEFAULT_LEVEL];
send("settings", { ...E.settings, cached_models: [model],
  thinking_switches: { [model]: true, [currentRouter()]: false } });
click("open-models");
const options = (key) => at(`[data-focus-key="${key}"]`).options.map(
  (option) => text(option).replace(/^\S+ ?/, ""));
const missing = "· no template switch detected (not downloaded)";
assert.ok(options("model-2").includes("· thinking switch detected"));
assert.ok(options("router").includes(missing));
assert.ok(options("embedding").every((words) => !words.includes("switch")));
""")

    def test_saved_projects_stand_in_the_list_that_scrolls(self) -> None:
        self.page(r"""
send("projects", { projects: [1, 2, 3, 4, 5, 6].map((number) => ({
  name: `Project ${number}`, project: `/projects/${number}`,
  type_id: "writing", available: true })) });
const [list] = at("saved-projects").querySelectorAll(".saved-project-list");
assert.equal(list.querySelectorAll("button").length, 6);
""")


class TestStartScreenFrontend(unittest.TestCase):
    """Keep the user's start-screen choices; keep the lists short."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_answer_settings_sent_for_a_new_project(self):
        """Thinking always; temperature and token limit when valid."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const fields = {
  thinking: { checked: false },
  temperature: { value: "0.3" },
  "max-new-tokens": { value: "" },
  "project-seed": { value: "" },
};
const byId = (id) => fields[id];
const savedAnswerNumbers = {nonthinking_temperature: 0.2,
  thinking_temperature: 1.0};
"""
        script += _function(source, "seedProblem")
        script += _function(source, "newProjectAnswerSettings")
        script += r"""
assert.deepEqual(newProjectAnswerSettings(),
  { thinking: false, temperature: 0.3, thinking_temperature: 1.0,
    max_new_tokens: "none" });
fields.thinking.checked = true;
fields["max-new-tokens"].value = "512";
// A seed stays text: this one has more digits than a number can hold.
fields["project-seed"].value = "9223372036854775807";
assert.deepEqual(newProjectAnswerSettings(),
  { thinking: true, temperature: 0.2, thinking_temperature: 0.3,
    max_new_tokens: 512, seed: "9223372036854775807" });
// Invalid values are left out, so the project keeps its defaults.
fields.temperature.value = "warm";
fields["max-new-tokens"].value = "-3";
fields["project-seed"].value = "12.5";
assert.deepEqual(newProjectAnswerSettings(), { thinking: true,
  temperature: 0.2, thinking_temperature: 1.0 });
console.log("answer settings passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("answer settings passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_model_template_switch_marks(self):
        """Describe template evidence without claiming reasoning ability."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
let busy = false;
const cachedModels = new Set(["Qwen/Qwen3-8B-MLX-4bit"]);
// Only what the engine verified from the templates; never the name.
const thinkingSwitches = {
  "Qwen/Qwen3-8B-MLX-4bit": true, "Qwen/Qwen3-1.7B-MLX-4bit": false,
};
const element = () => ({
  children: [], setAttribute() {},
  append(...items) { this.children.push(...items); },
});
var document = { createElement: element };
"""
        for name in ("modelHasThinkingSwitch", "thinkingMark", "modelSelect"):
            script += _function(source, name)
        script += r"""
assert.equal(modelHasThinkingSwitch("Qwen/Qwen3-8B-MLX-4bit"), true);
// A Qwen3 name alone is not enough: its template must switch thinking.
assert.equal(modelHasThinkingSwitch("Qwen/Qwen3-1.7B-MLX-4bit"), false);
assert.equal(modelHasThinkingSwitch("other/unknown"), false);
assert.equal(thinkingMark("other/unknown"), "");
const ids = [
  "Qwen/Qwen3-8B-MLX-4bit", "Qwen/Qwen3-1.7B-MLX-4bit",
  "Qwen/Qwen3-4B-Instruct-2507",
];
const texts = (select) => select.children.map((option) => option.textContent);
// Changed template, unchanged template, and unknown (no mark).
assert.deepEqual(texts(modelSelect(ids, ids[0], "Level", true)), [
  "Qwen/Qwen3-8B-MLX-4bit · thinking switch detected",
  "Qwen/Qwen3-1.7B-MLX-4bit · no template switch detected (not downloaded)",
  "Qwen/Qwen3-4B-Instruct-2507 (not downloaded)",
]);
// Without the flag (embedding) nothing is marked.
assert.deepEqual(texts(modelSelect(ids, ids[0], "Embedding model")), [
  "Qwen/Qwen3-8B-MLX-4bit",
  "Qwen/Qwen3-1.7B-MLX-4bit (not downloaded)",
  "Qwen/Qwen3-4B-Instruct-2507 (not downloaded)",
]);
console.log("thinking models passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("thinking models passed", result.stdout)

    def test_project_lists_show_five_then_scroll(self):
        """Home page and left panel: five rows high, then a scrollbar."""

        styles = (_WEB / "styles.css").read_text(encoding="utf-8")
        for selector, row in (
            (".project-list", 34),
            (".saved-project-list", 26),
        ):
            rule = _rule(styles, selector)
            self.assertIn(f"max-height: calc(5 * {row}px + 4 * 3px)", rule)
            self.assertIn("overflow-y: auto", rule)
        # The rows really are that tall, so exactly five fit.
        self.assertRegex(
            styles,
            re.compile(r"\.project-item \{[^}]*min-height: 34px"),
        )
        self.assertRegex(
            styles,
            re.compile(
                r"\.saved-project-group button \{[^}]*min-height: 26px"
            ),
        )

    def test_short_window_never_overlaps_the_sidebar_lists(self):
        """Projects shrink and scroll; they never spill under Conversations.

        Regression: the projects section could shrink while its list kept
        five rows, so rows were drawn under the Conversations header.
        """

        styles = (_WEB / "styles.css").read_text(encoding="utf-8")
        projects = _rule(styles, ".project-list")
        self.assertIn("flex: 0 1 auto", projects)
        self.assertIn("min-height: 0", projects)
        self.assertIn(
            "min-height: calc(42px + 34px)",
            _rule(
                styles,
                '.sidebar-section[data-section="projects"]:not(.collapsed)',
            ),
        )
        self.assertIn(
            "flex: 1 1 0",
            _rule(styles, '.sidebar-section[data-section="conversations"]'),
        )
        self.assertIn("flex: none", _rule(styles, ".sidebar-logo"))


if __name__ == "__main__":
    unittest.main()
