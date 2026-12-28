"""Exercise the Settings Tools tab built from each tool's defaults.

Run the production field builders in Node with stub elements, and check
that the tab asks for the open project's tools when shown. Rendering is
covered only by manual checks.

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


class TestToolSettingsInThePage(PageFixture):

    def test_changes_are_saved_and_defaults_come_back(self) -> None:
        self.page(r"""
const { tools } = E.tool_settings, { name, type_settings } = tools[0];
const saved = () => asked("saveToolSettings")
  .map(([tool, values]) => [tool, JSON.parse(values)]);
const restore = () => at(`[data-tool="${name}"] .restore-defaults`);
send("opened", E.opened);
click("open-models");
assert.deepEqual(asked("requestToolSettings"), []);
click('.settings-tab[data-tab="tools"]');
assert.equal(asked("requestToolSettings").length, 1);
send("tool_settings", E.tool_settings);
assert.ok(restore().disabled);
// A change is saved without a button.
enter(`[data-tool="${name}"] [data-key="max_model_calls"]`, "7");
const settings = { ...type_settings, max_model_calls: 7 };
assert.deepEqual(saved(), [[name, settings]]);
send("tool_settings", { ...E.tool_settings, tool: name, saved: true,
  tools: [{ ...tools[0], settings }, ...tools.slice(1)] });
click(restore());
assert.deepEqual(saved(), [[name, type_settings]]);
""")


class TestToolSettingsFrontend(unittest.TestCase):
    """List the project's tools; edit their settings by value type."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_fields_follow_each_values_type_and_read_back(self):
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
function element(tag) {
  return {
    tag, children: [], dataset: {}, className: "", type: "", value: "",
    checked: false,
    append(...items) { this.children.push(...items); },
    querySelectorAll() {
      const found = [];
      const walk = (node) => {
        for (const child of node.children || []) {
          if (child.tag === "input") found.push(child);
          walk(child);
        }
      };
      walk(this);
      return found;
    },
  };
}
const document = { createElement: (tag) => element(tag) };
"""
        for name in ("settingLabel", "toolSettingField", "toolSettingValues"):
            script += _function(source, name)
        script += r"""
assert.equal(settingLabel("max_model_calls"), "Max model calls");
const fields = element("div");
const settings = {
  part_tokens: 6000, share: 0.5, verify: true,
  confirmation: "when_large", categories: ["yes", "no"],
};
for (const [key, value] of Object.entries(settings)) {
  fields.append(toolSettingField(key, value));
}
const inputs = fields.querySelectorAll();
assert.deepEqual(
  inputs.map((input) => input.type),
  ["number", "number", "checkbox", "text", "text"],
);
assert.equal(inputs[0].step, "1");
assert.equal(inputs[1].step, "any");
assert.equal(inputs[4].value, "yes, no");
// Unchanged fields read back as the same values and types.
assert.deepEqual(toolSettingValues(fields), settings);
inputs[0].value = "8000";
inputs[2].checked = false;
inputs[4].value = "yes,  maybe , ";
assert.deepEqual(toolSettingValues(fields), {
  ...settings, part_tokens: 8000, verify: false, categories: ["yes", "maybe"],
});
console.log("tool fields passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("tool fields passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
