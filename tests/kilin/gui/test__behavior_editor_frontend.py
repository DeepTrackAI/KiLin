"""Edit conditional instructions and answer guidance in the page.

The functions of the page run in Node with stand-in elements: what an editor
shows for saved values, which fields can be written in, and what it gives
back.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    PAGE_DOM, extract_function, run_node,
)

_APP = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"
_FUNCTIONS = (
    "settingLabel", "behaviorField", "behaviorGuidance",
    "behaviorConditionalPrompts", "behaviorValues", "refreshBehaviorEditor",
    "behaviorFieldDraft", "behaviorDrafts", "createIntentMemoryEditor",
)
_HARNESS = r"""
const projectBehaviorData = { conditional_prompt_defaults: {
  with_images: "Look at the images.", with_code: "Read the code.",
  with_tables: "Read the tables.", with_maths: "Check the units.",
} };
const saved = { with_images: false, with_code: true, with_tables: "Mine." };
const editorOf = (scope, initial, ...parts) => {
  const editor = new Node("section");
  editor.dataset.behaviorScope = scope;
  editor.dataset.initial = JSON.stringify(initial);
  editor.append(...parts);
  return editor;
};
const field = (editor, path) =>
  editor.querySelector(`[data-behavior-path="${path}"]`);
const asked = [], applySettingsHelp = () => {};
const saveMemoryBehavior = (...values) => asked.push(values.slice(0, 3));
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestBehaviorEditor(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        source = _APP.read_text(encoding="utf-8")
        cls.functions = "".join(
            extract_function(source, name) for name in _FUNCTIONS)

    def _run(self, script: str) -> None:
        result = run_node(PAGE_DOM + self.functions + _HARNESS + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_saved_conditions_are_shown_and_given_back(self) -> None:
        self._run(r"""
const editor = editorOf("global", {}, behaviorConditionalPrompts(
  saved, "global"));
const shown = Object.fromEntries(["images", "code", "tables", "maths"].map(
  (name) => [name, [field(editor, `_conditional_mode.with_${name}`).value,
    field(editor, `_conditional_text.with_${name}`).value,
    field(editor, `_conditional_text.with_${name}`).disabled]]));
assert.deepEqual(shown, {
  images: ["off", "Look at the images.", true],
  code: ["default", "Read the code.", true],
  tables: ["custom", "Mine.", false],
  maths: ["inherit", "Check the units.", true],
});
assert.deepEqual(behaviorValues(editor), { conditional_prompts: saved });
""")

    def test_answer_guidance_has_no_packaged_text(self) -> None:
        self._run(r"""
const panel = behaviorConditionalPrompts({}, "intent", true);
const editor = editorOf("global", {}, panel);
const mode = field(editor, "_conditional_answer_mode.with_code");
assert.deepEqual(mode.children.map((option) => option.value),
  ["inherit", "off", "custom"]);
assert.equal(field(editor, "_conditional_answer_text.with_code").value, "");
mode.value = "custom";
assert.throws(() => behaviorValues(editor), /cannot be empty/);
field(editor, "_conditional_answer_text.with_code").value = " Cite it. ";
assert.deepEqual(behaviorValues(editor),
  { conditional_answer_guidance: { with_code: "Cite it." } });
""")

    def test_text_can_be_written_when_it_counts(self) -> None:
        self._run(r"""
const editor = editorOf("global", {}, behaviorConditionalPrompts(
  saved, "global"));
field(editor, "_conditional_mode.with_code").value = "custom";
field(editor, "_conditional_mode.with_tables").value = "off";
refreshBehaviorEditor(editor);
assert.equal(field(editor, "_conditional_text.with_code").disabled, false);
assert.equal(field(editor, "_conditional_text.with_tables").disabled, true);
""")

    def test_guidance_of_an_intent(self) -> None:
        self._run(r"""
const retrieval = { mode: "none", strategy: "hybrid", max_sources: 3 };
for (const [value, mode, text] of [[null, "inherit", null],
                                   ["Be short.", "override", "Be short."]]) {
  const editor = editorOf("intent", { retrieval }, behaviorGuidance(value));
  assert.equal(field(editor, "_guidance_mode").value, mode);
  assert.equal(field(editor, "answer_guidance").disabled, value === null);
  assert.deepEqual(behaviorValues(editor), {
    answer_guidance: text,
    // Limits of the source-first search are not saved for another one.
    retrieval: { mode: "none", strategy: "hybrid" },
  });
}
const editor = editorOf("intent", { retrieval }, behaviorGuidance(null));
const choice = field(editor, "_guidance_mode");
choice.value = "override";
choice.handlers.change({ target: choice });
assert.equal(field(editor, "answer_guidance").disabled, false);
""")

    def test_source_limits_and_preview_of_the_instructions(self) -> None:
        self._run(r"""
const limits = new Node("div"), preview = new Node("pre");
limits.className = "behavior-source-limits";
preview.className = "behavior-prompt-preview";
const editor = editorOf("intent", {},
  behaviorField("retrieval.mode", "Mode", "search"),
  behaviorField("retrieval.strategy", "Strategy", "source_first"),
  behaviorField("system_prompt", "Instructions", "For this intent."),
  limits, preview);
byId("intent-settings").append(editorOf("global", {},
  behaviorField("system_prompt", "Instructions", "For the project.")));
refreshBehaviorEditor(editor);
assert.equal(limits.classList.contains("hidden"), false);
assert.equal(preview.textContent, "For the project.\n\nFor this intent.");
for (const [path, value] of [["retrieval.strategy", "hybrid"],
                             ["retrieval.mode", "document"]]) {
  const kept = field(editor, path).value;
  field(editor, path).value = value;
  refreshBehaviorEditor(editor);
  assert.equal(limits.classList.contains("hidden"), true, path);
  field(editor, path).value = kept;
}
""")

    def test_draft_has_every_field(self) -> None:
        self._run(r"""
const editor = editorOf("global", {},
  behaviorField("memory.enabled", "On", true, "checkbox"),
  behaviorField("history.recent_turns", "Turns", 3, "number"));
field(editor, "history.recent_turns").value = "not yet";
assert.deepEqual(behaviorFieldDraft(editor), [
  { path: "memory.enabled", value: true },
  { path: "history.recent_turns", value: "not yet" },
]);
""")

    def test_only_changed_editors_are_drafts(self) -> None:
        self._run(r"""
const editors = ["global", "intent"].map((scope) => {
  const editor = editorOf(scope, {}, behaviorField("name", "Name", "Same."));
  editor.className = "behavior-editor";
  editor.dataset.intentId = scope === "intent" ? "search" : "";
  editor.dataset.initialFields = JSON.stringify(behaviorFieldDraft(editor));
  return editor;
});
byId("intent-settings").append(...editors);
assert.equal(behaviorDrafts().size, 0);
field(editors[1], "name").value = "Another.";
assert.deepEqual([...behaviorDrafts()],
  [["intent:search", [{ path: "name", value: "Another." }]]]);
""")

    def test_memory_of_an_intent(self) -> None:
        self._run(r"""
const defaults = { indexing: "automatic", read: true };
const values = { indexing: "never", read: false };
const panel = createIntentMemoryEditor({ id: "search",
  memory: { values, defaults } });
const [save, restore] = panel.all().filter((x) => x.tag === "button");
assert.deepEqual([field(panel, "indexing").value, field(panel, "read").checked,
  restore.disabled], ["never", false, false]);
save.click();
field(panel, "indexing").value = "explicit";
field(panel, "read").checked = true;
save.click(); restore.click();
assert.deepEqual(asked, [["intent_memory", "search", values],
  ["intent_memory", "search", { indexing: "explicit", read: true }],
  ["intent_memory", "search", defaults]]);
const unchanged = createIntentMemoryEditor({ id: "chat",
  memory: { values: defaults, defaults } });
assert.ok(unchanged.all().at(-2).disabled);
""")


if __name__ == "__main__":
    unittest.main()
