"""Tell chat and embedding models apart, and choose their defaults.

The functions of the page run in Node with stand-in elements.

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
    "modelRole", "roleModelIds", "compatibleChoices", "backendChoices",
    "currentLevels", "defaultEmbeddingModel", "hasModelChanges",
    "modelGenerationContext", "downloadModelOnly", "downloadNotice",
    "setEffortLevel",
)
_HARNESS = r"""
let activeBackend = "mlx", busy = false, ready = true, downloadingModel = "";
let openProjectPath = "/p", selectedModelLevel = 1, selectedDepthStep = 2;
let cachedModels = new Set(["b/Chat", "a/chat", "a/embed-small", "c/other"]);
const modelRoles = { "b/Chat": "chat", "a/chat": "chat", "c/other": "other" };
const choice = (model_id, role, backend) => ({ model_id, role, backend });
const modelChoices = [choice("p/chat-mlx", "chat", "mlx"),
  choice("p/chat-torch", "chat", "torch"),
  choice("p/vectors", "embedding", "mlx")];
const levels = (...ids) => ids.map((model, i) => ({ name: `L${i}`, model }));
const defaultLevels = { mlx: levels("d/one", "d/two"), torch: levels("d/t") };
const savedLevels = { mlx: levels("a/chat", "b/Chat") };
const defaultDepth = [5, 8], defaultRouters = { mlx: "d/router" };
const defaultEmbeddings = { mlx: "p/vectors" };
const savedLLMOverrides = { "o/tuned": { torch: {} } };
let draftLevels = levels("d/one", "d/two"), draftDepth = [5, 8];
let draftRouter = "d/router", profile = { chat_mlx: "s/chat" };
const answerSettings = { thinking: true, nonthinking_temperature: 0.2,
  thinking_temperature: 0.9 };
const answerSettingsSave = {};
const confirmedAnswerSettings = () => answerSettings;
const calls = [], bridge = { downloadModel: (id) => calls.push(id) };
const setBusy = (on, message) => { busy = on; calls.push(message); };
const renderEffortPicker = () => calls.push("picker");
const applyModelEdits = (restore, id) => calls.push([restore, id]);
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestModelChoices(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        source = _APP.read_text(encoding="utf-8")
        cls.functions = "".join(
            extract_function(source, name) for name in _FUNCTIONS)

    def _run(self, script: str) -> None:
        result = run_node(PAGE_DOM + _HARNESS + self.functions + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_role_from_the_core_the_catalog_or_the_name(self) -> None:
        self._run(r"""
assert.deepEqual(["c/other", "p/vectors", "x/My-Embedding", "x/unknown"].map(
  modelRole), ["other", "embedding", "embedding", "other"]);
""")

    def test_cached_models_of_a_role(self) -> None:
        self._run(r"""
assert.deepEqual(roleModelIds("chat", ""), ["a/chat", "b/Chat"]);
assert.deepEqual(roleModelIds("embedding", ""), ["a/embed-small"]);
// The chosen model is offered although it is not downloaded.
assert.deepEqual(roleModelIds("chat", "z/gone"),
  ["a/chat", "b/Chat", "z/gone"]);
""")

    def test_drafts_are_compared_with_the_defaults(self) -> None:
        self._run(r"""
byId("embedding-model").value = "p/vectors";
byId("query-format").value = "qwen3";
const changed = () => ["chat", "depth", "router", "embedding"].filter(
  hasModelChanges);
assert.deepEqual(changed(), []);
draftLevels[1].model = "x/other";
assert.deepEqual(changed(), ["chat"]);
draftDepth = [5, 9];
assert.deepEqual(changed(), ["chat", "depth"]);
draftRouter = "";
assert.deepEqual(changed(), ["chat", "depth", "router"]);
draftLevels[1].model = "d/two"; draftDepth = [5, 8];
byId("query-format").value = "plain";
assert.deepEqual(changed(), ["router", "embedding"]);
""")

    def test_models_that_can_be_configured(self) -> None:
        self._run(r"""
savedLevels.mlx[1].model = "s/lagom";
const context = modelGenerationContext();
assert.deepEqual(context.models, {
  mlx: ["a/chat", "b/Chat", "p/chat-mlx", "s/chat", "s/lagom"],
  torch: ["a/chat", "b/Chat", "d/t", "o/tuned", "p/chat-torch"],
});
assert.deepEqual([context.project, context.model_id, context.thinking,
  context.temperatures, context.available, context.block_unrequested_cjk],
  ["/p", "s/lagom", true, [0.2, 0.9], true, true]);
// What waits to be saved counts already. Nothing is certain after an error.
answerSettingsSave.queued = { ...answerSettings, thinking: false };
answerSettingsSave.uncertain = true;
ready = false; activeBackend = "torch";
byId("chat-model").value = "t/chosen";
const other = modelGenerationContext();
assert.deepEqual([other.project, other.model_id, other.thinking,
  other.available], ["", "t/chosen", false, false]);
assert.ok(other.models.torch.includes("t/chosen"));
""")

    def test_download_on_the_start_screen_saves_nothing(self) -> None:
        self._run(r"""
downloadModelOnly("a/model");
downloadModelOnly("b/model");
assert.equal(downloadingModel, "a/model");
assert.deepEqual(calls, ["Downloading a/model…", "a/model"]);
""")

    def test_button_for_a_model_that_is_not_here(self) -> None:
        self._run(r"""
// Nothing to download: no model, one that is here, and a folder.
assert.deepEqual(["", "a/chat", "/models/mine", "./mine"].map(
  (id) => downloadNotice(id, true)), [null, null, null, null]);
assert.deepEqual(downloadNotice("x/new", true).children.map(
  (x) => x.textContent), ["Not downloaded", "Download"]);
const button = (id, installed) => downloadNotice(id, installed).children[1];
assert.deepEqual([button("x/new", true).disabled,
  button("x/new", false).disabled], [false, true]);
button("x/new", true).click();
// Without a project nothing is saved.
ready = false;
button("y/new", true).click();
assert.deepEqual(calls, [[false, "x/new"], "Downloading y/new…", "y/new"]);
assert.ok(button("z/new", true).disabled);
""")

    def test_level_and_depth_stay_in_their_range(self) -> None:
        self._run(r"""
setEffortLevel("model", "4"); setEffortLevel("depth", -1);
assert.deepEqual([selectedModelLevel, selectedDepthStep], [4, 0]);
setEffortLevel("model", 9);
assert.deepEqual([selectedModelLevel, calls.length], [4, 3]);
""")


if __name__ == "__main__":
    unittest.main()
