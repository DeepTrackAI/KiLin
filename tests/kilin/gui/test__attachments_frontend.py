"""Exercise files attached to a chat message.

Run the production attachment functions in Node with stubs: attached files
are added to the project's sources before the question is asked, the
question lists their ``sources/`` paths, and the question bubble shows them
as chips that open the workspace tree. Rendering is covered only by the
Qt/WebEngine smoke test and manual checks.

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

_APP = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"


def _constant(source: str, name: str) -> str:
    """Return one top-level constant's source line."""

    start = source.index(f"const {name} =")
    return source[start : source.index("\n", start) + 1]


class TestAttachmentsInThePage(PageFixture):

    def test_files_are_added_before_the_question_is_asked(self) -> None:
        self.page(r"""
const files = ["/a/x.md", "/a/dir"];
send("opened", E.opened);
signals.attachmentsSelected([...files, "/a/x.md"]);
enter("question", "What is new?");
click("send");
assert.deepEqual(asked("checkProjectSources"), [[JSON.stringify(files)]]);
assert.deepEqual([busy, shown("attachment-list")], [true, false]);
// They are added without the dialog about sources.
send("sources_checked", {
  sources: files, skipped_folders: [], changes: {},
  add: [{ name: "x.md", kind: "file", files: 1, state: "new" },
    { name: "dir", kind: "folder", files: 2, state: "new" }],
  files: [{ path: "dir/y.bin", reason_code: "other" }],
});
assert.deepEqual(asked("addProjectSources"), [[JSON.stringify(files), "{}"]]);
assert.equal(at("source-add").open, false);
assert.deepEqual(asked("askQuestion"), []);
// The project opens again when they are indexed.
send("opened", E.opened);
assert.deepEqual(asked("askQuestion").map(([question]) => question),
  ["What is new?\n\nAttached files:\n- sources/x.md\n- sources/dir/"]);
assert.match(text("error"), /could not add dir\/y\.bin/);
""")

    def test_failure_brings_back_the_question_and_its_files(self) -> None:
        self.page(r"""
send("opened", E.opened);
signals.attachmentsSelected(["/a/x.md"]);
enter("question", "What is new?");
click("send");
send("error", { message: "Could not add the files." });
assert.deepEqual([at("question").value, text("attachment-list")],
  ["What is new?", "x.md×"]);
send("opened", E.opened);
assert.deepEqual(asked("askQuestion"), []);
""")


class TestAttachmentsFrontend(unittest.TestCase):
    """Attached files go into sources, then the question is asked."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_attachments_flow_and_chips(self):
        """Paths sent, left-out files named, chips shown and clickable."""

        source = _APP.read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const calls = [];
const bridge = new Proxy({}, {
  get: (target, name) => (...args) => calls.push([name, ...args]),
});
const answerSettingsSave = { pending: null, uncertain: false };
const busyStates = [];
const setBusy = (value, message) => busyStates.push([value, message]);
const pending = [];
const addPendingTurn = (text) => pending.push(text);
const showAskingConversation = () => {};
const error = {
  textContent: "", hidden: true,
  classList: { remove() { error.hidden = false; } },
};
let attachedAsk = null;
let activeConversationId = "c1";
let answeringConversationId = "";
function element(tag) {
  return {
    tag, children: [], className: "", title: "", type: "", listeners: {},
    append(...items) { this.children.push(...items); },
    set textContent(value) { this.children = [String(value)]; },
    get textContent() {
      return this.children.map((child) => (
        typeof child === "string" ? child : child.textContent)).join("");
    },
    addEventListener(type, listener) { this.listeners[type] = listener; },
  };
}
var document = { createElement: element };
const revealed = [];
const revealWorkspacePath = (path) => revealed.push(path);
"""
        script += _constant(source, "ATTACHED_LIST")
        for name in (
            "splitAttached",
            "fillQuestion",
            "sendQuestion",
            "addAttachedSources",
        ):
            script += _function(source, name)
        script += r"""
const ask = (attachments) => ({
  question: "What does it cite?", attachments, files: [], leftOut: [],
  effort: "{}", settings: { temperature: 0.2 },
});

// New and already-added files: copy the new one, then ask.
attachedAsk = ask(["/x/CITATION.cff", "/x/old.pdf", "/x/data", "/x/e.txt"]);
addAttachedSources({
  sources: ["/x/CITATION.cff", "/x/old.pdf", "/x/data", "/x/e.txt"],
  add: [
    { name: "CITATION.cff", kind: "file", state: "new" },
    { name: "old.pdf", kind: "file", state: "existing" },
    { name: "data", kind: "folder", state: "new" },
  ],
  files: [{ path: "e.txt" }], skipped_folders: [],
});
assert.equal(calls.length, 1);
assert.equal(calls[0][0], "addProjectSources");
assert.equal(calls[0][2], "{}");
assert.deepEqual(attachedAsk.files,
  ["sources/CITATION.cff", "sources/old.pdf", "sources/data/"]);
// After the refresh the page asks with the sources/ paths listed.
sendQuestion(attachedAsk);
const [, text, , settings] = calls[1];
assert.equal(calls[1][0], "askQuestion");
assert.equal(text, "What does it cite?\n\nAttached files:\n"
  + "- sources/CITATION.cff\n- sources/old.pdf\n- sources/data/");
assert.equal(JSON.parse(settings)._title_question, "What does it cite?");
assert.equal(JSON.parse(settings).temperature, 0.2);
assert.equal(pending[0], text);
// A file that could not be added is named, not silently dropped.
assert.equal(error.hidden, false);
assert.match(error.textContent, /could not add e\.txt/);

// Only files already in sources: ask at once, nothing copied.
calls.length = 0;
error.hidden = true;
attachedAsk = ask(["/x/old.pdf"]);
addAttachedSources({
  sources: ["/x/old.pdf"],
  add: [{ name: "old.pdf", kind: "file", state: "existing" }],
  files: [], skipped_folders: [],
});
assert.equal(attachedAsk, null);
assert.deepEqual(calls.map(([name]) => name), ["askQuestion"]);
assert.equal(error.hidden, true);

// Splitting saved questions uses only the current attachment grammar.
assert.deepEqual(splitAttached("Plain?"), { question: "Plain?", files: [] });
assert.deepEqual(splitAttached(text).files,
  ["sources/CITATION.cff", "sources/old.pdf", "sources/data/"]);
// Chips: managed sources are buttons that reveal their workspace entries.
const bubble = element("div");
fillQuestion(bubble, `${text}`);
assert.equal(bubble.children[0], "What does it cite?");
const chips = bubble.children[1].children;
assert.equal(bubble.children[1].className, "question-attachments");
assert.deepEqual(chips.map((chip) => chip.textContent),
  ["CITATION.cff", "old.pdf", "data"]);
assert.ok(chips.every((chip) => chip.tag === "button"));
chips[0].listeners.click();
assert.deepEqual(revealed, ["sources/CITATION.cff"]);
// A valid path is retained exactly and its name is set as text.
const special = "sources/nested/<tag> & file.pdf";
const escaped = element("div");
fillQuestion(escaped, `Q?\n\nAttached files:\n- ${special}\n`);
const [chip] = escaped.children[1].children;
assert.equal(chip.tag, "button");
assert.equal(chip.textContent, "<tag> & file.pdf");
chip.listeners.click();
assert.deepEqual(revealed, ["sources/CITATION.cff", special]);

// Historical and malformed lists remain entirely literal, not actions.
for (const literal of [
  "Old?\n\nAttached paths to consider:\n- /Users/me/<a>.pdf",
  "Old?\n\nAttached paths to consider:\n- sources/a.pdf",
  "Q?\n\nAttached files:\n- /Users/me/a.pdf",
  "Q?\n\nAttached files:\n- sources/../a.pdf",
  "Q?\n\nAttached files:\n- sources/..\\a.pdf",
  "Q?\n\nAttached files:\n- sources//a.pdf",
  "Q?\n\nAttached files:\n- sources/",
  "Q?\n\nAttached files:\n- sources/a.pdf\n- /outside/b.pdf",
]) {
  assert.deepEqual(splitAttached(literal), { question: literal, files: [] });
  const plain = element("div");
  fillQuestion(plain, literal);
  assert.deepEqual(plain.children, [literal]);
}
assert.deepEqual(revealed, ["sources/CITATION.cff", special]);
console.log("attachments passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("attachments passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
