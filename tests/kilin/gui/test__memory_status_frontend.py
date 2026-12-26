"""Show the state of the conversation memory, and update its index.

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
    "requestMemoryState", "receiveMemoryStatus", "syncMemoryIndex",
)
_HARNESS = r"""
let ready = true, busy = false, openProjectPath = "/p";
let memoryIndexState = null, memorySyncPending = false, shown = 0;
let projectBehaviorData = { project: "/p",
  memory: { values: { enabled: true } } };
const calls = [], bridge = {
  requestConversationFeedback: (path) => calls.push(["feedback", path]),
  requestMemoryStatus: (path) => calls.push(["status", path]),
  syncConversationMemory: (path) => calls.push(["sync", path]),
};
const setBusy = (on) => { busy = on; };
const showMemoryPolicy = () => { shown += 1; };
const status = byId("memory-index-status");
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestMemoryStatus(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        source = _APP.read_text(encoding="utf-8")
        cls.functions = "".join(
            extract_function(source, name) for name in _FUNCTIONS)

    def _run(self, script: str) -> None:
        result = run_node(PAGE_DOM + _HARNESS + self.functions + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_state_in_words(self) -> None:
        self._run(r"""
// Each state follows an error, which it takes away.
const say = (data) => { status.classList.add("tool-error");
  receiveMemoryStatus({ project: "/p", ...data });
  return [status.textContent, status.classList.contains("tool-error")]; };
assert.deepEqual(say({ error: "Damaged index." }), ["Damaged index.", true]);
assert.deepEqual(say({ enabled: false }),
  ["Conversation memory is disabled. Feedback remains saved.", false]);
assert.deepEqual(say({ enabled: true, indexed: false }),
  ["No memory index yet. It updates when needed, or use Update.", false]);
const counts = { enabled: true, indexed: true, records: 7, questions: 5,
  answers: 2, vectors: 6 };
assert.deepEqual(say(counts), ["Last index: 7 messages (5 questions, "
  + "2 answers), 6 unique embeddings.", false]);
assert.match(say({ ...counts, feedback_stale: true })[0], /update pending/);
assert.equal(shown, 5);
// A late reply about another project changes nothing.
receiveMemoryStatus({ project: "/other", error: "Other." });
assert.match(status.textContent, /update pending/);
assert.equal(memoryIndexState.records, 7);
""")

    def test_update_only_when_it_can_run(self) -> None:
        self._run(r"""
const blocked = [() => { ready = false; }, () => { memorySyncPending = true; },
  () => { busy = true; }, () => { projectBehaviorData.project = "/other"; },
  () => { projectBehaviorData.memory.values.enabled = false; }];
for (const block of blocked) {
  const before = [ready, memorySyncPending, busy,
    JSON.stringify(projectBehaviorData)];
  block(); syncMemoryIndex();
  [ready, memorySyncPending, busy] = before;
  projectBehaviorData = JSON.parse(before[3]);
}
assert.deepEqual(calls, []);
syncMemoryIndex(); syncMemoryIndex();
assert.deepEqual(calls, [["sync", "/p"]]);
assert.ok(busy && memorySyncPending);
""")

    def test_state_is_asked_for_an_open_project(self) -> None:
        self._run(r"""
requestMemoryState();
ready = false; requestMemoryState();
ready = true; openProjectPath = ""; requestMemoryState();
assert.deepEqual(calls, [["feedback", "/p"], ["status", "/p"]]);
""")


if __name__ == "__main__":
    unittest.main()
