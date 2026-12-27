"""Show the progress of downloads and of the index, and the tokens used.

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
    "seconds", "bytes", "downloadProgress", "updateDownloadMeter",
    "showProgress", "showModelStep", "formatTokens", "usageSum",
    "renderUsage", "turnCountLabel",
)
_HARNESS = r"""
let pendingTurn = null, usageTotals = null;
const busy = [];
const setBusy = (on, message) => busy.push([on, message]);
const text = (id) => byId(id).textContent;
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestProgress(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        source = _APP.read_text(encoding="utf-8")
        cls.functions = "".join(
            extract_function(source, name) for name in _FUNCTIONS)

    def _run(self, script: str) -> None:
        result = run_node(PAGE_DOM + _HARNESS + self.functions + script)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_download_tells_what_is_known(self) -> None:
        self._run(r"""
const shown = (data) => downloadProgress(data);
assert.deepEqual(shown({}), { percent: null,
  text: "0s elapsed · estimating time remaining…" });
assert.deepEqual(shown({ completed_bytes: 1536, total_bytes: 3072,
  bytes_per_second: 512, elapsed_seconds: 63, eta_seconds: 3 }), {
  percent: 50,
  text: "1m 3s elapsed · 1.50 KB of 3.00 KB · 512 B/s · about 3s left" });
// The last callback can come late, and a total can be too small.
assert.deepEqual(shown({ completed_bytes: 9, total_bytes: 6,
  elapsed_seconds: 1, eta_seconds: 0 }),
  { percent: 100, text: "1s elapsed · 9 B of 6 B · finishing…" });
""")

    def test_meter_without_a_known_size(self) -> None:
        self._run(r"""
const meter = byId("readiness-meter"), bar = new Node("span");
meter.append(bar);
meter.className = "hidden";
updateDownloadMeter(33.333);
assert.deepEqual([meter.className, meter.attributes["aria-valuenow"],
  bar.style.width], ["", "33.3", "33.333%"]);
updateDownloadMeter(null);
assert.deepEqual([meter.className, meter.getAttribute("aria-valuenow"),
  bar.style.width], ["indeterminate", null, ""]);
updateDownloadMeter(140);
assert.equal(bar.style.width, "100%");
""")

    def test_progress_of_the_index(self) -> None:
        self._run(r"""
showProgress({ message: "Embedding…", percent: 41.26, current: 1200,
  total: 3000, remaining: 1800, elapsed_seconds: 5, eta_seconds: 61 });
assert.deepEqual(busy, [[true, "Embedding…"]]);
assert.equal(text("activity-percent"), "41.3% overall");
assert.equal(text("activity-detail"), [
  `${(1200).toLocaleString()} / ${(3000).toLocaleString()}`,
  `${(1800).toLocaleString()} remaining`, "5s elapsed", "about 1m 1s left",
].join(" · "));
assert.equal(text("source-card-progress"), "");
showProgress({ message: "Cards…", percent: 120,
  stage: "building_source_cards", current: 2, total: 7 });
assert.equal(text("activity-percent"), "100.0% overall");
assert.equal(text("source-card-progress"),
  "Generating source cards: 2 / 7");
""")

    def test_step_of_a_required_model(self) -> None:
        self._run(r"""
const [first, second] = ["a/chat", "a/embedding"].map((id) => {
  const step = new Node("li");
  step.dataset.model = id; step.textContent = `Waiting: ${id}`;
  byId("readiness-steps").append(step);
  return step;
});
showModelStep("a/embedding", "Ready: a/embedding", true);
showModelStep("a/other", "Ready: a/other", true);
assert.deepEqual([first.textContent, first.className],
  ["Waiting: a/chat", ""]);
assert.deepEqual([second.textContent, second.className],
  ["Ready: a/embedding", "complete"]);
""")

    def test_tokens_of_the_running_answer_count_at_once(self) -> None:
        self._run(r"""
renderUsage();
assert.equal(text("usage-chat-total"), "0 tokens");
assert.equal(byId("usage-chat-written").style.width, "0");
usageTotals = {
  project: { input_tokens: 2900, output_tokens: 600, answers: 2 },
  chat: { input_tokens: 0, output_tokens: 0, answers: 1 },
};
pendingTurn = { usage: { input_tokens: 100, output_tokens: 400 } };
renderUsage();
assert.deepEqual(["total", "answers", "read-text", "written-text"].map(
  (name) => text(`usage-project-${name}`)), ["4k tokens", "2 answers",
  `${(3000).toLocaleString()} read`, `${(1000).toLocaleString()} written`]);
assert.deepEqual([byId("usage-project-read").style.width,
  byId("usage-project-written").style.width], ["75.0%", "25.0%"]);
assert.deepEqual([text("usage-chat-total"), text("usage-chat-answers")],
  ["500 tokens", "1 answer"]);
assert.equal(byId("usage-button").title,
  "4k tokens used in this project");
""")

    def test_numbers_in_words(self) -> None:
        self._run(r"""
assert.deepEqual([0, 999, 1000, 1540, 23456, 1.25e6, 3e9, "x"].map(
  formatTokens), ["0", "999", "1k", "1.5k", "23k", "1.3M", "3B", "0"]);
assert.deepEqual([0, 1, 2].map(turnCountLabel),
  ["0 turns", "1 turn", "2 turns"]);
""")


if __name__ == "__main__":
    unittest.main()
