"""Drag the borders beside the conversation, and keep the widths.

The code of the page runs in Node with stand-in elements. The horizontal
borders within the columns are tested in ``test__side_divider_frontend.py``
and ``test__sidebar_layout_frontend.py``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import PAGE_DOM, run_node

_APP = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"
_HARNESS = r"""
const styled = (node) => {
  const values = {};
  node.style = { display: "block", setProperty: (k, v) => { values[k] = v; },
    getPropertyValue: (k) => values[k] ?? "",
    removeProperty: (k) => { delete values[k]; } };
  return node;
};
const shell = styled(new Node("main")), side = styled(new Node("aside"));
shell.className = "chat-open"; shell.style.display = "grid";
const list = styled(byId("conversations-panel"));
list.box = { left: 0, right: 250, width: 250 };
side.box = { left: 900, right: 1200, width: 300 };
document.querySelector = () => side;
document.body = new Node("body");
const window = { innerWidth: 1200 }, getComputedStyle = (node) => node.style;
const stored = { ...SAVED }, calls = [];
const localStorage = { getItem: (key) => stored[key] ?? null,
  setItem: (key, value) => { stored[key] = value; },
  removeItem: (key) => { delete stored[key]; } };
const showConversations = (on) => calls.push(["conversations", on]);
const chooseSidePanels = (on) => calls.push(["side", on]);
const syncSourceDropTarget = () => {};
const width = (name) => shell.style.getPropertyValue(`--${name}-width`);
const hold = (handle) => {
  let held = false;
  handle.setPointerCapture = () => { held = true; };
  handle.releasePointerCapture = () => { held = false; };
  handle.hasPointerCapture = () => held;
};
let clock = 1000;
const send = (name, type, clientX = 0) => panelResizers[name].handlers[
  `pointer${type}`]({ type, clientX, pointerId: 1, timeStamp: clock,
  preventDefault() {} });
const drag = (name, ...places) => {
  clock += 1000; send(name, "down");
  for (const place of places) send(name, "move", place);
};
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestPanelWidths(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        source = _APP.read_text(encoding="utf-8")
        start = source.index("const PANEL_LIMITS")
        cls.code = source[start:source.index("const panelObserver", start)]

    def _run(self, script: str, saved: str = "{}") -> None:
        result = run_node(
            f"{PAGE_DOM}const SAVED = {saved};{_HARNESS}{self.code}"
            f"Object.values(panelResizers).forEach(hold);{script}")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_width_follows_the_pointer_within_its_limits(self) -> None:
        self._run(r"""
drag("left", 300);
assert.equal(width("left"), "300px");
assert.ok(panelResizers.left.classList.contains("dragging"));
assert.equal(document.body.className, "resizing-panels");
send("left", "move", 150);
assert.equal(width("left"), "180px");
send("left", "move", 900);
assert.equal(width("left"), "420px");
// The conversation between the panels keeps 420 pixels.
side.box = { left: 700, right: 1200, width: 500 };
send("left", "move", 400);
assert.equal(width("left"), "280px");
send("left", "up");
assert.equal(stored["kilin-left-width"], "280px");
assert.equal(panelResizers.left.className + document.body.className,
  "panel-resizer");
send("left", "move", 200);
assert.equal(width("left"), "280px");
drag("right", 700); send("right", "up");
assert.equal(stored["kilin-right-width"], "500px");
assert.deepEqual(calls, []);
""")

    def test_far_too_narrow_hides_the_panel(self) -> None:
        self._run(r"""
drag("left", 90);
assert.ok(shell.classList.contains("collapsing-left"));
send("left", "move", 200);
assert.ok(!shell.classList.contains("collapsing-left"));
assert.equal(width("left"), "200px");
send("left", "move", 50); send("left", "up");
drag("right", 1190); send("right", "cancel");
assert.deepEqual(calls, [["conversations", false], ["side", false]]);
// It opens again as wide as it was before.
assert.deepEqual([width("left"), width("right"), stored],
  ["330px", "", SAVED]);
assert.equal(shell.className, "chat-open");
""", saved='{ "kilin-left-width": "330px" }')

    def test_double_click_restores_the_width(self) -> None:
        self._run(r"""
assert.equal(width("left"), "420px");
drag("left"); send("left", "up"); clock += 200; send("left", "down");
assert.deepEqual([width("left"), stored], ["", {}]);
// A press after a drag is not the second half of a double-click.
drag("left", 300); send("left", "up"); clock += 200; send("left", "down");
assert.equal(width("left"), "300px");
""", saved='{ "kilin-left-width": "9000px" }')

    def test_handles_are_on_the_visible_borders(self) -> None:
        self._run(r"""
const { left, right } = panelResizers;
positionPanelResizers();
assert.deepEqual([left.style.left, right.style.left], ["247px", "897px"]);
assert.equal(left.className + right.className, "panel-resizer".repeat(2));
side.style.display = "none"; positionPanelResizers();
assert.deepEqual([left, right].map((x) => x.classList.contains("hidden")),
  [false, true]);
shell.classList.remove("chat-open"); positionPanelResizers();
assert.ok(left.classList.contains("hidden"));
""")


if __name__ == "__main__":
    unittest.main()
