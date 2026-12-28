"""Exercise how the side panels follow the user's show/hide choice.

Run the production ``chooseSidePanels`` function in Node with a stub, and
check the event handlers that used to close the panels on their own: a new
chat and an empty conversation now leave them as the user left them, and
opening a project shows them unless the user closed them. Rendering is
covered only by the Qt/WebEngine smoke test and manual checks.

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

_ROOT = Path(__file__).resolve().parents[3]
_APP = _ROOT / "kilin/gui/web/app.js"


class TestSidePanelsInThePage(PageFixture):

    def test_panels_stay_as_the_user_left_them(self) -> None:
        self.page(r"""
const open = () => shell.classList.contains("sidebar-open");
// A project opens with its panels.
send("opened", E.opened);
assert.ok(open());
for (const choice of [false, true]) {
  click("toggle-workspace");
  assert.equal(open(), choice);
  // Neither another project nor an empty or a new chat changes it.
  send("opened", E.opened);
  assert.equal(open(), choice);
  send("conversation_opened", { ...E.opened, turns: [] });
  assert.equal(open(), choice);
  click("new-chat");
  assert.equal(open(), choice);
  setBusy(false);
}
""")


class TestSidePanelChoiceFrontend(unittest.TestCase):
    """Keep the side panels as the user left them."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_choice_is_remembered(self):
        """chooseSidePanels records the choice and applies it."""

        source = _APP.read_text(encoding="utf-8")
        start = source.index("let sidePanelChoice")
        state = source[start : source.index(";", start) + 1]
        function = extract_function(source, "chooseSidePanels")
        script = r"""
const assert = require("node:assert/strict");
const shown = [];
const showWorkspace = (visible) => shown.push(visible);
"""
        script += "\n".join([state, function])
        script += r"""
assert.equal(sidePanelChoice, null);
chooseSidePanels(false);
assert.equal(sidePanelChoice, false);
chooseSidePanels(true);
assert.equal(sidePanelChoice, true);
assert.deepEqual(shown, [false, true]);
console.log("side panel choice passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("side panel choice passed", result.stdout)
