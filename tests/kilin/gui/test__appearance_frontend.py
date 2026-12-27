"""Choose the light, dark or system appearance in the page.

The function of the page runs in Node with stand-in elements. That the window
keeps the choice is tested in ``test_window__engine.py``.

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


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestAppearance(unittest.TestCase):

    def test_choice_is_shown_kept_and_sent(self) -> None:
        result = run_node(PAGE_DOM + extract_function(
            _APP.read_text(encoding="utf-8"), "applyAppearance") + r"""
const stored = {}, sent = [];
const localStorage = { setItem: (key, value) => { stored[key] = value; } };
let bridge = null;
document.documentElement = new Node("html");
const now = () => [document.documentElement.dataset.appearance,
  byId("appearance").value, stored["kilin-appearance"]];
// The page starts before the bridge is there.
applyAppearance("dark");
assert.deepEqual([now(), sent], [["dark", "dark", "dark"], []]);
bridge = { setAppearance: (value) => sent.push(value) };
applyAppearance("light"); applyAppearance("something else");
assert.deepEqual([now(), sent],
  [["system", "system", "system"], ["light", "system"]]);
""")
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
