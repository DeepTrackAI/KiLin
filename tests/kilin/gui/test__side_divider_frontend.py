"""Exercise the dividers between Workspace, Outline and References.

Run the production ``setWorkspaceShare`` and ``setOutlineShare`` functions in
Node with a minimal DOM adapter, and check that the dividers sit between the
panels. The drag itself is covered only by the Qt/WebEngine smoke test and
manual checks.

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

_ROOT = Path(__file__).resolve().parents[3]
_WEB = _ROOT / "kilin/gui/web"


class TestSideDividerFrontend(unittest.TestCase):
    """Split the side column between its panels."""

    def test_divider_sits_between_the_panels(self):
        """Each panel is followed by the divider to the next one."""

        page = (_WEB / "index.html").read_text(encoding="utf-8")
        places = [page.index(part) for part in (
            '<aside class="workspace-panel"', 'id="side-divider"',
            'id="outline-panel"', 'id="outline-divider"',
            '<aside class="references-panel"',
        )]
        self.assertEqual(places, sorted(places))

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_shares_stay_within_limits(self):
        """Dragged heights are rounded and kept within their limits."""

        source = (_WEB / "app.js").read_text(encoding="utf-8")
        parts = []
        for name in ("WORKSPACE_SHARE_LIMITS", "OUTLINE_SHARE_LIMITS"):
            start = source.index(f"const {name}")
            parts.append(source[start : source.index(";", start) + 1])
        parts += [extract_function(source, name)
                  for name in ("setWorkspaceShare", "setOutlineShare")]
        script = r"""
const assert = require("node:assert/strict");
const properties = new Map();
const panels = {
  style: {
    setProperty: (name, value) => properties.set(name, value),
    removeProperty: (name) => properties.delete(name),
  },
};
const document = { querySelector: () => panels };
const byId = () => panels;
const share = () => properties.get("--workspace-share");
"""
        script += "\n".join(parts)
        script += r"""
setWorkspaceShare(40.4);
assert.equal(share(), "40%");
setWorkspaceShare(2);
assert.equal(share(), "15%");
setWorkspaceShare(99);
assert.equal(share(), "85%");
setWorkspaceShare(null);
assert.equal(share(), undefined);
const outline = () => properties.get("--outline-share");
for (const [asked, applied] of [[33.6, "34%"], [2, "20%"], [99, "80%"]]) {
  setOutlineShare(asked);
  assert.equal(outline(), applied);
}
setOutlineShare(null);
assert.equal(outline(), undefined);
console.log("side divider passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("side divider passed", result.stdout)
