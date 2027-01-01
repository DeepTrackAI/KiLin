"""Test that report links never request the network while rendering.

The inline renderer creates link-like buttons without remote ``href``
attributes. Only clicking calls the native bridge to open a browser.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import shutil
import unittest

from tests.kilin.gui._frontend_support import run_node
from tests.kilin.gui._markdown_support import markdown_renderer


@unittest.skipUnless(shutil.which("node"), "Node.js is not available")
class TestExternalLinksFrontend(unittest.TestCase):
    """Run the actual inline renderer with a minimal DOM adapter."""

    def test_external_links_are_click_only(self) -> None:
        script = r"""
const assert = require("node:assert/strict");
const opened = [];
const bridge = { openExternalLink: (url) => opened.push(url) };
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.events = {};
  }
  append(...children) { this.children.push(...children); }
  addEventListener(name, callback) { this.events[name] = callback; }
}
const document = { createElement: (tag) => new Element(tag) };
"""
        script += markdown_renderer() + r"""
const host = new Element("p");
appendInlineMarkdown(host,
  "[Search Google Scholar]"
  + "(https://scholar.google.com/scholar?q=Smith) [3]", null);
assert.equal(opened.length, 0);
const button = host.children.find((child) => child instanceof Element);
assert.equal(button.tag, "button");
assert.equal(button.className, "external-link");
assert.equal(button.href, undefined);
assert.equal(button.textContent, "Search Google Scholar");
let prevented = false;
let stopped = false;
button.events.click({
  preventDefault: () => { prevented = true; },
  stopPropagation: () => { stopped = true; },
});
assert.equal(opened.length, 1);
assert.equal(opened[0], "https://scholar.google.com/scholar?q=Smith");
assert.equal(prevented, true);
assert.equal(stopped, true);
const unsafe = new Element("p");
appendInlineMarkdown(unsafe, "[Bad](javascript:alert(1))", null);
assert.equal(unsafe.children.some((node) => node instanceof Element), false);
console.log("report links require explicit clicks");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("require explicit clicks", result.stdout)


if __name__ == "__main__":
    unittest.main()
