"""Test that report links never request the network while rendering.

The inline renderer creates links without remote ``href`` attributes. Only
a click or Enter calls the native bridge to open a browser. The address is the
whole one, also with brackets in it.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import shutil
import unittest

from tests.kilin.gui._frontend_support import run_node
from tests.kilin.gui._markdown_support import (
    MarkdownFixture,
    markdown_renderer,
)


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
  setAttribute(name, value) { this[name] = value; }
  addEventListener(name, callback) { this.events[name] = callback; }
}
let selected = false;
const window = { getSelection: () => ({ isCollapsed: !selected }) };
const document = { createElement: (tag) => new Element(tag) };
"""
        script += markdown_renderer() + r"""
const host = new Element("p");
appendInlineMarkdown(host,
  "[Search Google Scholar]"
  + "(https://scholar.google.com/scholar?q=Smith) [3]", null);
assert.equal(opened.length, 0);
const link = host.children.find((child) => child instanceof Element);
// Not a button: that is a box, in which no line of the text can end.
assert.equal(link.tag, "a");
assert.equal(link.className, "external-link");
assert.equal(link.role, "link");
assert.equal(link.tabIndex, 0);
assert.equal(link.href, undefined);
assert.deepEqual(link.children.filter(Boolean), ["Search Google Scholar"]);
let prevented = 0;
let stopped = 0;
const act = (name, key) => link.events[name]({
  key,
  preventDefault: () => { prevented += 1; },
  stopPropagation: () => { stopped += 1; },
});
act("click");
assert.deepEqual(opened, ["https://scholar.google.com/scholar?q=Smith"]);
assert.deepEqual([prevented, stopped], [1, 1]);
act("keydown", "Enter");
assert.equal(opened.length, 2);
act("keydown", "Tab");
assert.deepEqual([opened.length, prevented], [2, 2]);
// The user selects the name of the link, to copy it.
selected = true;
act("click");
assert.deepEqual([opened.length, prevented], [2, 2]);
act("keydown", "Enter");
assert.deepEqual([opened.length, prevented], [3, 3]);
const unsafe = new Element("p");
appendInlineMarkdown(unsafe, "[Bad](javascript:alert(1))", null);
assert.equal(unsafe.children.some((node) => node instanceof Element), false);
console.log("report links require explicit clicks");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("require explicit clicks", result.stdout)


class TestLinksInText(MarkdownFixture):

    def test_name_and_address_are_whole(self) -> None:
        page, name = "https://example.org/rye_(grain)", "A long name " * 30
        self.check_shown({
            f"See ([Rye]({page})) and [oat](https://example.org/).":
                f"See (<a {page}>Rye</a>) and"
                " <a https://example.org/>oat</a>.",
            f"[Rye]({page} \"A grain\"), too":
                f"<a {page}>Rye</a>, too",
            f"**[{name}]({page})**":
                f"<strong><a {page}>{name}</a></strong>",
            f"[*Rye* and `oat`, [1]]({page})":
                f"<a {page}><em>Rye</em> and <code>oat</code>, [1]</a>",
            # An image is not loaded, but its page can be opened.
            f"![Rye]({page})": f"<a {page}>Rye</a>",
            f"[Old ![rye](https://example.org/a.svg \"A\")!]({page})":
                f"<a {page}>Old rye!</a>",
            # In a text with short lines, a link can have more than one.
            f"[Rye\nbread [a\nb]]({page}\n'A (new)\ngrain' ), [oat]({page}\n)":
                f"<a {page}>Rye\nbread [a\nb]</a>, <a {page}>oat</a>",
        })
        # A link cannot have another one inside.
        self.check_shown({
            f"[Rye, [1]]({page}) [2]":
                f"<a {page}>Rye, [1]</a><cite>[2]</cite>"}, cited=True)

    def test_other_addresses_stay_text(self) -> None:
        self.check_unchanged([
            "[Rye](http://example.org/a) and [oat](file:///a)",
            "[Rye](https://ada:secret@example.org/a)",
            "[Rye](https://:80/a) and [oat] (https://example.org/a)",
            "[Rye](https://example.org/a b) and [Oat]()",
        ])


if __name__ == "__main__":
    unittest.main()
