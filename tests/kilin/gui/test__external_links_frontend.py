"""Test that report links never request the network while rendering.

The inline renderer creates link-like buttons without remote ``href``
attributes. Only clicking calls the native bridge to open a browser. The
address is the whole one, also with brackets in it.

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
assert.deepEqual(button.children.filter(Boolean), ["Search Google Scholar"]);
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
