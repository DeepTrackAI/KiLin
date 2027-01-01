"""Show Markdown with the renderer of the page, in Node.js.

The renderer is one part of ``app.js``: its patterns and functions need each
other. Tests take it as a whole, so that they do not list its parts.

``MarkdownFixture.check_shown`` compares what a reader would see with short
HTML, such as ``<ol start=3><li>Rye</li></ol>``. It has no ``<p>`` around a
single paragraph, and nothing around the parts of a table. A formula is
``<math>x</math>``, and ``<math display>x</math>`` in a line of its own. A
"<" that is no element is ``&lt;``. KaTeX is not loaded: LaTeX with
``\\wrong`` stands for what it cannot read.

"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import PAGE_DOM, run_node

_APP = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"

# An element as short HTML, and a text as the elements that the page makes.
_SHORT_HTML = r"""
const katex = { render(tex, node, { displayMode }) {
  if (tex.includes("\\wrong")) throw new Error("no LaTeX");
  node.append(Object.assign(new Node(displayMode ? "math display" : "math"),
    { textContent: tex }));
} };
function short(node) {
  if (node.tag === "#text") return node.textContent.replaceAll("<", "&lt;");
  const inside = node.children.map(short).join("") || node.textContent;
  if (["div", "span", "thead", "tbody"].includes(node.tag)) return inside;
  const tag = node.tag === "button" ? "a" : node.tag;
  const values = Object.entries({
    start: node.start, value: node.value, align: node.style.textAlign,
  }).filter(([, value]) => (value ?? "") !== "");
  const open = [
    tag, node.className.replace("external-link", ""), node.title,
    ...values.map((pair) => pair.join("=")),
  ].filter(Boolean).join(" ");
  const end = ["br", "hr"].includes(tag) ? "" : `</${tag.split(" ")[0]}>`;
  return `<${open}>${inside}${end}`;
}
const cite = (marker) => Object.assign(new Node("cite"),
  { textContent: marker });
function shown(text, cited) {
  const host = new Node("div");
  renderMarkdown(host, text, cited ? cite : null);
  const [first, ...others] = host.children;
  return short(first?.tag === "p" && !others.length
    ? Object.assign(first, { tag: "div" }) : host);
}
"""


def markdown_renderer() -> str:
    """Return the part of ``app.js`` that shows Markdown.

    Returns
    -------
    str
        JavaScript with ``renderMarkdown()`` and everything that it needs,
        but ``document``, ``katex`` and ``bridge``.

    """

    source = _APP.read_text(encoding="utf-8")
    start = source.index("// Markdown blocks the renderer recognizes")
    return source[start : source.index("const MESSAGE_MONTHS", start)]


class MarkdownFixture(unittest.TestCase):
    """Compare what the page makes of Markdown with short HTML."""

    def check_shown(
        self, cases: dict[str, str], *, cited: bool = False,
    ) -> None:
        """Show texts, and compare each with what is expected.

        Parameters
        ----------
        cases: dict[str, str]
            Text → short HTML, as the docstring of this module describes it.
        cited: bool, optional
            Whether citations are links, ``<cite>[1]</cite>``. Defaults to
            False.

        """

        if not shutil.which("node"):
            self.skipTest("Node.js is not available")
        result = run_node(
            PAGE_DOM + _SHORT_HTML + markdown_renderer()
            + f"console.log(JSON.stringify({json.dumps(list(cases))}"
            f".map((text) => shown(text, {json.dumps(cited)}))));")
        self.assertEqual(result.returncode, 0, result.stderr)
        for text, found in zip(cases, json.loads(result.stdout)):
            with self.subTest(text=text):
                self.assertEqual(found, cases[text])

    def check_unchanged(self, texts: list[str]) -> None:
        """Check that texts are shown as they are written.

        Parameters
        ----------
        texts: list[str]
            Texts in which nothing is a mark.

        """

        self.check_shown({text: text for text in texts})
