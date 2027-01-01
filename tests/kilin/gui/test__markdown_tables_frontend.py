"""Exercise how answers show Markdown tables.

Run the production Markdown renderer in Node with a minimal stub DOM: a
header row followed by a divider row becomes a table, with column
alignment, inline formatting and citations in cells. Text that only looks
like a table stays a paragraph. A bar in code or maths does not divide a
cell. Rendering is covered only by the Qt/WebEngine smoke test and manual
checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import shutil
import unittest

from tests.kilin.gui._frontend_support import run_node
from tests.kilin.gui._markdown_support import (
    MarkdownFixture,
    markdown_renderer,
)


def _renderer_script() -> str:
    """Build the shared Node harness from the production renderer."""

    return r"""
const assert = require("node:assert/strict");
// A minimal DOM: elements with tag names, children and text.
function element(tag) {
  return {
    tag, children: [], style: {}, className: "",
    append(...items) { this.children.push(...items); },
    set textContent(value) { this.children = [String(value)]; },
    get textContent() {
      return this.children.map((child) => (
        typeof child === "string" ? child : child.textContent)).join("");
    },
  };
}
const document = { createElement: element };
const find = (node, tag) => node.children.filter(
  (child) => typeof child !== "string" && child.tag === tag);
""" + markdown_renderer()


class TestMarkdownTablesFrontend(unittest.TestCase):
    """Show Markdown tables in answers as tables."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_tables_render_as_tables(self):
        """Header, alignment, cells, citations; non-tables stay text."""

        script = _renderer_script()
        script += r"""
const host = element("div");
renderMarkdown(host, [
  "Compared models:",
  "| Model | Size | Notes |",
  "|:------|-----:|:-----:|",
  "| **Qwen3** | 8B | fast [1] |",
  "| `a\\|b` | 14B |",
  "",
  "After the table.",
].join("\n"), (marker) => {
  const link = element("a");
  link.textContent = marker;
  return link;
});
// A table may follow a paragraph line directly.
assert.deepEqual(host.children.map((child) => child.tag),
  ["p", "div", "p"]);
assert.equal(host.children[0].textContent, "Compared models:");
const frame = host.children[1];
assert.equal(frame.className, "answer-table");
const [table] = find(frame, "table");
const [head] = find(table, "thead");
const [body] = find(table, "tbody");
const headers = find(find(head, "tr")[0], "th");
assert.deepEqual(headers.map((cell) => cell.textContent),
  ["Model", "Size", "Notes"]);
assert.deepEqual(headers.map((cell) => cell.style.textAlign),
  ["left", "right", "center"]);
const rows = find(body, "tr").map((row) => find(row, "td"));
assert.equal(rows.length, 2);
assert.deepEqual(rows[0].map((cell) => cell.textContent),
  ["Qwen3", "8B", "fast[1]"]);
assert.equal(find(rows[0][0], "strong").length, 1);
assert.equal(find(rows[0][2], "a").length, 1);
// An escaped pipe stays in its cell; a short row gets an empty cell.
assert.deepEqual(rows[1].map((cell) => cell.textContent),
  ["a|b", "14B", ""]);
assert.equal(find(rows[1][0], "code").length, 1);

// Pipes without a matching divider row are ordinary text.
const plain = element("div");
renderMarkdown(plain, "a | b\n| c | d |\n---");
assert.deepEqual(plain.children.map((child) => child.tag), ["p", "hr"]);
const uneven = element("div");
renderMarkdown(uneven, "| a | b |\n|---|");
assert.deepEqual(uneven.children.map((child) => child.tag), ["p"]);
console.log("markdown tables passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("markdown tables passed", result.stdout)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_explicit_line_breaks_render_safely(self):
        """Render attribute-free break tags, including within table cells."""

        script = _renderer_script()
        script += r"""
const render = (text, linkCitation = null) => {
  const host = element("div");
  renderMarkdown(host, text, linkCitation);
  return host;
};
const lines = (node) => node.children.map((child) =>
  typeof child === "string" ? child
    : child.tag === "br" ? "\n" : child.textContent).join("");

const paragraph = render("A<br>B<br/>C<br />D<BR>E").children[0];
assert.equal(paragraph.tag, "p");
assert.equal(find(paragraph, "br").length, 4);
assert.equal(lines(paragraph), "A\nB\nC\nD\nE");

const list = render("- One<br>Two\n- Three<br/>Four").children[0];
assert.equal(list.tag, "ul");
assert.deepEqual(find(list, "li").map(lines), ["One\nTwo", "Three\nFour"]);
const ordered = render("1. One<br />Two").children[0];
assert.equal(ordered.tag, "ol");
assert.equal(lines(find(ordered, "li")[0]), "One\nTwo");
const quote = render("> A<br>B").children[0];
assert.equal(lines(find(quote, "p")[0]), "A\nB");
const bold = render("**A<br>B**").children[0];
assert.equal(lines(find(bold, "strong")[0]), "A\nB");

// The same cell renderer is used during streaming and final citation
// linking. Breaks must neither split table rows nor consume citations.
const input = [
  "| Field<br>name | Details |",
  "| :--- | ---: |",
  "| A<br/>B | value [1]<br />next<br><br>last |",
  "| `<br>` | <br class=x> |",
].join("\n");
for (const linked of [false, true]) {
  const seen = [];
  const host = render(input, linked ? (marker) => {
    seen.push(marker);
    const link = element("a");
    link.textContent = marker;
    return link;
  } : null);
  const [table] = find(host.children[0], "table");
  const [head] = find(table, "thead");
  const [body] = find(table, "tbody");
  const headers = find(find(head, "tr")[0], "th");
  assert.deepEqual(headers.map(lines), ["Field\nname", "Details"]);
  assert.deepEqual(headers.map(cell => cell.style.textAlign),
    ["left", "right"]);
  const rows = find(body, "tr").map(row => find(row, "td"));
  assert.equal(rows.length, 2);
  assert.ok(rows.every(row => row.length === 2));
  assert.equal(lines(rows[0][0]), "A\nB");
  assert.equal(find(rows[0][1], "br").length, 3);
  assert.equal(lines(rows[0][1]),
    (linked ? "value[1]" : "value [1]") + "\nnext\n\nlast");
  assert.equal(find(rows[0][1], "a").length, linked ? 1 : 0);
  assert.deepEqual(seen, linked ? ["[1]"] : []);
  assert.equal(find(rows[1][0], "code")[0].textContent, "<br>");
  assert.equal(find(rows[1][0], "br").length, 0);
  assert.equal(rows[1][1].textContent, "<br class=x>");
  assert.equal(find(rows[1][1], "br").length, 0);
}

// Other HTML, escaped or unfinished break tags, and source examples
// stay literal. The renderer must never create arbitrary HTML nodes.
const inlineCode = render("Inline `<br/>`").children[0];
assert.equal(find(inlineCode, "code")[0].textContent, "<br/>");
assert.equal(find(inlineCode, "br").length, 0);
const fenced = render("```html\nA<br>B\n```").children[0];
assert.equal(fenced.tag, "pre");
assert.equal(find(fenced, "code")[0].textContent, "A<br>B");
for (const literal of [
  "<img src=x onerror=alert(1)>", "<script>alert(1)</script>",
  "<br onclick=alert(1)>", "<br class=x>", "</br>", "<br",
  "&lt;br&gt;", "\\<br>",
]) {
  const node = render(literal).children[0];
  assert.equal(node.textContent, literal);
  assert.ok(node.children.every(child => typeof child === "string"));
}
console.log("markdown line breaks passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("markdown line breaks passed", result.stdout)


class TestCellsOfARow(MarkdownFixture):

    def test_row_has_as_many_cells_as_the_table(self) -> None:
        rows = {
            "| `x | y` | 1 |": ("<code>x | y</code>", "1"),
            "| $|x|$ | \\(P(A|B)\\) |":
                ("<math>|x|</math>", "<math>P(A|B)</math>"),
            "| `x | y` | 1 | 2 |": ("<code>x | y</code>", "1 | 2"),
            "| `x \\| y` | `a | b` |":
                ("<code>x | y</code>", "<code>a | b</code>"),
            "1 | 2 | **3** |": ("1", "2 | <strong>3</strong>"),
            "| 1 |": ("1", ""),
            # These signs belong to nothing.
            "| 5` | 6` |": ("5`", "6`"),
            "| $5 | $6 |": ("$5", "$6"),
            "| 5` | 6 | 7` |": ("5`", "6 | 7`"),
        }
        self.check_shown({
            f"| a | b |\n| - | - |\n{row}":
                "<table><tr><th>a</th><th>b</th></tr>"
                f"<tr><td>{first}</td><td>{last}</td></tr></table>"
            for row, (first, last) in rows.items()})

    def test_divider_tells_the_number_of_columns(self) -> None:
        self.check_shown({
            "| `x | y` | b |\n| - | - |":
                "<table><tr><th><code>x | y</code></th><th>b</th></tr>"
                "</table>",
            "| Price ($) | Cost ($) |\n| - | -: |":
                "<table><tr><th>Price ($)</th>"
                "<th align=right>Cost ($)</th></tr></table>",
            "| a | b | c |\n| - | - |": "| a | b | c |\n| - | - |",
        })


if __name__ == "__main__":
    unittest.main()
