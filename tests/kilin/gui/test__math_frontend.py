"""Exercise how answers show LaTeX maths.

Run the production Markdown renderer in Node with the bundled KaTeX and a
minimal stub DOM: inline and display maths become MathML, prices and code
stay text, and LaTeX that KaTeX cannot read keeps its original text. Where
maths begins and ends is checked without KaTeX. Drawing the MathML is covered
only by the Qt/WebEngine smoke test and manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import re
import shutil
import unittest

from tests.kilin.gui._frontend_support import run_node
from tests.kilin.gui._markdown_support import (
    MarkdownFixture,
    markdown_renderer,
)

_ROOT = Path(__file__).resolve().parents[3]
_WEB = _ROOT / "kilin/gui/web"


class TestMathFrontend(unittest.TestCase):
    """Show LaTeX maths in answers as maths."""

    def test_latex_source_has_wrapping_style(self):
        """Long LaTeX source wraps without changing other code blocks."""

        css = (_WEB / "styles.css").read_text(encoding="utf-8")
        self.assertRegex(
            css,
            re.compile(
                r"\.answer-body pre\.answer-latex-source\s*\{"
                r"[^}]*white-space:\s*pre-wrap;"
                r"[^}]*overflow-wrap:\s*anywhere;[^}]*\}",
                re.S,
            ),
        )

    def test_katex_ships_with_the_gui(self):
        """Bundled, loaded before app.js, licensed, and packaged."""

        bundle = _WEB / "katex"
        self.assertTrue((bundle / "katex.min.js").is_file())
        self.assertIn(
            "MIT License",
            (bundle / "LICENSE").read_text(encoding="utf-8"),
        )
        page = (_WEB / "index.html").read_text(encoding="utf-8")
        self.assertLess(
            page.index('<script src="katex/katex.min.js" defer>'),
            page.index('<script src="app.js" defer>'),
        )
        project = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        for pattern in (
            '"web/katex/katex.min.js",',
            '"web/katex/LICENSE",',
            '"web/katex/README.md",',
        ):
            self.assertIn(pattern, project)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_maths_render_as_mathml(self):
        """Inline and display maths; prices, code, and errors stay text."""

        script = r"""
const assert = require("node:assert/strict");
const bundled = require(%r);
// KaTeX writes into a real element in the app; here it records the markup.
const katex = {
  render(tex, node, options) {
    node.options = options;
    node.html = bundled.renderToString(tex, options);
  },
};
function element(tag) {
  return {
    tag, children: [], style: {}, className: "", html: "",
    append(...items) { this.children.push(...items); },
    prepend(...items) { this.children.unshift(...items); },
    set textContent(value) { this.children = [String(value)]; },
    get textContent() {
      return this.children.map((child) => (
        typeof child === "string" ? child : child.textContent)).join("");
    },
  };
}
// var, not const: KaTeX checks document when it loads, before this line.
var document = { createElement: element };
const nodes = (host) => host.children.filter(
  (child) => typeof child !== "string");
const render = (text) => {
  const host = element("div");
  renderMarkdown(host, text);
  return host;
};
const inline = (text) => nodes(render(text).children[0]);
""" % str(_WEB / "katex/katex.min.js")
        script += markdown_renderer() + r"""
// Inline maths, both delimiters; underscores inside are not italics.
let [math] = inline("Energy $E = mc^2$ here.");
assert.equal(math.className, "answer-math");
assert.equal(math.options.output, "mathml");
assert.equal(math.options.displayMode, false);
assert.match(math.html, /<math/);
assert.match(math.html, /<msup>/);
let found = inline("Terms \\(a_1 + b_1\\) and $x_i$.");
assert.deepEqual(found.map((node) => node.className),
  ["answer-math", "answer-math"]);
assert.match(found[0].html, /<msub>/);
// Single-character maths, and maths beside a citation.
found = inline("Let $x$ be fixed [1].");
assert.equal(found.length, 1);
// A letter beside a formula stands in its element, where no line ends. The
// rest of the word holds on to this letter, if the language has spaces.
found = inline("It is 5 $\\mu$m, the pre-$n$th, a $x$-ray; CO$_2$ at "
  + "128$\\times$130. \u8bbe$v$\u4e3a\u8ddd\u79bb.");
assert.deepEqual(found.map((node) => node.textContent),
  ["m", "-t", "-", "O", "81", "\u8bbe\u4e3a"]);
assert.ok(found.every((node) => /<math/.test(node.html)));
// Prices and escaped dollars stay text; so does code.
for (const text of [
  "It costs $5 and $10.", "From $5-$10 each.", "Cost: 5$ or 7$.",
  "Literal \\$x\\$ here.",
]) {
  assert.deepEqual(inline(text), [], text);
}
[math] = inline("Run `echo $HOME$` now.");
assert.equal(math.tag, "code");

// Display maths: one line, several lines, and \[ … \].
let host = render("Before:\n$$\n\\frac{a}{b}\n$$\nAfter.");
assert.deepEqual(host.children.map((child) => child.tag),
  ["p", "div", "p"]);
const block = host.children[1];
assert.equal(block.className, "answer-math display");
assert.equal(block.options.displayMode, true);
assert.match(block.html, /<mfrac>/);
host = render("\\[ x^2 + y^2 = z^2 \\]");
assert.equal(host.children[0].className, "answer-math display");
host = render("$$ \\sum_{i=1}^n i $$");
assert.match(host.children[0].html, /<munderover>|<msubsup>/);

// LaTeX KaTeX cannot read keeps its original text.
[math] = inline("Broken $\\frac{a$ here.");
assert.equal(math.html, "");
assert.equal(math.textContent, "$\\frac{a$");
// An unclosed $$ (or one still streaming) stays text and is not lost.
host = render("$$ x^2\nMore text.");
assert.deepEqual(host.children.map((child) => child.textContent),
  ["$$ x^2\nMore text."]);
// The label of an equation is for LaTeX, not for the reader.
[math] = render("$$ V = h \\label{eq:volume} $$").children;
assert.match(math.html, /<math/);
assert.doesNotMatch(math.html.split("<annotation")[0], /volume/);
// Links are refused: KaTeX runs without trust and makes no href.
[math] = inline("Link $\\href{javascript:alert(1)}{x}$.");
assert.match(math.html, /<math/);
assert.doesNotMatch(math.html, /href=/);
// Only LaTeX source fences gain wrapping; their text stays literal.
const texSource = "  \\begin{align}\n"
  + "\\longcommand{very_long_unbroken_formula}";
host = render("```latex\n" + texSource + "\n```\nAfter.");
assert.deepEqual(host.children.map((child) => child.tag), ["pre", "p"]);
assert.equal(host.children[0].className, "answer-latex-source");
assert.equal(host.children[0].children[0].textContent, texSource);
host = render("```LaTeX  \n\\alpha\n```");
assert.equal(host.children[0].className, "answer-latex-source");
host = render("```python\nlong_line_without_spaces\n```");
assert.equal(host.children[0].className, "");
host = render("```\nlong_line_without_spaces\n```");
assert.equal(host.children[0].className, "");
console.log("maths passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("maths passed", result.stdout)


class TestFormulasAndPrices(MarkdownFixture):

    def test_formulas_have_spaces_and_any_neighbour(self) -> None:
        self.check_shown({
            "Let $ h $ and $  a + b  $ be (in $ cm $).":
                "Let <math>h</math> and <math>a + b</math> be"
                " (in <math>cm</math>).",
            "**The $ v_h $** of $ (x, y) $, $ |x| $ and $ n > 5 $.":
                "<strong>The <math>v_h</math></strong> of"
                " <math>(x, y)</math>, <math>|x|</math> and"
                " <math>n > 5</math>.",
            "$ 3abc $, $ 5 cm $, $ a mod b $ and $ recall = TP / P $":
                "<math>3abc</math>, <math>5 cm</math>,"
                " <math>a mod b</math> and <math>recall = TP / P</math>",
            "128$\\times$128 pixels, 20 $ \\pm $ 5 and 7 $\\Omega$m":
                "128<math>\\times</math>128 pixels, 20 <math>\\pm</math> 5"
                " and 7 <math>\\Omega</math>m",
            "CO$_2$, 10$^{-3}$, 10 $ ^3 $ and m$_{a b}$":
                "CO<math>_2</math>, 10<math>^{-3}</math>,"
                " 10 <math>^3</math> and m<math>_{a b}</math>",
            "The $n$th of all $N$s and $a+b$.":
                "The <math>n</math>th of all <math>N</math>s and"
                " <math>a+b</math>.",
            "$ m_{\\text{dry rye flour}} / m $, $ \\cos kx $ and $0.5$":
                "<math>m_{\\text{dry rye flour}} / m</math>,"
                " <math>\\cos kx</math> and <math>0.5</math>",
            "_$a + b$_, _the $ b $_ and __$ c = 5 $__":
                "<em><math>a + b</math></em>, <em>the <math>b</math></em> and"
                " <strong><math>c = 5</math></strong>",
            "$\\$5 x$ and $$a$$, $$ b \\$ $$.":
                "<math>\\$5 x</math> and <math>a</math>,"
                " <math>b \\$</math>.",
            "It is \\(a =\nb\\), not \\[c =\nd\\], and 5\\( < \\)6.":
                "It is <math>a =\nb</math>, not <math>c =\nd</math>, and"
                " 5<math><</math>6.",
        })

    def test_prices_and_other_dollar_signs_stay(self) -> None:
        self.check_unchanged([
            "Between $5 and $10, or $5/day or $30/week",
            "Between $ 5 and $ 10, and $ 3, $ 4",
            "It is 5 $ or 6 $ per bag, or 2.25 $, 11 $.",
            "US$ 5 or US$ 6, and A$5 or A$6.", "In US$, NZ$ and A$.",
            "From 10$-20$, or 30$.",
            "It is $5 plus 10 \\% of $6.",
            "So $ 5 = 4 euros and $ 6 = 5 euros.",
            "The $ sign and the $ symbol, in $ per month and in $ per year",
            "Priset i $ \u00e5r fr\u00e5n $ nu",
            "A $$ or $ place", "A $ or $$ place",
            "Run $ cd oven and then $ make bread.", "$ ls\n$ make",
            "Price ($)/cost ($), and $/kg\u2013$/t",
            "Cells $A$1 and $B$2, $HOME$USER", "Use $ or $HOME here.",
            "Names: ${A}/${B}, $_a/$_B, $_GET, $_POST and $_ENV",
            "In R, rye$a$b and rye$a_1$b.",
            "case \"$_a\" in b) c=\"$(d)\"", "Type \"$\" or \"$\", '$' or '$'",
            "\u201c$\u201d or \u201c$\u201d, \u201e$\u201c or \u201e$\u201c",
            "Write \\$ x \\$ or \\$x$, or $$$ x $$$.",
            "He says so \\[1\\], and she does \\[2, 3\\].",
        ])
        self.check_shown({
            "It is $ 1,250.50 for $ x $ days.":
                "It is $ 1,250.50 for <math>x</math> days.",
            "It costs $5 if $n$ is 3.":
                "It costs $5 if <math>n</math> is 3.",
            "So $ and \\(a\\) in $ differ.":
                "So $ and <math>a</math> in $ differ.",
            "A \\( or \\(a\\), a \\[ or \\[b\\]":
                "A \\( or <math>a</math>, a \\[ or <math>b</math>",
        })


class TestFormulasInLinesOfTheirOwn(MarkdownFixture):

    def test_text_behind_a_formula_is_no_part_of_it(self) -> None:
        self.check_shown({
            "$$ V = h $$ is the volume.\n\n\\[ a \\] too.":
                "<p><math>V = h</math> is the volume.</p>"
                "<p><math>a</math> too.</p>",
            "$$\nV = h\n$$ where **h** is high.\n\nThen $$ a $$.":
                "<math display>V = h</math>"
                "<p>where <strong>h</strong> is high.</p>"
                "<p>Then <math>a</math>.</p>",
            "\\[\nV = h\n\\],\nwhere": "<math display>V = h\n,</math>"
                "<p>where</p>",
            "$$ a $$.": "<math display>a .</math>",
            "  $$\n  rye mass = 5\n  $$.":
                "<math display>rye mass = 5\n.</math>",
            "\\[1\\]\nsays so.": "\\[1\\]\nsays so.",
        })

    def test_formula_begins_at_the_end_of_a_line(self) -> None:
        self.check_shown({
            "We get: $$\n  - a\n  $$\nThen \\[\nb\n\\] and $$\nc\n$$":
                "<p>We get:</p><math display>- a</math><p>Then</p>"
                "<math display>b</math><p>and</p><math display>c</math>",
            # Here the last signs of the first line are an end.
            "The sum $$ a $$\nor\n$$ b $$ is right.":
                "The sum <math>a</math>\nor\n<math>b</math> is right.",
            # And here they are no signs of a formula.
            "It is $$\n- old\n\n$$ a $$":
                "<p>It is $$</p><ul><li>old</li></ul><math display>a</math>",
            "It is $$\n- old\n- and $$ a $$":
                "<p>It is $$</p><ul><li>old</li><li>and"
                " <math>a</math></li></ul>",
            "It is $$\n> very old\n$$": "<p>It is $$</p><blockquote>"
                "<p>very old</p></blockquote><p>$$</p>",
        })

    def test_signs_that_do_not_enclose_a_formula_stay(self) -> None:
        self.check_shown({
            "$$ a\n**Then**": "$$ a\n<strong>Then</strong>",
            "$$\nAn old oven\n\nbakes well\n$$":
                "<p>$$\nAn old oven</p><p>bakes well</p><p>$$</p>",
            "$$\na\n\nb\n$$": "<math display>a\n\nb</math>",
            "$$$ dear\n$$ fair": "<p>$$$ dear</p><p>$$ fair</p>",
            "Dear: $$$\na\n$$ fair": "<p>Dear: $$$\na</p><p>$$ fair</p>",
            "$$ $$\n\nThen": "<p>$$ $$</p><p>Then</p>",
            "$$\n\\wrong\n$$ then": "$$\n\\wrong\n$$<p>then</p>",
            "$$ \\wrong $$.": "$$ \\wrong $$.",
            "$$\na = 5\\$$$": "<math display>a = 5\\$</math>",
        })


if __name__ == "__main__":
    unittest.main()
