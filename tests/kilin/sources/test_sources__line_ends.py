"""Check that every format counts lines in the same way.

Citations name lines as ``str.splitlines`` counts them. For it, a line also
ends at a form feed, which some files have between their parts, and at rare
characters such as U+2028. Python and JavaScript count otherwise.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import unittest

from kilin.sources import SourceFile, SourceUnit, extract_source_units

LINE_ENDS = "\v\f\x1c\x1d\x1e\x85\u2028\u2029"
# For each format, a text with "¶" where such a character stands, and how its
# parts begin and end.
TEXTS = {
    "a.py": (
        'TEXT = "one¶two"\n# note¶# more\n'
        'def first():\n    """Text¶more."""\n    return 1\n#¶\n'
        "class Store:\n    size = 3  # ¶\n    @property\n"
        "    def full(self):\n        return 2\n\n"
        "def last(): return 3",
        {"first": ("def first", "return 1"),
         "Store": ("class Store", "return 2"),
         "Store.full": ("    @property", "return 2"),
         "last": ("def last", "return 3")},
    ),
    "a.js": (
        'const text = "one¶two";\n// note¶// more\nstart();\n'
        "function first() {\n  /* note¶ */\n  return 1;\n}\n¶\n"
        "class Store {\n  // note¶\n  full() {\n    return 2;\n  }\n}\n",
        {"first": ("function first", "}"), "Store": ("class Store", "}"),
         "Store.full": ("  full()", "}")},
    ),
    "a.r": (
        'text <- "one¶two"\n# note¶# more\nstart()\n'
        "first <- function() {\n  1 # note¶\n}\n¶\n"
        "last <- function() 2\n",
        {"first": ("first <- ", "}"), "last": ("last <- ", "function() 2")},
    ),
    "a.m": (
        'function a\ntext = "one¶two";\n% note¶% more\nend\n'
        "function b\nx = 1; % note¶\nend\n",
        {"a": ("function a", "end"), "b": ("function b", "end")},
    ),
    "a.tex": (
        "Text¶more.\n% note¶\n\\section{First}\nText¶more.\n"
        "\\section{Last}\nThe end.\n",
        {"First": ("\\section{First}", "more."),
         "Last": ("\\section{Last}", "The end.")},
    ),
    "a.md": (
        "Text¶more.\n\n# First\nText¶more.\n\n# Last\nThe end.\n",
        {"First": ("# First", "more."), "Last": ("# Last", "The end.")},
    ),
    "a.bib": (
        "@article{first, title={One¶two}}\n@article{last, title={B}}\n",
        {"first": ("@article{first", "two}}"),
         "last": ("@article{last", "{B}}")},
    ),
}


def _all_units(units: list[SourceUnit]) -> Iterator[SourceUnit]:
    """Yield units with the units inside them."""

    for unit in units:
        yield unit
        yield from _all_units(unit.children)


class TestLineEnds(unittest.TestCase):

    def test_named_parts_keep_their_lines(self) -> None:
        for name, (template, parts) in TEXTS.items():
            for end in LINE_ENDS:
                text = template.replace("¶", end)
                lines = text.splitlines(keepends=True)
                units = {
                    unit.symbol or unit.section: unit
                    for unit in _all_units(
                        extract_source_units([SourceFile(Path(name), text)])
                    ) if not unit.kind.endswith("_context")
                }
                for part, (first, last) in parts.items():
                    with self.subTest(name=name, end=end, part=part):
                        unit = units[part]
                        self.assertTrue(unit.text.startswith(first),
                                        unit.text)
                        self.assertTrue(unit.text.rstrip().endswith(last),
                                        unit.text)
                        self.assertEqual(unit.text, "".join(
                            lines[unit.start_line - 1:unit.end_line]
                        ))


if __name__ == "__main__":
    unittest.main()
