"""Unit tests for reading HTML as page text and as code.

Pages are parsed with the standard library; no script is run and no page
is rendered.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import re
import tempfile
import unittest

from kilin.chunking import chunk_source_units
from kilin.sources import extract_source_units, read_repository_files
from kilin.sources.extensions import sources_html
from kilin.sources.sources import SourceFile

PAGE = """<!doctype html>
<html>
<head>
  <title>Study notes</title>
  <style>p { color: red; }</style>
</head>
<body>
<nav>Home | About</nav>
<section id="aims">
  <h2>Aims &amp; scope</h2>
  <p>We test
    <b>graph</b> measures.<br>On two cohorts.</p>
  <ul><li><p>First cohort</p></li><li>Second cohort</li></ul>
</section>
<section class="results wide">
  <h2>Results</h2>
  <table><tr><th>Group</th><th>N</th></tr>
  <tr><td>A</td><td>12</td></tr></table>
  <pre>x = 1
# not a heading</pre>
  <p># Also not a heading</p>
  <button onclick="save()">Save</button>
</section>
<script src="app.js"></script>
<script>console.log("hidden");</script>
</body>
</html>
"""


class TestPageText(unittest.TestCase):
    """Keep what a reader sees, as Markdown-style lines."""

    def setUp(self) -> None:
        self.text = sources_html.page_text(PAGE)

    def test_title_headings_lists_and_tables(self) -> None:
        for line in (
            "# Study notes",
            "## Aims & scope",
            "- First cohort",
            "- Second cohort",
            "Group | N",
            "A | 12",
        ):
            with self.subTest(line=line):
                self.assertIn(line, self.text.splitlines())

    def test_source_line_ends_are_spaces_and_br_is_a_new_line(self) -> None:
        self.assertIn("We test graph measures.\nOn two cohorts.", self.text)

    def test_scripts_styles_and_tags_are_left_out(self) -> None:
        for hidden in ("color: red", "hidden", "<", "app.js"):
            with self.subTest(hidden=hidden):
                self.assertNotIn(hidden, self.text)

    def test_text_starting_with_a_hash_is_not_a_heading(self) -> None:
        self.assertIn("```\nx = 1\n# not a heading\n```", self.text)
        self.assertIn("\\# Also not a heading", self.text)

    def test_hidden_svg_title_is_not_the_page_title(self) -> None:
        """An icon's accessibility title is not a document heading."""

        html = (
            "<svg><title>Hidden icon</title></svg>"
            "<p>Visible paragraph</p>"
        )
        self.assertEqual(
            sources_html.page_text(html), "Visible paragraph\n"
        )

    def test_head_without_an_end_tag_keeps_the_body(self) -> None:
        text = sources_html.page_text(
            "<html><head><title>T</title><body><p>Body text</p>"
        )
        self.assertEqual(text, "# T\n\nBody text\n")

    def test_sections_follow_the_headings(self) -> None:
        units = sources_html.extract_source_units(
            SourceFile(Path("notes.html"), self.text)
        )
        self.assertEqual(
            [unit.section for unit in units],
            ["Study notes", "Aims & scope", "Results"],
        )


class TestPageStructure(unittest.TestCase):
    """Lose and join no text, also where a page leaves out end tags."""

    def check(self, html: str, *blocks: str) -> None:
        with self.subTest(html=html):
            self.assertEqual(sources_html.page_text(html),
                             "\n\n".join(blocks) + "\n")

    def test_rows_and_cells_end_where_the_next_ones_begin(self) -> None:
        self.check("<table><tr><td>a<td>b</table><p>after</p>",
                   "a | b", "after")
        self.check("<table><caption>Doses<thead><tr><th>Dye<th>Dose"
                   "<tbody><tr><td>Red<td>5 mg<tr><td>Blue<td>9 mg</table>",
                   "Doses", "Dye | Dose\nRed | 5 mg\nBlue | 9 mg")
        self.check("<table><td>a<td>b</table>", "a | b")
        self.check("<table><tr><td># 5<td>b</table>", "\\# 5 | b")

    def test_blocks_and_lines_inside_a_cell_are_words(self) -> None:
        self.check("<table><tr><td>10 ms<br>20 ms</td>"
                   "<td><p>one</p><p>two</p></td>"
                   "<td><ul><li>red<li>blue</ul></td></tr></table><p>after",
                   "10 ms 20 ms | one two | red blue", "after")

    def test_what_needs_its_own_lines_interrupts_a_row(self) -> None:
        self.check("<table><tr><td>Doses<td>see <table><tr><td>low<td>5 mg"
                   "<tr><td>high<td>9 mg</table> and more<td>last</table>",
                   "Doses | see", "low | 5 mg\nhigh | 9 mg",
                   "and more | last")
        self.check("<table><tr><td>1\n2</td><td><pre>a = 1\n  b</pre></td>"
                   "</tr></table>", "1 2", "```\na = 1\n  b\n```")
        self.check("<table><tr><td>menu<td><h2>Aims</h2><p>We test.</p>"
                   "</table><p>after</p>",
                   "menu", "## Aims", "We test.", "after")
        self.check("<table><tr><td><h2>Aims<td>b</table>", "## Aims", "b")

    def test_each_value_stands_below_its_header(self) -> None:
        """Keep empty cells, and count wide and high cells for each column."""

        self.check(
            "<table><tr><th rowspan=2>Dye<th colspan=2>Dose<th rowspan='2'>"
            "Note<tr><th>low<th>high<tr><td colspan=4>Warm<tr><td>Red<td>1"
            "<td><td>new<tr><td rowspan=2>Blue<td>3<td>4<td><tr><td>5<td>6"
            "<td>P(a | b)<tr><td><td>7</td> mg <td>8<td></table>",
            "Dye | Dose | Dose | Note\nDye | low | high | Note\nWarm |  |  |\n"
            "Red | 1 |  | new\nBlue | 3 | 4 |\nBlue | 5 | 6 | P(a|b)\n"
            " | 7 mg | 8 |",
        )
        # A number that is no number, too small or too large.
        for size in ("x", "", "0", "-1", "²", "9" * 9):
            with self.subTest(size=size):
                text = sources_html.page_text(
                    f"<table><tr><td>a<td>b<tr><td>c<td colspan='{size}'>d"
                    f"<tr><td>e<td rowspan='{size}'>f</table>")
                self.assertLess(len(text), 2000)
                self.assertEqual(text.split("\n")[1][:5], "c | d")

    def test_a_table_can_arrange_the_page(self) -> None:
        """Keep its rows apart when a cell has a part of the page."""

        text = "word " * 300
        self.check(f"<table><tr><td>menu<td><td>{text}<tr><td>a<td>b<td>c"
                   "</table>", f"menu | {text.strip()}", "a | b | c")
        self.check("<table><tr><td>a<td>b<tr><td>c<td><h2>Aims</h2>We test."
                   "<tr><td>d<td>e</table>",
                   "a | b", "c", "## Aims", "We test.", "d | e")

    def test_passages_of_a_long_table_have_its_header(self) -> None:
        rows = "".join(f"<tr><td>Dye {n}<td>{n}.5<td>{n}.7"
                       for n in range(200))
        page = ("<h1>Dyes</h1><p>We measured these.</p><table><caption>Table "
                f"1. Doses.</caption><tr><th>Dye<th>low<th>high{rows}</table>")
        units = sources_html.extract_source_units(
            SourceFile(Path("a.html"), sources_html.page_text(page))
        )
        passages = chunk_source_units(
            units, count_tokens=lambda text: len(text.split())
        )
        self.assertGreater(len(passages), 2)
        for passage in passages:
            self.assertIn("Dye | low | high\nDye ", passage.text)
            self.assertIn("Table 1. Doses.", passage.text)
        self.assertEqual(
            sum(passage.text.count(".7") for passage in passages), 200)

    def test_tags_of_a_table_mean_nothing_outside_one(self) -> None:
        self.check("<p>a</td></tr></table><p>b</p><td><p>c</p><p>d</p>",
                   "a", "b", "c", "d")

    def test_the_head_ends_where_the_page_begins(self) -> None:
        for page in ("<p>Text</p>", "Text", "<body>Text", "</head>Text"):
            self.check("<head><title>T</title><meta name=a><style>p{}</style>"
                       f"<script>x</script>\n{page}", "# T", "Text")

    def test_headings_and_items_without_text_mark_nothing(self) -> None:
        self.check("<h2><img src=a.png></h2><p>Text</p>", "Text")
        self.check("<ul><li></li></ul><p>Text</p>", "Text")
        self.check("<ul><li></ul><p>Text</p>", "Text")
        self.check("<h2><div>Aims</div></h2><li><p>Item</p></li>",
                   "## Aims", "- Item")

    def test_a_heading_is_one_line(self) -> None:
        self.check("<h1>Effects of light<br>on dyes</h1>",
                   "# Effects of light on dyes")

    def test_lines_of_preformatted_text(self) -> None:
        self.check("<pre><div>one</div><div>  two</div>three<br>four</pre>",
                   "```\none\n  two\nthree\nfour\n```")

    def test_other_elements_keep_their_words_apart(self) -> None:
        self.check("<fieldset><legend>Dye</legend>Choose one"
                   "<select><option>Red<option>Blue</select></fieldset>",
                   "Dye", "Choose one", "Red", "Blue")

    def test_a_page_can_stop_anywhere(self) -> None:
        """Keep every word of a page that was only partly saved."""

        page = ("<html><head><title>w0</title></head><body><h1>w1</h1>"
                "<p>w2<b>w3</b></p><ul><li>w4<ul><li>w5</li></ul></li></ul>"
                "<table><tr><th>w6</th><td>w7<table><tr><td>w8</td></tr>"
                "</table>w9</td></tr></table><pre>w10</pre><head></head>")
        parts = re.split("(?<=>)", page)
        for end in range(len(parts)):
            cut = "".join(parts[:end + 1])
            with self.subTest(cut=cut):
                self.assertEqual(
                    set(re.findall(r"w\d+", sources_html.page_text(cut))),
                    set(re.findall(r"w\d+", cut))
                    - ({"w0"} if "w1" in cut else set()),
                )


def _section(attributes: str, lines: int) -> str:
    """Return a section of the given number of lines."""

    body = "".join(f"  <p>Line {number}</p>\n" for number in range(lines - 2))
    return f"<section {attributes}>\n{body}</section>\n"


CODE = (
    "<!doctype html>\n<html>\n<head>\n<title>App</title>\n</head>\n"
    + _section('id="settings"', 12)
    + '<script src="app.js"></script>\n'
    + _section('class="results wide"', 12)
    + "</html>\n"
)


class TestCodeUnits(unittest.TestCase):
    """Keep HTML as written and label its main parts."""

    def setUp(self) -> None:
        [self.unit] = sources_html.extract_code_units(
            SourceFile(Path("web/index.html"), CODE)
        )

    def test_one_unit_keeps_the_whole_file(self) -> None:
        self.assertEqual(self.unit.kind, "html_file")
        self.assertEqual(self.unit.text, CODE)
        self.assertEqual(
            "".join(child.text for child in self.unit.children), CODE
        )

    def test_parts_are_labelled_and_short_ones_join_the_one_before(
        self,
    ) -> None:
        self.assertEqual(
            [
                (child.section, child.start_line, child.end_line)
                for child in self.unit.children
            ],
            [
                # The short <head> joins the lines before it.
                ("head", 1, 5),
                # The one-line <script> joins the settings section.
                ("section#settings", 6, 18),
                ("section.results", 19, 31),
            ],
        )

    def test_labels_use_id_class_or_source(self) -> None:
        for tag, attributes, label in (
            ("section", ' id="a" class="b"', "section#a"),
            ("nav", ' class="  main wide"', "nav.main"),
            ("script", ' src="app.js"', "script src=app.js"),
            ("style", "", "style"),
        ):
            with self.subTest(label=label):
                self.assertEqual(
                    sources_html._part_label(tag, attributes), label
                )

    def test_a_file_without_parts_has_no_children(self) -> None:
        [unit] = sources_html.extract_code_units(
            SourceFile(Path("part.html"), "<p>Hello</p>\n")
        )
        self.assertEqual(unit.children, ())


class TestReadingSwitch(unittest.TestCase):
    """Read page text by default and the file as written as code."""

    def test_as_code_keeps_the_file_as_written(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "index.html").write_bytes(PAGE.encode("utf-8"))
            report = {"repository": folder, "selected_files": ["index.html"]}
            [page] = read_repository_files(report)
            [code] = read_repository_files(report, as_code=True)
            self.assertEqual(page.text, sources_html.page_text(PAGE))
            self.assertEqual(code.text, PAGE)
            [unit] = extract_source_units([code], as_code=True)
            self.assertEqual(unit.kind, "html_file")
            units = extract_source_units([page])
            self.assertEqual(units[0].kind, "markdown_section")

    def test_declared_charset_is_used_when_not_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "old.html").write_bytes(
                '<meta charset="windows-1252"><p>Café</p>'.encode("cp1252")
            )
            report = {"repository": folder, "selected_files": ["old.html"]}
            [page] = read_repository_files(report)
            self.assertEqual(page.text, "Café\n")


if __name__ == "__main__":
    unittest.main()
