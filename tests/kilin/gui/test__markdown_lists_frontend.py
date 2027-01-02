"""Verify the lists of an answer: what belongs to an item, and its number.

The page's own renderer runs in Node.js with a small DOM. What is indented
below an item is a part of it: another list, a paragraph, code, a table.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from tests.kilin.gui._markdown_support import MarkdownFixture


class TestWhatBelongsToAnItem(MarkdownFixture):

    def test_lists_stand_in_lists(self) -> None:
        two = "<li>rye</li><li>water</li>"
        self.check_shown({
            "1. Mix:\n   - rye\n   - water\n2. Bake.":
                f"<ol><li>Mix:<ul>{two}</ul></li><li>Bake.</li></ol>",
            "- Mix:\n    1) rye\n    2) water\n- Bake.":
                f"<ul><li>Mix:<ol>{two}</ol></li><li>Bake.</li></ul>",
            "* a\n  + b\n\n      - c\n  + d\n* e":
                "<ul><li>a<ul><li>b<ul><li>c</li></ul></li><li>d</li></ul>"
                "</li><li>e</li></ul>",
            "- a\n\t- b\n- c":
                "<ul><li>a<ul><li>b</li></ul></li><li>c</li></ul>",
            # One sign more or less does not make another list.
            "  - a\n   - b\n - c":
                "<ul><li>a</li><li>b</li><li>c</li></ul>",
        })

    def test_item_has_more_than_one_line(self) -> None:
        self.check_shown({
            "- *Rye* and\n  water:\n    warm\n- Salt":
                "<ul><li><em>Rye</em> and\nwater:\n  warm</li>"
                "<li>Salt</li></ul>",
            "1. Mix.\n\n   Use **warm** water.\n\n2. Bake.":
                "<ol spaced><li>Mix.<p>Use <strong>warm</strong> water.</p>"
                "</li><li>Bake.</li></ol>",
            "- He said:\n  > slow\n\n  | a |\n  | - |\n  | 1 |\n- Then":
                "<ul><li>He said:<blockquote><p>slow</p></blockquote><table>"
                "<tr><th>a</th></tr><tr><td>1</td></tr></table></li>"
                "<li>Then</li></ul>",
        })

    def test_code_and_maths_stay_whole_in_an_item(self) -> None:
        self.check_shown({
            "1. Run:\n   ```make\n   all:\n   \tbake\n\n   ```\n2. Eat.":
                "<ol><li>Run:<pre><code>all:\n\tbake\n</code></pre></li>"
                "<li>Eat.</li></ol>",
            # Their other lines can stand further to the left.
            "1. Run:\n   ```\nbake\n- slow\n   ```\n2. Eat.":
                "<ol><li>Run:<pre><code>bake\n- slow</code></pre></li>"
                "<li>Eat.</li></ol>",
            "- Volume:\n  $$\nV = h\n  $$\n- Mass":
                "<ul><li>Volume:<math display>V = h</math></li>"
                "<li>Mass</li></ul>",
            "- Run:\n  ```\n  bake\n\nThen eat.":
                "<ul><li>Run:<pre><code>bake</code></pre></li></ul>"
                "<p>Then eat.</p>",
            "- Volume:\n  $$\n  V = h\n- Mass":
                "<ul><li>Volume:<p>$$\nV = h</p></li><li>Mass</li></ul>",
        })

    def test_item_begins_with_another_block(self) -> None:
        self.check_shown({
            "- ```py\n  a = 1\n  ```\n- $$ a $$\n- ## Mix\n  Use rye.":
                "<ul><li><pre><code>a = 1</code></pre></li>"
                "<li><math display>a</math></li>"
                "<li><h4>Mix</h4><p>Use rye.</p></li></ul>",
            # These signs mean something else there.
            "- # a comment\n- > 5 loaves\n- 1. May\n- -3 degrees":
                "<ul><li># a comment</li><li>> 5 loaves</li><li>1. May</li>"
                "<li>-3 degrees</li></ul>",
        })

    def test_item_has_a_box_to_tick(self) -> None:
        self.check_shown({
            "- [ ] Mix\n- [x] Bake:\n  - [X] rye\n- Eat":
                "<ul><li task>\u2610 Mix</li><li task>\u2611 Bake:"
                "<ul><li task>\u2611 rye</li></ul></li><li>Eat</li></ul>",
            "1. [x] **Mix**":
                "<ol><li task>\u2611 <strong>Mix</strong></li></ol>",
            "- [1] says so\n- [x]\n- [ ]y\n- Is [x] set?":
                "<ul><li>[1] says so</li><li>[x]</li><li>[ ]y</li>"
                "<li>Is [x] set?</li></ul>",
            "[x] Mix": "[x] Mix",
        })

    def test_citations_are_linked_in_their_order(self) -> None:
        self.check_shown({
            "- Rye [1].\n  - It grows [2, 3]\n  > Fast [4]":
                "<ul><li>Rye<cite>[1]</cite>.<ul><li>It grows"
                "<cite>[2, 3]</cite></li></ul><blockquote><p>Fast"
                "<cite>[4]</cite></p></blockquote></li></ul>",
        }, cited=True)


class TestWhereAListEnds(MarkdownFixture):

    def test_written_numbers_count(self) -> None:
        self.check_shown({
            "3. a\n4. b": "<ol start=3><li>a</li><li>b</li></ol>",
            "0. a\n1. b": "<ol start=0><li>a</li><li>b</li></ol>",
            "1. a\n3. b\n\n7. c":
                "<ol spaced><li>a</li><li value=3>b</li>"
                "<li value=7>c</li></ol>",
            # With the same number each time, the list counts on.
            "1. a\n1. b\n1. c\n4. d\n9. e":
                "<ol><li>a</li><li>b</li><li>c</li><li>d</li>"
                "<li value=9>e</li></ol>",
            "1. a\n5. b\n5. c":
                "<ol><li>a</li><li value=5>b</li><li>c</li></ol>",
            "1. a\n\nNow:\n\n2. b":
                "<ol><li>a</li></ol><p>Now:</p><ol start=2><li>b</li></ol>",
            "1. a\n2. b\n1. c":
                "<ol><li>a</li><li>b</li></ol><ol><li>c</li></ol>",
        })

    def test_other_lines_end_a_list(self) -> None:
        self.check_shown({
            "- a\n- b\nThen": "<ul><li>a</li><li>b</li></ul><p>Then</p>",
            "- a\n\n\n- b\n\nThen":
                "<ul spaced><li>a</li><li>b</li></ul><p>Then</p>",
            "- a\n- - -\n- b": "<ul><li>a</li></ul><hr><ul><li>b</li></ul>",
            "- a\n\n1. b": "<ul><li>a</li></ul><ol><li>b</li></ol>",
            "1984. A book": "1984. A book",
        })

    def test_text_below_a_break_of_the_line_belongs_to_the_item(self) -> None:
        self.check_shown({
            # Two spaces at the end of a line only break it.
            "1. **Mix**  \nAll night.   \nOr less.\n\n2. Bake":
                "<ol spaced><li><strong>Mix</strong>  \nAll night.   \n"
                "Or less.</li><li>Bake</li></ol>",
            "- Mix:  \n  - rye  \nor oat\n- Bake":
                "<ul><li>Mix:  <ul><li>rye  \nor oat</li></ul></li>"
                "<li>Bake</li></ul>",
            "- Mix  \nwell:\n \n      - rye\n- Bake":
                "<ul><li>Mix  \nwell:<ul><li>rye</li></ul></li>"
                "<li>Bake</li></ul>",
            # Anything but text ends the item, as an empty line does.
            "- Mix  \n- Bake  \n\nThen":
                "<ul><li>Mix  </li><li>Bake  </li></ul><p>Then</p>",
            "- Mix  \n## Bake": "<ul><li>Mix  </li></ul><h4>Bake</h4>",
            "- Mix  \n| a |\n| - |": "<ul><li>Mix  </li></ul><table><tr>"
                "<th>a</th></tr></table>",
            "- Mix \nThen": "<ul><li>Mix </li></ul><p>Then</p>",
            "- Mix\n  \nThen": "<ul><li>Mix</li></ul><p>Then</p>",
        })

    def test_very_deep_lists_and_quotes_become_text(self) -> None:
        deep = "\n".join(" " * 2 * level + "- a" for level in range(22))
        self.check_shown({
            deep: "<ul><li>a" * 20 + "<p>- a</p><p>  - a</p>"
                + "</li></ul>" * 20,
            ">" * 22 + " a": "<blockquote>" * 20 + "<p>>> a</p>"
                + "</blockquote>" * 20,
        })
