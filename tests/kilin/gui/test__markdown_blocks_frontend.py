"""Verify where the blocks of an answer begin and end.

The page's own renderer runs in Node.js with a small DOM. Blocks of code can
have the signs of any other block in them, also those of a block of code.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from tests.kilin.gui._markdown_support import MarkdownFixture


class TestHeadings(MarkdownFixture):

    def test_sign_at_the_end_belongs_to_the_title(self) -> None:
        self.check_shown({
            "# Using C#\n## F# and **C#**":
                "<h3>Using C#</h3><h4>F# and <strong>C#</strong></h4>",
            # These signs close the title.
            "## Mix ##\n### Bake #  ": "<h4>Mix</h4><h5>Bake</h5>",
            "#Mix": "#Mix",
        })


class TestBlocksOfCode(MarkdownFixture):

    def test_block_has_blocks_inside(self) -> None:
        inside = "# Oven\n```sh\nbake\n```\nWait."
        self.check_shown({
            f"````markdown\n{inside}\n````\nThen\n````\na\n````":
                f"<pre><code>{inside}</code></pre><p>Then</p>"
                "<pre><code>a</code></pre>",
            # With as many backticks, the name of the language tells it.
            f"```markdown\n{inside}\n```\nThen.":
                f"<pre><code>{inside}</code></pre><p>Then.</p>",
            "```md\n```{r}\na\n```\n```\nb":
                "<pre><code>```{r}\na\n```</code></pre><p>b</p>",
            "`````\n```\na\n````\n`````":
                "<pre><code>```\na\n````</code></pre>",
            "```md\n````sh\na\n````\n```\nb":
                "<pre><code>````sh\na\n````</code></pre><p>b</p>",
            # The outer one has no end.
            "```md\n```sh\na\n```\nb\n```sh\nc\n```\nd":
                "<pre><code>```sh\na</code></pre><p>b</p>"
                "<pre><code>c</code></pre><p>d</p>",
            "```py\na\n```\n```py\nb\n````\n```\nc":
                "<pre><code>a</code></pre><pre><code>b</code></pre>"
                "<pre><code>c</code></pre>",
        })

    def test_nothing_around_a_block_is_lost(self) -> None:
        self.check_shown({
            "```py\na = 1\n``` [1] It is **one**.\n\nThen.":
                "<pre><code>a = 1</code></pre>"
                "<p>[1] It is <strong>one</strong>.</p><p>Then.</p>",
            "```rye``` is a grain.\n\nSo is oat.":
                "<p><code>rye</code> is a grain.</p><p>So is oat.</p>",
            "As in\n```py\na = 1": "<p>As in</p><pre><code>a = 1</code></pre>",
        })

    def test_block_is_moved_to_the_left_as_a_whole(self) -> None:
        self.check_shown({
            "  ```\n  a:\n    b\n c\n  ```":
                "<pre><code>a:\n  b\nc</code></pre>",
            # A Makefile needs its tabs.
            "\t```\n\ta:\n\t\tb\n\t```": "<pre><code>a:\n\tb</code></pre>",
            "  ```\n  a:\n  \tb\n\tc\n  ```":
                "<pre><code>a:\n\tb\n  c</code></pre>",
            " ````latex\n \\alpha\n ````":
                "<pre answer-latex-source><code>\\alpha</code></pre>",
        })
