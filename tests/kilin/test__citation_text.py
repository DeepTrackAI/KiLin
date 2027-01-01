"""Test citation isolation without model calls or retrieval."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin._citation_text import (
    change_prose,
    cited_numbers,
    count_citation_placeholders,
    remove_history_citations,
    round_brackets,
)


class TestCitationText(unittest.TestCase):
    """Keep historical citation labels out of the model's prose context."""

    def test_remove_numbered_worded_and_unresolved_groups(self) -> None:
        fixtures = (
            ("Value [1].", "Value."),
            ("Value [2, 3][4].", "Value."),
            ("Value [1\u20133].", "Value."),
            ("Value [source 3].", "Value."),
            ("Value [Sources 2 and 4].", "Value."),
            ("Value [source]. More [ SRC : ].", "Value. More."),
            ("Value [source][2].", "Value."),
            ("Value[1]continues.", "Value continues."),
            ("Value ([1]new).", "Value (new)."),
            ("Value [1]", "Value"),
            ("Value [Sources: 1-3] and [2 & 4].", "Value and [2 & 4]."),
            ("A [1].\nB [2].", "A.\nB."),
            ("", ""),
        )
        for original, expected in fixtures:
            with self.subTest(original=original):
                self.assertEqual(remove_history_citations(original), expected)
                self.assertEqual(remove_history_citations(expected), expected)

    def test_numbers_that_an_answer_cites(self) -> None:
        for text, numbers in (
            ("Both hold [2]. One does not [1, 3][2].", (2, 1, 3)),
            ("Spaces [ 1 ] and [4 ,\n5], zeros [007].", (4, 5, 7)),
            ("No numbers [source], [a1], (3), 4 or [1-3].", ()),
            ("", ()),
            # Too long to be converted, and no passage has such a number.
            (f"Value [{'1' * 5000}].", ("1" * 5000,)),
        ):
            with self.subTest(text=text[:60]):
                self.assertEqual(cited_numbers(text), numbers)

    def test_numbers_in_code_are_not_cited(self) -> None:
        for text, numbers in (
            ("`rows[0]` and `rows[3]` come first [2].", (2,)),
            # Between more backticks, code can have some of its own.
            ("See ``[`rows`][3]`` and ``` `rows[4]` ``` [1].", (1,)),
            ("Here:\n```python\nlast = rows[3]\n```\nIt is [2].", (2,)),
            ("Here:\n~~~\nlast = rows[3]\n~~~\nIt is [2].", (2,)),
            # Not closed yet.
            ("It is [2]:\n```\nlast = rows[3]", (2,)),
            # The same in a list.
            ("1. Read it:\n\n       ```\n       rows[3]\n       ```\n"
             "2. Use it [2].", (2,)),
            # Code in a line begins no block, also with three backticks.
            ("```rows[3]``` is the last [2].\nThe first is this [1].",
             (2, 1)),
            # A backtick without a partner begins no code.
            ("The sign ` is rare [2].\nSo is this ` one [1].", (2, 1)),
            ("Two `` and one ` are different [2].", (2,)),
        ):
            with self.subTest(text=text):
                self.assertEqual(cited_numbers(text), numbers)

    def test_change_everything_but_code(self) -> None:
        for text, changed in (
            ("a `b` c ``d ` e`` f", "A `b` C ``d ` e`` F"),
            ("a\n```\nb\n```\nc", "A\n```\nb\n```\nC"),
            ("`a` b", "`a` B"), ("`a`", "`a`"), ("a ` b", "A ` B"),
            ("a\n```\nb", "A\n```\nb"), ("", ""),
        ):
            with self.subTest(text=text):
                self.assertEqual(change_prose(text, str.upper), changed)

    def test_round_brackets_for_numbers_that_cite_nothing(self) -> None:
        for text, changed in (
            ("See [3], [1, 12] and [5\u20137].",
             "See (3), (1, 12) and (5\u20137)."),
            ("In `rows[3]`, not in rows[3].", "In `rows[3]`, not in rows(3)."),
            # No source has the number 0.
            ("From rows[0] to rows[0, 1].", "From rows[0] to rows[0, 1]."),
            ("[a], [see 3] and [] stay.", "[a], [see 3] and [] stay."),
        ):
            with self.subTest(text=text):
                self.assertEqual(round_brackets(text), changed)
                self.assertEqual(round_brackets(changed), changed)

    def test_keep_non_citation_brackets_and_links(self) -> None:
        text = (
            "Keep [abc], `array[1]`, ``[source]`code`` and \\[1].\n"
            "[1](https://example.com/a_(b)) [guide][source]\n"
            "![source](image.png) [source] [1][2]\n"
            "[source]: https://example.com\n"
            "[2]: https://example.com\n"
        )
        self.assertEqual(remove_history_citations(text), text)
        self.assertEqual(count_citation_placeholders(text), 0)

    def test_keep_parts_of_links(self) -> None:
        # A definition is found whatever the case and spacing, but not in
        # code. "[1][2]" is a link only if "[2]" is defined.
        definition = "\n[source 3]: https://example.com"
        for original, expected in (
            ("[guide][2] and [1][guide].", "[guide][2] and [1][guide]."),
            ("![1][2] and [1][2].", "![1][2] and."),
            (f"See [Source  3].{definition}",
             f"See [Source  3].{definition}"),
            (f"See [1][Source  3].{definition}",
             f"See [1][Source  3].{definition}"),
            (f"See [Source 3].\n```{definition}\n```",
             f"See.\n```{definition}\n```"),
        ):
            with self.subTest(original=original):
                self.assertEqual(remove_history_citations(original), expected)

    def test_what_does_not_close_a_fence(self) -> None:
        for opening, inside, closing in (
            ("```", "~~~", "```"), ("````", "```", "````"),
            ("```", "``` more", "```"), ("~~~ text", "~~", "~~~~  "),
        ):
            code = f"{opening}\n{inside}\nitem [1]\n{closing}\n"
            with self.subTest(opening=opening, inside=inside):
                self.assertEqual(
                    remove_history_citations(f"{code}Value [2]."),
                    f"{code}Value.")

    def test_where_a_fence_stands(self) -> None:
        for text, expected in (
            ("1. Read it [1]:\n\n\t```\n\trows[3]\n\t```\n2. Use it [2].",
             "1. Read it:\n\n\t```\n\trows[3]\n\t```\n2. Use it."),
            ("```rows[3]``` is the last [2].\nThe first is this [1].",
             "```rows[3]``` is the last.\nThe first is this."),
        ):
            with self.subTest(text=text):
                self.assertEqual(remove_history_citations(text), expected)

    def test_keep_fenced_code_and_unclosed_fence(self) -> None:
        text = (
            "Claim [1].\n```python\narray[1] = '[source]'\n```\n"
            "Next [source].\n~~~~text\n[source]\n~~~~~\n"
            "End [2].\n```python\narray[2] = '[source]'"
        )
        expected = (
            "Claim.\n```python\narray[1] = '[source]'\n```\n"
            "Next.\n~~~~text\n[source]\n~~~~~\n"
            "End.\n```python\narray[2] = '[source]'"
        )
        self.assertEqual(remove_history_citations(text), expected)
        self.assertEqual(count_citation_placeholders(text), 1)

    def test_count_only_unresolved_prose_placeholders(self) -> None:
        text = (
            "A [source], B [Sources :], C [src][SOURCE]. "
            "Valid [1], [source 2], [3, 4], [abc] and `[source]`."
        )
        self.assertEqual(count_citation_placeholders(text), 4)
        self.assertEqual(count_citation_placeholders("No citations."), 0)
        self.assertEqual(count_citation_placeholders("[source 1]"), 0)


if __name__ == "__main__":
    unittest.main()
