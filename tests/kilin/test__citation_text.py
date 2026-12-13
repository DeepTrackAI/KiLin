"""Test citation isolation without model calls or retrieval."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin._citation_text import (
    count_citation_placeholders,
    remove_history_citations,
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
            ("A [1].\nB [2].", "A.\nB."),
            ("", ""),
        )
        for original, expected in fixtures:
            with self.subTest(original=original):
                self.assertEqual(remove_history_citations(original), expected)
                self.assertEqual(remove_history_citations(expected), expected)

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
