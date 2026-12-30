"""Check that every entry in the table of publishers' lines can be used.

These tests run after an entry is added. They tell which one is not right, not
whether the line looks like this in the paper.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import re
import unittest

from kilin.sources.pdf_marks.table import NOTICES

# A paper with the page of its PDF.
_SEEN = re.compile(r"10\.\d{4,5}/\S+, page \d+")
# What authors write at the upper and lower end of a page.
_TEXTS = (
    "Downloaded files were kept for a year.",
    "The tide tables were downloaded from the harbour office on 3 May.",
    "Downloaded from the archive",
    "2. Methods",
    "17",
    "Copyright",
    "© 2026",
    "In 1998 the harbour was closed. All rights reserved for the town "
    "were sold.",
    "The author manuscript is available in the library of the harbour.",
    "Authorized boats are limited to twelve.",
    "J Tides 12, 345 (2026) doi:10.1000/tides.12",
    "bioRxiv preprint doi: https://doi.org/10.1101/0000",
    "1234567890",
    "The article is in press",
    "Submit your manuscript to www.example.com before May",
    "© 20 boats, all rights reserved",
    "(page 12)",
)


class TestTable(unittest.TestCase):

    def test_each_example_has_its_entry(self) -> None:
        """Expect no other entry to take the line."""

        for notice in NOTICES:
            with self.subTest(pattern=notice.pattern):
                self.assertEqual([
                    other for other in NOTICES
                    if re.fullmatch(other.pattern, notice.example)
                ], [notice])

    def test_entry_names_a_paper_and_a_page(self) -> None:
        for notice in NOTICES:
            with self.subTest(seen=notice.seen):
                self.assertRegex(notice.seen, rf"\A{_SEEN.pattern}\Z")

    def test_example_is_one_line_with_single_spaces(self) -> None:
        for notice in NOTICES:
            with self.subTest(example=notice.example):
                self.assertEqual(notice.example,
                                 " ".join(notice.example.split()))

    def test_text_of_authors_has_no_entry(self) -> None:
        """Look for the whole line, not for some of its words."""

        for text in _TEXTS:
            with self.subTest(text=text):
                self.assertEqual([
                    notice.pattern for notice in NOTICES
                    if re.fullmatch(notice.pattern, text)
                ], [])


if __name__ == "__main__":
    unittest.main()
