"""Test bounded passage citation parsing across document tools.

Ranges, malformed markers and large numbers are deterministic and require
no model backend or source files.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools._shared.citations import (
    inspect_citations, link_worded_citations,
)


class TestCitationValidation(unittest.TestCase):
    """Check the shared citation parser's strict evidence boundaries."""

    def test_single_numbers_lists_and_ranges(self) -> None:
        """Accept mixed formats without duplicating passage numbers.

        """

        report = inspect_citations("Evidence [2], [1, 3-5], [4–6]", 6)
        self.assertEqual(report.valid, frozenset(range(1, 7)))
        self.assertEqual(report.invalid_numbers, ())
        self.assertEqual(report.invalid_groups, ())

    def test_mixed_valid_number_and_invalid_range(self) -> None:
        """Retain independent references without accepting invalid ranges.

        """

        report = inspect_citations("Evidence [1, 3-9] and [2]", 3)
        self.assertEqual(report.valid, frozenset({1, 2}))
        self.assertEqual(report.invalid_numbers, ())
        self.assertEqual(report.invalid_groups, ("3-9",))

    def test_missing_individual_numbers_remain_numeric(self) -> None:
        """Keep the established numeric invalid-citations contract.

        """

        report = inspect_citations("[0] and [4, 9] and [9]", 3)
        self.assertEqual(report.valid, frozenset())
        self.assertEqual(report.invalid_numbers, (0, 4, 9))
        self.assertEqual(report.invalid_groups, ())

    def test_invalid_answer_citations(self) -> None:
        """Distinguish invalid numbers, missing citations and ranges."""

        report = inspect_citations("Found [2], [3, 9]", 3)
        self.assertEqual(report.invalid_numbers, (9,))
        self.assertEqual(report.valid, frozenset({2, 3}))
        report = inspect_citations("No citations", 2)
        self.assertEqual(report.invalid_numbers, ())
        self.assertEqual(report.valid, frozenset())
        self.assertEqual(report.invalid_groups, ())
        report = inspect_citations("Found [3-9]", 3)
        self.assertEqual(report.invalid_numbers, ())
        self.assertEqual(report.invalid_groups, ("3-9",))
        self.assertEqual(report.valid, frozenset())

    def test_oversized_reversed_and_zero_ranges(self) -> None:
        """Never partially admit an out-of-range or reversed span.

        """

        report = inspect_citations(
            "[1-1000000000] [9-2] [0-2] [1-101]", 500
        )
        self.assertEqual(report.valid, frozenset())
        self.assertEqual(
            report.invalid_groups,
            ("1-1000000000", "9-2", "0-2", "1-101"),
        )

    def test_malformed_parts_and_unrelated_brackets(self) -> None:
        """Report numeric citation syntax errors but ignore prose tags.

        """

        report = inspect_citations(
            "[ref] [1, nope] [2--3] [3;4] [4,]", 5
        )
        self.assertEqual(report.valid, frozenset({1, 4}))
        self.assertEqual(
            report.invalid_groups, ("nope", "2--3", "3;4", "(empty)")
        )

    def test_enormous_identifiers_have_bounded_diagnostics(self) -> None:
        """Avoid large integer conversion and diagnostic allocation.

        """

        huge = "9" * 12000
        report = inspect_citations(f"[{huge}] [1-{huge}]", 2)
        self.assertEqual(report.valid, frozenset())
        self.assertEqual(report.invalid_numbers, ())
        self.assertEqual(len(report.invalid_groups), 2)
        self.assertTrue(all(len(part) <= 83 for part in
                            report.invalid_groups))

    def test_invalid_passage_count_is_rejected(self) -> None:
        """Keep the parser independent of invalid caller configuration.

        """

        for count in (-1, True, 1.0):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    inspect_citations("[1]", count)


class TestWordedCitations(unittest.TestCase):
    """Link the passages that an answer names with the word "citation"."""

    def _check(self, answer, available, expected, linked=1) -> None:
        self.assertEqual(
            link_worded_citations(answer, available), (expected, linked)
        )

    def test_recorded_answers_without_a_link(self) -> None:
        """Link the answers to 130 Q2, 130 Q6 and 250 Q3."""

        for answer, available, before, after in (
            (
                "The maintenance interval for ALDER is reported as 14 days "
                "in the linked supplement. This is stated in the shared "
                "supplement, which is linked to both Studies A and B. The "
                "maintenance interval is explicitly mentioned as being "
                "shared between ALDER and BIRCH. \n\nCitation: 10",
                {1, 3, 4, 5, 6, 7, 9, 10, 11},
                "Citation: 10", "Citation: [10]",
            ),
            (
                "Using only paper_a.md and its currently linked supplement, "
                "the acquisition temperature is stated as 22 degrees "
                "Celsius. This information is found in the supplement_a.md, "
                "which is linked to paper_a.md. The specific citation is: "
                "citation 4: supplement_a.md | Section: Supplementary "
                "acquisition conditions for Study A | Lines 1-6. The "
                "paper_a.md references this temperature in its section on "
                "limitations, citing the supplement as the source. There "
                "are no other statements about the acquisition temperature "
                "in the examined material.",
                {3, 4},
                "citation 4: supplement_a.md", "citation [4]: supplement_a.md",
            ),
            (
                "The examined material states that the frame count for "
                "IRIS-29 is 240, as indicated in the provided notes. This "
                "information is directly cited from the ocr_pages.pdf "
                "document. \n\nCitation: 3 (ocr_pages.pdf | Page 4 | Lines "
                "1-4 | OCR)",
                {3},
                "Citation: 3 (", "Citation: [3] (",
            ),
        ):
            with self.subTest(before=before):
                self.assertEqual(answer.count(before), 1)
                self._check(answer, available, answer.replace(before, after))

    def test_recorded_answers_with_a_link_stay(self) -> None:
        """Leave a copied location alone if its number is linked already."""

        for answer in (
            # 150 Q1 with 0.1.0b3, and 130 Q6 with 0.1.0b4 at 068b3df.
            "described as [3] (source coordinates: citation 3: paper_a.md | "
            "Section: Limitations | Lines 9-12).",
            "the acquisition temperature is described in the linked "
            "supplement [3] (source coordinates: citation 3: paper_a.md | "
            "Section: Limitations | Lines 9-12).",
            # "Citation 12" is the paper's own reference here.
            "Citation 12 refers to Smith et al. (2019) [7].",
        ):
            with self.subTest(answer=answer):
                self._check(answer, range(1, 20), answer, 0)

    def test_forms_of_worded_citations(self) -> None:
        """Read lists, ranges and markup, on one line only."""

        for answer, expected in (
            ("It is 37 ms (citation 2).", "It is 37 ms (citation [2])."),
            ("**Citation:** 10", "**Citation:** [10]"),
            ("Citations: 2, 3", "Citations: [2, 3]"),
            ("CITATION NUMBERS: 2 and 3.", "CITATION NUMBERS: [2, 3]."),
            ("citations 2, 3, and 5-7", "citations [2, 3, 5-7]"),
            ("Citation: 2; citation: 3", "Citation: [2]; citation: [3]"),
        ):
            with self.subTest(answer=answer):
                self._check(answer, range(1, 11), expected,
                            expected.count("["))

    def test_other_numbers_stay(self) -> None:
        """Do not take other numbers for passages."""

        for answer in (
            "Citation: 9",                           # Not given to the model.
            "Citations: 2 and 9",                    # One of them was not.
            "Citations: 2-9",
            "There are 3 citations.",
            "Citations: 3 % more, and citation 3% rose.",
            "The citation 2.5 is no passage.",
            "The citation 3rd in the list.",
            "Citations:\n1. Smith et al.",           # A list on new lines.
            "Cells were used at passage 3.",         # A cell culture.
            "Light source 2 has 520 nm.",
            "See `citation 3` and ```\ncitation 2\n```.",
        ):
            with self.subTest(answer=answer):
                self._check(answer, {1, 2, 3}, answer, 0)
        self._check("Citation: 3", (), "Citation: 3", 0)

    def test_only_the_visible_answer_is_read(self) -> None:
        """Ignore numbers in the thinking, and leave it unchanged."""

        self._check(
            "<think>Note [3], citation 3.</think>\n\n240. Citation: 3",
            {3},
            "<think>Note [3], citation 3.</think>\n\n240. Citation: [3]",
        )


if __name__ == "__main__":
    unittest.main()
