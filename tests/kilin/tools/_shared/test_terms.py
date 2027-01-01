"""Unit tests for exact-term parsing shared by multiple KíLín tools.

Check deterministic validation of model-produced terms and flexible
literal matching independently of registered tool implementations.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools._shared.terms import (
    MAX_TERMS,
    document_phrase,
    either,
    quoted_terms,
    term_pattern,
    terms_prompt,
    validated_document,
    validated_terms,
)


class TestSharedTerms(unittest.TestCase):
    """Verify exact search terms are grounded in the user's text."""

    def test_quoted_terms_are_distinct_and_bounded(self) -> None:
        """Ignore single quotes and deduplicate repeated phrases.

        """

        self.assertEqual(quoted_terms('"MRI" `MRI` “laser traps”'),
                         ("MRI", "laser traps"))
        terms = " ".join(f'"term{i}"' for i in range(MAX_TERMS + 3))
        self.assertEqual(len(quoted_terms(terms)), MAX_TERMS)

    def test_terms_in_an_answer(self) -> None:
        self.assertEqual(either(["MRI"]), "“MRI”")
        # These would be bold, italic, a source or nothing at all.
        for term in ("__init__", "_low_", "**options", "rows[1]", "<br>",
                     "$x$", "\\cite"):
            with self.subTest(term=term):
                self.assertEqual(either(["low_tide", term]),
                                 f"“low_tide” or `{term}`")
        self.assertEqual(either(["MRI", "EEG"]), "“MRI” or “EEG”")

    def test_term_prompts_include_category_only_when_requested(self) -> None:
        """Construct category extensions without changing basic prompts.

        """

        basic = terms_prompt("Find MRI")
        category = terms_prompt("Find MRI", categories=True)
        self.assertIn('"terms"', basic[1])
        self.assertNotIn('"categories"', basic[1])
        self.assertIn('"categories"', category[1])
        self.assertIn("Find MRI", category[1])

    def test_validated_terms_reject_unwritten_or_malformed_terms(self) -> None:
        """Accept copied terms, reject extraneous model suggestions.

        """

        self.assertEqual(
            validated_terms(
                '{"terms": ["MRI", "missing", "MRI", null]}',
                "Find every MRI mention",
            ),
            ("MRI",),
        )
        self.assertEqual(validated_terms("not JSON", "MRI"), ())
        self.assertEqual(validated_terms('{"terms": "MRI"}', "MRI"), ())

    def test_reply_can_have_other_signs_than_the_message(self) -> None:
        """Accept "Alzheimer's" for "Alzheimer’s", as models write it.

        """

        text = "How often does the O’Hara paper say “Parkinson’s–like”?"
        self.assertEqual(
            validated_terms('{"terms": ["Parkinson\'s-like"]}', text),
            ("Parkinson's-like",),
        )
        self.assertEqual(
            validated_document('{"document": "the O\'Hara paper"}', text),
            "the O'Hara paper",
        )

    def test_document_phrases_are_user_grounded(self) -> None:
        """Validate model-produced document names against question text.

        """

        text = "Count MRI in the Smith paper"
        self.assertEqual(
            validated_document('{"document": "the Smith paper"}', text),
            "the Smith paper",
        )
        self.assertIsNone(
            validated_document('{"document": "the Jones paper"}', text)
        )
        self.assertEqual(document_phrase(text), "the Smith paper")

    def test_flexible_matching_respects_whole_words(self) -> None:
        """Treat spaces or hyphens similarly without substring matches.

        """

        pattern = term_pattern("XYZ2", False, True)
        self.assertIsNotNone(pattern.search("xyz-2"))
        self.assertIsNotNone(pattern.search("XYZ 2"))
        self.assertIsNone(pattern.search("prefixXYZ2suffix"))
        self.assertIsNone(term_pattern("MRI", True, True).search("mri"))

    def _check(self, *cases: tuple[str, str, bool]) -> None:
        """Look for a term, as people type it, in the text of a file."""

        for term, text, found in cases:
            with self.subTest(term=term, text=text):
                match = term_pattern(term, False, True).search(text)
                self.assertEqual(match is not None, found, match)

    def test_term_is_found_with_the_signs_of_a_file(self) -> None:
        self._check(
            ("miller's wheel", "the miller’s wheel", True),
            ("miller’s wheel", "the miller's wheel", True),
            ("its", "it’s late", False),
            ("it's", "its wheel", False),
            ("mill-race", "the mill‑race", True),
            ("Francis-Kaplan", "a Francis–Kaplan runner", True),
            ("mill 5", "mill–5", True),
            ("T2*", "a short T2∗", True),
            ("T2*", "a short T2", False),
            ("~4 kW", "about ∼4 kW", True),
            ("9 °C", "at 9 ◦C", True),
            ("ΔH", "a drop ∆H", True),
            ("0.85", "an efficiency of 0·85", True),
            ("0.85", "stages 0 and 85", False),
            # Letters are never exchanged for a sign.
            ("x", "a gate of 3 × 4 m", False),
        )

    def test_dash_with_a_space_before_it_separates(self) -> None:
        self._check(
            ("mill owner", "the mill – owner unknown", False),
            ("mill owner", "the mill—owner unknown", False),
            ("mill owner", "the mill–\nowner conflict", True),
            ("mill 5", "one mill – 5 owners", False),
            # Between two numbers it means "to".
            ("5-10 m", "a head of 5 – 10 m", True),
            ("5-10 m", "a head of 5 and 10 m", False),
            # Somebody can copy a title with such a dash.
            ("Mills – a survey", "the book Mills – a survey", True),
            ("Mills – a survey", "the book Mills - a survey", True),
            ("Mills – a survey", "the book Mills: a survey", False),
        )

    def test_signs_at_the_ends_belong_to_a_name(self) -> None:
        self._check(
            ("_mill", "self._mill = 1", True),
            ("_mill", "mill = 1", False),
            ("_mill", "self.__mill = 1", False),
            ("__init__", "def __init__(self):", True),
            ("__init__", "init()", False),
            ("mill_", "mill_ = 1", True),
            ("mill_", "mill = 1", False),
            ("mill_", "mill_2 = 1", False),
            ("--mill", "run --mill 5", True),
            ("--mill", "run –mill 5", False),
            ("-m", "run –m 5", True),
            ("-m", "5 m", False),
            ("pre-", "a pre-war mill", True),
            ("pre-", "a pre war mill", False),
        )

    def test_minus_belongs_to_a_number(self) -> None:
        self._check(
            ("-0.4", "a slope of −0.4", True),
            ("−0.4", "a slope of -0.4", True),
            ("-0.4", "a slope of ‑0.4", True),
            ("-0.4", "a slope of 0.4", False),
            ("r = -0.4", "with r = −0.4", True),
            ("r = -0.4", "with r = 0.4", False),
            ("-4", "stages 1–4", False),
            ("0.4", "a slope of −0.4", True),
            # Elsewhere a hyphen says as much as a space.
            ("COVID-19", "COVID 19", True),
        )

    def test_word_is_found_across_the_end_of_a_line(self) -> None:
        self._check(
            ("waterwheel", "a water-\nwheel", True),
            ("waterwheel", "a water-\n\n  wheel", True),
            ("offset", "an of-\nfset wheel", True),
            ("waterwheel", "a wa\u00ad\nter\u00adwheel", True),
            ("waterwheel", "a water\nwheel", False),
            ("waterwheel", "a water-wheel", False),
            ("water-wheel", "a water-\nwheel", True),
            ("wheel", "wheelhouse", False),
            ("12", "gates 1-\n2", False),
        )

    def test_joined_letters_are_found_in_any_file(self) -> None:
        """Find "efficient" in text that was copied from a PDF.

        """

        for text in ("eﬃcient", "eﬀicient", "efﬁcient", "ef-\nﬁcient"):
            self._check(("efficient", text, True))
        self._check(("deficient", "an eﬃcient wheel", False))
        for term, found in (("fine", True), ("Fine", False), ("FINE", False)):
            with self.subTest(term=term):
                pattern = term_pattern(term, True, True)
                self.assertEqual(bool(pattern.search("a ﬁne wheel")), found)
        self._check(("FINE", "a ﬁne wheel", True))

    def test_sign_alone_can_be_a_term(self) -> None:
        self._check(
            ("-", "in 1–4", True), ("-", "in 14", False),
            ("–", "in 1-4", False), ("–", "in 1–4", True), ("_", "a b", False),
        )


if __name__ == "__main__":
    unittest.main()
