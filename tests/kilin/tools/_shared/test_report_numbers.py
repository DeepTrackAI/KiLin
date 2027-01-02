"""Find the numbers of a report that its document does not contain.

The sentences come from reports that Qwen3-8B wrote, and from small variants
of them. No model is needed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools._shared.report_numbers import DocumentNumbers

# study_plan.md of experiment 216, a plan without results.
PLAN = (
    "Fluorescent polystyrene particles with a diameter of 200 nm are "
    "followed in three solutions: water, water with 20 % glycerol, and water "
    "with 10 % of the polymer Ficoll 70.",
    "Twelve samples are planned, four of each solution. Each sample is "
    "recorded three times, at different places.",
    "The particles are imaged in a fluorescence microscope with a 20x "
    "objective with a numerical aperture of 0.75. The camera has 2048 x 2048 "
    "pixels of 6.5 \u00b5m. One recording lasts 100 seconds.",
    "The diffusion coefficient is obtained from the mean squared "
    "displacement between 0.1 and 1 second. A difference of 10 % between two "
    "solutions should be detectable.",
)


class TestDocumentNumbers(unittest.TestCase):
    """Compare numbers by value, with few false alarms."""

    def missing(self, text: str, *document: str) -> tuple[str, ...]:
        """Return the numbers of a text that the document does not have."""

        return DocumentNumbers(document or PLAN).missing(text)

    def test_recorded_inventions_are_found(self):
        for text, expected in (
            # Findings of a plan that has none.
            ("In water, the average diffusion coefficient was 1.2 \u00d7 "
             "10\u207b\u2079 m\u00b2/s, while in 20% glycerol and 10% Ficoll "
             "70, it was 0.9 \u00d7 10\u207b\u2079 m\u00b2/s and 0.8 \u00d7 "
             "10\u207b\u2079 m\u00b2/s, respectively [5].",
             ("1.2", "0.9", "0.8")),
            ("In water, the diffusion coefficient was measured at 1.2 \u00d7 "
             "10\u207b\u2079 m\u00b2/s, while in 20% glycerol, it dropped to "
             "0.6 \u00d7 10\u207b\u2079 m\u00b2/s.", ("1.2", "0.6")),
        ):
            with self.subTest(text=text[:40]):
                self.assertEqual(self.missing(text), expected)

    def test_recorded_true_sentences_have_none(self):
        for text in (
            "Twelve samples were planned, with four samples for each "
            "solution, and each sample was recorded three times [3].",
            "Imaging was conducted using a fluorescence microscope with a "
            "20x objective and a numerical aperture of 0.75, with a camera "
            "featuring 2048 \u00d7 2048 pixels, each 6.5 \u00b5m in size [4].",
            "The diffusion coefficient is calculated from the mean squared "
            "displacement between 0.1 and 1 second [5], [6].",
            "12 samples of 0.2 \u00b5m particles.",
            "",
        ):
            with self.subTest(text=text[:40]):
                self.assertEqual(self.missing(text), ())

    def test_each_number_once_as_written(self):
        self.assertEqual(
            self.missing("From 1,250 to 33.0, then 1,250 and 47%."),
            ("1,250", "33.0", "47"),
        )

    def test_the_same_value_in_another_form_is_known(self):
        for document, text in (
            ("34,003 cells", "34003 cells"),
            ("34003 cells", "34,003 or 34 003 or 34\u202f003 cells"),
            ("34 003 cells", "34,003 cells"),
            ("0,75 mm", "0.75 mm"),
            ("0\u00b775 mm", "0.75 mm"),
            ("0.750 mm", "0.75 mm"),
            ("version 0.1.0", "version 0.1.0"),
            ("twenty-four hours and fifty mice", "24 hours, 50 mice"),
            ("Eleven days", "11 days"),
            ("a value of 14.\n97 kg", "a value of 14.97 kg"),
            ("in 2021 100 samples", "in 2021, 100 samples"),
            ("1.024.000 users", "1024000 users"),
        ):
            with self.subTest(document=document):
                self.assertEqual(self.missing(text, document), ())

    def test_rounded_numbers_are_known(self):
        self.assertEqual(self.missing("about 15 kg", "14.97 kg"), ())
        self.assertEqual(self.missing("about 1,200", "1,187 cells"), ())
        self.assertEqual(self.missing("a mean of 3.4", "3.4449"), ())
        # One digit alone would fit too many numbers.
        self.assertEqual(self.missing("about 0.8", "0.75"), ("0.8",))
        self.assertEqual(self.missing("about 20", "18.6"), ("20",))
        self.assertEqual(self.missing("a mean of 3.5", "3.4449"), ("3.5",))

    def test_shares_and_units_are_known(self):
        self.assertEqual(self.missing("45 % of them", "0.45"), ())
        self.assertEqual(self.missing("45 percent", "a share of 0.451"), ())
        self.assertEqual(self.missing("a share of 0.45", "45 %"), ())
        self.assertEqual(self.missing("0.25 s", "250 ms"), ())
        self.assertEqual(self.missing("2,500 nm", "2.5 \u00b5m"), ())
        self.assertEqual(self.missing("45 of them", "0.45"), ("45",))
        self.assertEqual(self.missing("3.7 cm", "37 mm"), ("3.7",))

    def test_small_whole_numbers_count_the_text(self):
        self.assertEqual(self.missing("The 5 parts have 10 steps."), ())
        self.assertEqual(self.missing("It fell by 5 %."), ("5",))
        self.assertEqual(self.missing("There are 11 steps."), ("11",))

    def test_places_names_and_exponents_are_left_alone(self):
        for text in (
            "As shown [12], [13, 14], [15\u201317] and [18; 19].",
            "See passages 15 and 16, or notes 17-19.",
            "15. First\n- 16) second",
            "The cells H37 and MCF10A in CO\u2082 of type\u00b9\u2075",
            "2 \u00d7 10\u00b2\u00b9, 10^21, 10^{-21}, 10^\u221221 and "
            "10<sup>21</sup>",
        ):
            with self.subTest(text=text[:30]):
                self.assertEqual(self.missing(text), ())

    def test_the_factor_of_a_percentage_is_left_alone(self):
        for text in (
            "((dough \u2212 loaf) / dough) \u00d7 100, both in grams",
            "Lent books are given as lent / all * 100.",
            "Share of late returns = late / returned \u00d7 100 %",
            r"$L = \frac{lent}{all} \times 100$",
            r"\[ \left(1 - \frac{loaf}{dough}\right) \cdot 100\% \]",
            "(all \u2212 lent) / all \u00b7 100 = share on the shelf",
            "(all \u2212 lent) / all \u22c5 100",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.missing(text, "no number"), ())

    def test_other_hundreds_are_found(self):
        for text, expected in (
            ("The library lent 100 books.", "100"),
            ("The number of visitors rose to 100.", "100"),
            ("Each loaf got 3 \u00d7 100 ml of water.", "100"),
            ("Labels of 100 \u00d7 100 pixels", "100"),
            ("We used 2 * 100 g of flour.", "100"),
            ("**100** visitors", "100"),
            ("2 \u00d7 100.5 g", "100.5"),
            ("2 \u00d7 1000 g", "1000"),
            ("3 \u00d7 100 000 books", "100"),
            ("lent / all \u00d7 85", "85"),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.missing(text, "no number"), (expected,))

    def test_a_document_without_numbers(self):
        numbers = DocumentNumbers([])
        self.assertEqual(numbers.missing("In 3 of 42 cases"), ("42",))
        self.assertEqual(numbers.missing("No numbers"), ())

    def test_texts_can_be_read_only_once(self):
        numbers = DocumentNumbers(text for text in ("37 ms", "41 ms"))
        self.assertEqual(numbers.missing("37, 41 and 43"), ("43",))
        self.assertEqual(numbers.missing("37, 41 and 43"), ("43",))


if __name__ == "__main__":
    unittest.main()
