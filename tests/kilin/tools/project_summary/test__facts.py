"""Test which texts of a project report the original passages confirm.

Most texts are table values that Qwen3-8B wrote in the system tests, 120 Q6 and
150 Q12, with the passages of their papers. No model is called.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools.project_summary._facts import (
    confirm, plain_text, source_passage,
)

PAPER_A = """## Methods
ALDER uses a 37 ms exposure and 520 nm illumination. Each acquisition contains
240 frames. CALIBRATION was measured with a fixed fluorescent bead in five
independent sessions. The authors reported a 1.8 micrometer mean drift with
feedback and 3.6 micrometers without feedback.
"""
PAPER_B = """## Methods
BIRCH uses a 52 ms exposure and 635 nm illumination. Each acquisition contains
180 frames. CALIBRATION used ten independent sessions with a fixed reference
target. Mean drift was 2.4 micrometers with feedback.
"""
PAPER_C = """# Study C: CEDAR independent measurement
Synthetic scientific fixture; all data are fictional.
## Methods
CEDAR used an 81 ms exposure with 405 nm illumination and 90 frames.
CALIBRATION used three sessions. No feedback controller was tested.
The independent study reports no maintenance interval or temperature.
"""
STUDY_A = """Results and uncertainty
The medians were therefore 3.6 and 1.8 micrometres, with ranges 2.8 to 4.4 and
1.2 to 2.4 micrometres respectively. Every pair improved in this small
constructed data set. The median was reduced by 50 percent. The apparent drift
is the largest displacement after correction.
"""
STUDY_B = (
    """Materials and preparation
The fictional NOVA-12 image generator produced 24 independent recordings,
with twelve recordings per exposure condition. Each recording contained one
fixed fluorescent bead and 100 frames of size 128 by 128 pixels.
""",
    """Reported procedure
Use the first frame's sum as the recording's reference intensity. Define
retained signal as 100 times the normalized intensity in frame 100. This is a
synthetic analysis description, not an experimental instruction.
""",
    """Results
The median was 84 percent and the range was 78 to 90 percent in the 10 ms
group. The difference between group medians was 23 percentage points.
""",
)
# The question's own words: the columns of the literature table.
ASKED = {"aim", "metho", "data", "main", "findi", "repor", "origi", "resea"}


def _confirm(text, *passages, ignored=frozenset(ASKED)):
    """Compare a text with passages of one file."""

    return confirm(
        text, [source_passage(1, passage) for passage in passages], ignored
    )


class TestConfirmedTexts(unittest.TestCase):
    """Accept what the model wrote as far as the document says it."""

    def test_quotes_are_accepted_as_they_are(self) -> None:
        for text in (
            "BIRCH uses a 52 ms exposure and 635 nm illumination.",
            "240 frames",
            # Over a line break.
            "measured with a fixed fluorescent bead in five independent "
            "sessions",
        ):
            with self.subTest(text=text):
                self.assertEqual(_confirm(text, PAPER_A, PAPER_B),
                                 (text, (1,)))
        # PDF text: ligatures, and a word divided at the end of a line.
        self.assertEqual(
            _confirm("The first significant peak",
                     "The \ufb01rst signi\ufb01-\ncant peak is at 1521."),
            ("The first significant peak", (1,)),
        )

    def test_recorded_summaries(self) -> None:
        """Accept KíLín's own summaries of what the papers say."""

        for text, passages in (
            ("The study used a fictional image generator, NOVA-12, to "
             "produce synthetic recordings. Each recording contained one "
             "fixed fluorescent bead and 100 frames of size 128 by 128 "
             "pixels. The retained signal was calculated by normalizing the "
             "intensity of the 100th frame relative to the first frame.",
             STUDY_B),
            ("The median apparent drift was reduced from 3.6 micrometres to "
             "1.8 micrometres after correction, with a 50 percent reduction "
             "in the median.", (STUDY_A,)),
            ("The study aims to present a synthetic scientific fixture with "
             "fictional data.", (PAPER_C,)),
        ):
            with self.subTest(text=text):
                self.assertEqual(_confirm(text, *passages), (text, (1,)))

    def test_invented_endings_are_cut(self) -> None:
        """Keep the finding, and leave out the model's interpretation."""

        for text, kept, passage in (
            ("The authors reported a 1.8 micrometer mean drift with feedback "
             "and 3.6 micrometers without feedback, indicating the "
             "importance of feedback mechanisms in maintaining calibration "
             "accuracy.",
             "The authors reported a 1.8 micrometer mean drift with feedback "
             "and 3.6 micrometers without feedback\u2026", PAPER_A),
            ("The calibration process showed a mean drift of 2.4 "
             "micrometers, indicating the system's stability under "
             "controlled conditions.",
             "The calibration process showed a mean drift of 2.4 "
             "micrometers\u2026", PAPER_B),
            ("The study reports no maintenance interval or temperature, "
             "indicating a lack of detailed operational parameters.",
             "The study reports no maintenance interval or temperature"
             "\u2026", PAPER_C),
            # A whole sentence without support ends the text as well.
            ("Each acquisition contains 180 frames. The method is robust in "
             "clinical practice. Mean drift was 2.4 micrometers.",
             "Each acquisition contains 180 frames\u2026", PAPER_B),
        ):
            with self.subTest(text=text):
                self.assertEqual(_confirm(text, passage), (kept, (1,)))

    def test_long_sentence_does_not_carry_an_invented_clause(self) -> None:
        text = (
            "CALIBRATION was measured with a fixed fluorescent bead in five "
            "independent sessions, with a mean drift of 1.8 micrometers with "
            "feedback"
        )
        self.assertEqual(_confirm(text, PAPER_A), (text, (1,)))
        for added in (
            " which outperforms previous approaches in clinical practice.",
            " and demonstrates robust accuracy across patient populations.",
        ):
            with self.subTest(added=added):
                self.assertEqual(_confirm(text + added, PAPER_A), (
                    "CALIBRATION was measured with a fixed fluorescent bead "
                    "in five independent sessions\u2026", (1,),
                ))

    def test_a_restriction_is_not_cut(self) -> None:
        """Refuse a text that would lose its own reservation."""

        start = "The mean drift with feedback was 2.4 micrometers"
        self.assertEqual(_confirm(f"{start}.", PAPER_B)[1], (1,))
        for ending in (", but only in selected patient groups.",
                       ", although clinical relevance is unknown."):
            with self.subTest(ending=ending):
                self.assertEqual(_confirm(start + ending, PAPER_B), ("", ()))

    def test_statement_the_paper_does_not_make(self) -> None:
        """Refuse the aim that the model made up for paper_b.md."""

        self.assertEqual(_confirm(
            "The study aims to calibrate the BIRCH imaging system using a "
            "fixed reference target and assess the system's performance "
            "under controlled conditions.", PAPER_B,
        ), ("", ()))


class TestFacts(unittest.TestCase):
    """Refuse a summary with a wrong number, unit or name."""

    TEXT = ("BIRCH calibration had ten independent sessions and a mean drift "
            "of 2.4 micrometers with feedback")

    def test_numbers_units_and_names(self) -> None:
        self.assertEqual(_confirm(self.TEXT, PAPER_B)[1], (1,))
        for right, wrong in (
            ("2.4", "4.2"), ("2.4", "24"), ("2.4", "-2.4"), ("2.4", "2.4%"),
            ("ten", "12"), ("ten", "eleven"),
            ("2.4 micrometers", "2.4 millimeters"),
            ("2.4 micrometers", "2.4 million micrometers"),
            ("of 2.4 micrometers", "in seconds"),
            ("BIRCH", "ALDER"), ("calibration", "calibration in MATLAB"),
            ("calibration", "calibration by GPT-4"),
            ("calibration", "Raman calibration"),
        ):
            with self.subTest(wrong=wrong):
                self.assertEqual(
                    _confirm(self.TEXT.replace(right, wrong), PAPER_B),
                    ("", ()),
                )

    def test_spellings_of_one_value(self) -> None:
        """Compare what a value says, also in the text of a PDF."""

        source = ("Plants were grown at 21oC with 16 h light. Raman spectra "
                  "were acquired at 785nm for 10 s, at 1521 cm\u22121 and "
                  "with 5 mW, on 240 image frames of ten leaves.")
        for text, supported in (
            ("Plants were grown at 21 \u00b0C with light for 16h", True),
            ("Plants were grown at 21 degrees Celsius with light", True),
            ("Plants were grown at 21 \u00b0F with light", False),
            ("Raman spectra were acquired at 785 nm for 10 seconds", True),
            ("Raman spectra were acquired at 785 nm for 10 minutes", False),
            ("Raman spectra were acquired at 1521 cm-1", True),
            ("Raman spectra were acquired with 5 MW", False),
            ("Raman spectra were acquired on 240 frames", True),
            ("Raman spectra were acquired on 240 fluorescent frames", True),
            ("Raman spectra were acquired on 10 leaves", True),
            ("Raman spectra were acquired on 10 frames", False),
        ):
            with self.subTest(text=text):
                self.assertEqual(bool(_confirm(text, source)[1]), supported)
        for text in ("medians of 3.6 micrometres and of 1.8 \u03bcm",
                     "medians of 3.6 to 1.8 micrometers"):
            with self.subTest(text=text):
                self.assertEqual(_confirm(text, STUDY_A), (text, (1,)))

    def test_numbers_in_words(self) -> None:
        for text, supported in (
            ("CALIBRATION used three independent sessions", True),
            ("CALIBRATION used five independent sessions", False),
            ("CALIBRATION used two independent sessions", False),
            # The writer counts what the paper lists.
            ("CEDAR used two settings: exposure and illumination", True),
        ):
            with self.subTest(text=text):
                self.assertEqual(bool(_confirm(text, PAPER_C)[1]), supported)

    def test_facts_must_stand_together(self) -> None:
        """Do not combine values and words of different passages."""

        text = "The median was 84 percent in 100 frames of the recordings"
        self.assertEqual(_confirm(text, *STUDY_B), ("", ()))
        self.assertEqual(_confirm(text, "".join(STUDY_B))[1], (1,))

    def test_percent_and_comparisons(self) -> None:
        source = ("The corrected median drift was reduced by 50 percent in "
                  "paired recordings (p < 0.05).")
        for text, supported in (
            ("Paired recordings had a corrected drift reduced by 50%", True),
            ("A 50% reduction of the corrected drift in recordings", True),
            ("Paired recordings had a corrected drift reduced, p < 0.05",
             True),
            ("Paired recordings had a corrected drift reduced, p > 0.05",
             False),
            ("Paired recordings had a corrected drift reduced by 50", False),
        ):
            with self.subTest(text=text):
                shown, _ = _confirm(text, source)
                self.assertEqual(shown == text, supported)

    def test_names(self) -> None:
        source = ("Raman spectra of phyA-211 were clustered by two VAE models "
                  "(3D) by Anna Volpe1,2 at 5 mW.")
        for text, supported in (
            ("Clustered spectra from Raman-based models", True),
            ("Clustered spectra by two VAEs", True),
            ("Clustered spectra of 3D models", True),
            ("Clustered spectra of models by Volpe", True),
            ("Clustered spectra of phyA-211 models", True),
            ("Clustered spectra from Raman-SERS models", False),
            ("Clustered spectra of 2D models", False),
            ("Clustered spectra of models by Volta", False),
            ("Clustered spectra of phyB-211 models", False),
            # The number of a name is no value.
            ("Clustered spectra of 211 models", False),
            ("Clustered spectra of models in 211", False),
        ):
            with self.subTest(text=text):
                self.assertEqual(bool(_confirm(text, source)[1]), supported)

    def test_short_texts_must_be_quotes(self) -> None:
        for text, supported in (
            ("Mean drift", True), ("Drift target", False),
            ("FraudData", False), ("999 million images", False), ("", False),
            ("The study", False),
            # A number is checked by itself, and counts like a word.
            ("The exposure takes 52 ms", False),
            ("The drift mean is 2.4 micrometers", True),
        ):
            with self.subTest(text=text):
                self.assertEqual(bool(_confirm(text, PAPER_B)[1]), supported)

    def test_words_of_the_question_do_not_count(self) -> None:
        """Compare what the text adds to the question's own words."""

        text = ("Background document on calibration terminology, not "
                "reporting original research.")
        source = ("# Background on calibration terminology\nSynthetic "
                  "background fixture; it is not a research paper.")
        self.assertEqual(_confirm(text, source), (text, (1,)))
        self.assertEqual(_confirm(text, source, ignored=()), ("", ()))
        # "main" is a column word, "maintenance" is not.
        self.assertEqual(_confirm(
            "The study reports no maintenance interval or temperature",
            PAPER_C.replace("maintenance interval", "servicing period"),
        ), ("", ()))

    def test_sources_of_several_files(self) -> None:
        """Name every file that supports a sentence."""

        passages = [source_passage(3, PAPER_A), source_passage(5, PAPER_B)]
        text = ("ALDER uses a 37 ms exposure and 520 nm illumination. BIRCH "
                "uses a 52 ms exposure and 635 nm illumination.")
        self.assertEqual(confirm(text, passages), (text, (3, 5)))
        # The parts of an ellipsis belong to one passage.
        self.assertEqual(confirm(
            "ALDER uses a 37 ms exposure ... BIRCH uses a 52 ms exposure",
            passages,
        ), ("", ()))


class TestOpposites(unittest.TestCase):
    """Refuse common ways to turn a finding around."""

    def test_negation_that_only_one_has(self) -> None:
        source = ("Stability and generalization were not tested. The filter "
                  "didn't improve the accuracy of the segmentation. The "
                  "groups were not separately analyzed. Grant no. 5 paid for "
                  "the filter of the segmentation groups.")
        for text, supported in (
            ("Stability and generalization of the filter were not tested",
             True),
            ("No stability or generalization of the filter was tested", True),
            ("Stability and generalization of the filter were tested", False),
            ("The filter did not improve the segmentation accuracy", True),
            ("The filter improved the segmentation accuracy", False),
            ("The segmentation groups were analyzed", False),
            # "No." can be a number.
            ("The filter of the segmentation groups was paid", True),
        ):
            with self.subTest(text=text):
                self.assertEqual(bool(_confirm(text, source)[1]), supported)
        self.assertEqual(_confirm(
            "A feedback controller was tested in three CEDAR sessions",
            PAPER_C,
        ), ("", ()))

    def test_increased_is_not_reduced(self) -> None:
        text = "The median drift was reduced by 50 percent after correction"
        self.assertEqual(_confirm(text, STUDY_A), (text, (1,)))
        wrong = text.replace("reduced", "increased")
        self.assertEqual(_confirm(wrong, STUDY_A), ("", ()))
        # Another passage about the same thing does not change that.
        other = "The median drift increased after heating of the stage."
        self.assertEqual(_confirm(wrong, STUDY_A, other), ("", ()))
        # No passage says anything about the direction.
        neither = STUDY_A.replace("reduced by", "changed by")
        self.assertEqual(_confirm(text, neither), ("", ()))
        self.assertEqual(
            _confirm(text, neither, "Correction reduced the median drift."),
            (text, (1,)),
        )

    def test_support_is_not_contradiction(self) -> None:
        source = ("The comparison supports the correction for this "
                  "controlled synthetic data set.")
        self.assertEqual(_confirm(source, source)[1], (1,))
        self.assertEqual(
            _confirm(source.replace("supports", "contradicts"), source),
            ("", ()),
        )


class TestPlainText(unittest.TestCase):

    def test_meaning_of_numbers_is_kept(self) -> None:
        for text, expected in (
            ("Loss was \u22123 %, p \u2264 0.05.", "loss was -3% p <= 0.05"),
            ("advan-\ntage", "advantage"),
            ("signi\ufb01cant", "significant"),
            ("at 29oC and 29 \u00b0C", "at 29 c and 29 c"),
        ):
            with self.subTest(text=text):
                self.assertEqual(plain_text(text), expected)


if __name__ == "__main__":
    unittest.main()
