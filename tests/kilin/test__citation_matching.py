"""Test the citations that KíLín adds to an answer or corrects in a note.

The answers and passages are those of the system tests. No model is called.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import re
import unittest

from kilin._citation_matching import (
    add_missing_citations, citation_start, matching_passages,
    remove_passage_list, remove_settled_citations, statement_terms,
)
from kilin._citation_text import remove_history_citations
from kilin.rag import Evidence


def _passage(
    citation: int, path: str, text: str, section: str | None = None
) -> Evidence:
    """Create one evidence passage."""

    return Evidence(citation, Path(path), 1, 9, None, text, section=section)


# 110 Q3.
CONDITIONS_EVIDENCE = (
    _passage(1, "supplement.txt", (
        "Synthetic supplementary methods\nThe authors used a 520 nm source "
        "and a fixed fluorescent fiducial. Samples were randomized across the "
        "two conditions. No blinding procedure is described. The calibration "
        "was performed on a single instrument. No additional organisms or "
        "instruments were tested. All data in this document are fictional.\n"
    )),
    _passage(2, "manuscript.txt", (
        "Synthetic submission for testing a reviewing assistant\nThe authors "
        "describe a microscopy stabilization method. They report five "
        "independent samples in each of two conditions, with 60 seconds of "
        "imaging per sample. They report mean drift of 1.8 micrometers with "
        "feedback and 3.6 micrometers without feedback. They state that the "
        "results were obtained on fixed samples only. They do not report a "
        "confidence interval or a hypothesis test. The authors claim that "
        "feedback improved stability in this particular experiment. All data "
        "in this document are fictional.\n"
    )),
)
CONDITIONS = (
    "Manuscript.txt reports that there were five independent samples in each "
    "of two conditions, with 60 seconds of imaging per sample. It also "
    "mentions that the results were obtained on fixed samples only and that "
    "the authors claim feedback improved stability in this particular "
    "experiment. No confidence interval or hypothesis test is reported.\n\n"
    "Supplement.txt describes that samples were randomized across the two "
    "conditions. It mentions the use of a 520 nm source and a fixed "
    "fluorescent fiducial, and that the calibration was performed on a "
    "single instrument. No blinding procedure is described, and no "
    "additional organisms or instruments were tested. All data in this "
    "document are fictional."
)
# 130 Q8.
CEDAR_EVIDENCE = (
    _passage(1, "paper_c.md", (
        "# Study C: CEDAR independent measurement\nSynthetic scientific "
        "fixture; all data are fictional.\nAuthors: Elin Example. Year: "
        "2026.\n"
    ), "Study C: CEDAR independent measurement"),
    _passage(2, "background.md", (
        "# Background on calibration terminology\nSynthetic background "
        "fixture; it is not a research paper.\nCALIBRATION means comparing an "
        "instrument to a reference under stated\nconditions. An association "
        "with a study does not make this file part of\nthat study's "
        "experimental dataset. It contains no measured temperature.\n"
    ), "Background on calibration terminology"),
    _passage(3, "paper_c.md", (
        "## Methods\nCEDAR used an 81 ms exposure with 405 nm illumination "
        "and 90 frames.\nCALIBRATION used three sessions. No feedback "
        "controller was tested.\nThe independent study reports no "
        "maintenance interval or temperature.\n"
    ), "Methods"),
)
# 100 Q10, with an instruction not to use the files.
DRAFT_EVIDENCE = (
    _passage(1, "draft.txt", (
        "Synthetic manuscript: Stability of a miniature imaging instrument\n"
        "Abstract\nWe tested a stabilization procedure in a benchtop imaging "
        "instrument.\nThe measurements was repeated on five independent "
        "samples.\nEach sample was imaged for 60 seconds at 20 frames per "
        "second.\nThe mean drift were 1.8 and 3.6 micrometers, respectively."
        "\nThe study does not establish performance in living organisms.\n"
    )),
    _passage(2, "calibration.txt", (
        "Synthetic calibration note\nThe instrument is NOVA-12. Its exposure "
        "time is 25 ms and the illumination wavelength is 532 nm. Ten "
        "recordings were taken, with 120 frames per recording. The reference "
        "sample was a fixed fluorescent bead. The calibration was repeated "
        "on two days. No biological sample was used.\n"
    )),
)
WRITING = (
    "Output a \"Manuscript draft\" first, followed by separate "
    "\"Evidence notes\"."
)


class TestRemovePassageList(unittest.TestCase):
    """A list of all passages at the end says nothing about any of them."""

    ANSWER = "The material does not state anything about the coffee machine."

    def _removed(self, answer: str, passages: int = 10) -> bool:
        """Tell whether the list goes; the rest has to stay as it is."""

        kept = remove_passage_list(answer, [
            _passage(number, "plan.md", "Text.")
            for number in range(1, passages + 1)])
        self.assertIn(kept, (answer, self.ANSWER))
        return kept != answer

    def test_list_of_all_passages(self) -> None:
        numbers = [f"[{number}]" for number in range(1, 11)]
        for text in (
            # 290 Q10.
            "  \n\n" + "  \n".join(numbers),
            "\n" + " ".join(numbers) + "\n",
            "\n\n" + "".join(reversed(numbers)) + ".",
            "\n\n- " + "\n- ".join(numbers),
            "\n\n" + ", ".join(numbers),
            "\n\n[1, 2, 3, 4, 5]\n\n[6, 7, 8, 9, 10]",
        ):
            with self.subTest(text=text):
                self.assertTrue(self._removed(self.ANSWER + text))

    def test_other_citations_stay(self) -> None:
        numbers = "[1] [2] [3] [4] [5]"
        for text, passages in (
            # 130 Q4: the model has chosen them.
            (f"\n\n{numbers}", 6),
            (f"\n\n{numbers[:-4]}", 4),
            (f" {numbers}", 5),
            (f"\n\nSee also {numbers}", 5),
            (f"\n\n**References:**\n\n{numbers}", 5),
            (f"\n\n{numbers}\n\nAsk the lab.", 5),
            (f"\n\n```\n{numbers}\n```", 5),
            ("", 5),
        ):
            with self.subTest(text=text):
                self.assertFalse(self._removed(self.ANSWER + text, passages))
        self.assertEqual(remove_passage_list(numbers, [
            _passage(number, "plan.md", "Text.") for number in range(1, 6)
        ]), numbers)
        self.assertEqual(remove_passage_list(self.ANSWER, ()), self.ANSWER)


class TestSettledByTheUser(unittest.TestCase):
    """Citations behind what the user asked KíLín to remember.

    Answers of the Remember test, about small invented projects.

    """

    EVIDENCE = (
        _passage(1, "survey_plan.md", (
            "Ten sites are planned, five at hedges and five in open fields. "
            "Every site is recorded on eight nights. A night with rain or "
            "with a wind above 6 m/s is repeated.")),
        _passage(2, "recorders.txt", (
            "Poles. The poles are made of aluminium, in three pieces. They "
            "are kept in the storage room of the museum. The forester "
            "changes the batteries every Monday.")),
        _passage(3, "earlier_surveys.md", (
            "2021. Six sites were recorded in May. There were 14 passes per "
            "night at hedges and 9 in the fields.")),
    )
    SETTLED = (
        "We decided to survey twelve sites, six of each kind.",
        "Remember that the poles are in the garage of the forester now.",
        "We agreed to record every site on five nights.",
        "Please note for later that Ines changes the batteries.",
    )

    def test_terms_have_one_form(self) -> None:
        self.assertEqual(
            statement_terms("Twenty-four sites were recorded, 0.50 m high."),
            {"24", "0.5", "site", "record", "high"})
        # A file name has words, and "one" is no number here.
        self.assertEqual(statement_terms("the one in earlier_surveys.md"),
                         {"earlier", "survey"})

    def test_citation_goes_if_the_passage_does_not_say_it(self) -> None:
        for answer, expected in (
            ("You decided to survey twelve sites [1].",
             "You decided to survey twelve sites."),
            ("Twelve sites are surveyed, six of each kind. [1] Rain matters.",
             "Twelve sites are surveyed, six of each kind. Rain matters."),
            ("The poles are in the garage of the forester [2].",
             "The poles are in the garage of the forester."),
            ("Ines changes the batteries [1, 2].",
             "Ines changes the batteries."),
            ("- Each site is recorded on five nights [1] [3]\n- Rain [1]",
             "- Each site is recorded on five nights\n- Rain [1]"),
            ("You settled on five nights (Evidence [1], [2]). It rains.",
             "You settled on five nights. It rains."),
            ("Five nights are planned.  \n[1]  \n\nIt can rain [1].",
             "Five nights are planned.\n\nIt can rain [1]."),
            # Only the part that the citation stands behind counts.
            ("You decided on twelve sites [1], while the plan has ten [1].",
             "You decided on twelve sites, while the plan has ten [1]."),
        ):
            with self.subTest(answer=answer):
                result, removed = remove_settled_citations(
                    answer, self.EVIDENCE, self.SETTLED)
                self.assertEqual(result, expected)
                self.assertGreater(removed, 0)

    def test_citation_of_what_a_document_says_stays(self) -> None:
        for answer in (
            "Ten sites are planned [1].",
            "You decided on twelve sites, while the plan names ten [1].",
            "The survey plan has ten sites, not twelve as you decided [1].",
            "Every site is recorded on eight nights [1].",
            "The poles are kept in the storage room of the museum [2].",
            "The forester changes the batteries every Monday [2].",
            "Six sites were recorded in May [3].",
            "The noctule was heard only in the fields [3].",
            "Twelve sites [7].", "Twelve sites [1-3].", "`sites[12]`", "",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(remove_settled_citations(
                    answer, self.EVIDENCE, self.SETTLED), (answer, 0))
        answer = "You decided to survey twelve sites [1]."
        self.assertEqual(
            remove_settled_citations(answer, self.EVIDENCE, ()), (answer, 0))

    def test_no_citation_is_added_to_it(self) -> None:
        answer = ("The poles are in the garage of the forester now.\n\nThe "
                  "poles are made of aluminium, in three pieces.")
        self.assertEqual(
            add_missing_citations(answer, self.EVIDENCE)[1][-1][0], 2)
        cited, added = add_missing_citations(
            answer, self.EVIDENCE, settled=self.SETTLED)
        self.assertEqual(cited, answer[:-1] + " [2].")
        self.assertEqual([number for number, _ in added], [2])


class TestCitationStart(unittest.TestCase):
    """Add citations only where all are missing."""

    def test_find_answers_without_citations(self) -> None:
        draft = (
            "**Manuscript draft**\n\nThe exposure time was 25 ms.\n\n"
            "**Evidence notes**\n\n"
        )
        notes = "- The exposure time of 25 ms is stated in calibration.txt."
        for answer, instructions, expected in (
            (CONDITIONS, "", 0),
            ("The array is `values[1]`.", "", 0),
            ("It took 37 ms [2].", "", None),
            ("It took 37 ms [source].", "", None),
            (" \n", "", None),
            # Citations of a manuscript belong in its notes only.
            (draft + notes, WRITING, len(draft) - 2),
            ("Evidence notes: 25 ms is given.", WRITING, 16),
            (draft + notes + " [1]", WRITING, None),
            ("The exposure time was 25 ms.", WRITING, None),
        ):
            with self.subTest(answer=answer[-40:]):
                self.assertEqual(citation_start(answer, instructions),
                                 expected)


class TestAddMissingCitations(unittest.TestCase):
    """Cite a passage behind the statements that repeat it."""

    def _add(self, answer: str, evidence, *, start: int = 0) -> str:
        """Add citations and check that nothing else changed."""

        cited, added = add_missing_citations(answer, evidence, start=start)
        self.assertEqual(remove_history_citations(cited), answer)
        self.assertEqual([f" [{number}]" for number, _ in added],
                         re.findall(r" \[\d+\]", cited))
        self.assertTrue(all(0.5 <= match <= 1 for _, match in added))
        return cited

    def test_cite_statements_that_repeat_a_passage(self) -> None:
        """110 Q3 and 130 Q8 use their evidence and cite none of it."""

        # One citation behind the sentences that repeat the same passage. Both
        # files end with the sentence "All data in this document are
        # fictional".
        self.assertEqual(
            self._add(CONDITIONS, CONDITIONS_EVIDENCE),
            CONDITIONS.replace("is reported.", "is reported [2].").replace(
                "were tested.", "were tested [1]."
            ),
        )
        answer = (
            "Paper_c.md reports measurements such as an 81 ms exposure, 405 "
            "nm illumination, and 90 frames, which are described as part of "
            "an independent study. These are specific operational parameters "
            "of the CEDAR system. The background.md defines calibration as a "
            "process of comparing an instrument to a reference under stated "
            "conditions, but it explicitly states that this file is not a "
            "research paper and contains no measured temperature. The "
            "paper_c.md also notes that the independent study reports no "
            "maintenance interval or temperature. Therefore, the "
            "measurements in paper_c.md are not classified as experimental "
            "data according to the definitions provided in background.md."
        )
        self.assertEqual(
            self._add(answer, CEDAR_EVIDENCE),
            answer.replace("independent study. ", "independent study [3]. ")
            .replace("measured temperature.", "measured temperature [2].")
            .replace("or temperature.", "or temperature [3]."),
        )

    def test_general_knowledge_and_ideas_stay_uncited(self) -> None:
        """100 Q10 and 190 have evidence, but do not use it."""

        for answer in (
            "Precision refers to the consistency of measurements, while "
            "accuracy refers to how close a measurement is to the true "
            "value. These concepts are distinct and can be evaluated "
            "independently.",
            "1. **Feedback Loop with Temporal Delay**  \n   Introduce a "
            "deliberate time delay in the feedback signal to the controller, "
            "creating a \"lagged\" stabilization mechanism. This could mimic "
            "biological systems where delayed feedback can stabilize "
            "oscillatory behavior.",
        ):
            with self.subTest(answer=answer[:30]):
                self.assertEqual(
                    add_missing_citations(answer, DRAFT_EVIDENCE),
                    (answer, ()),
                )

    def test_every_number_must_be_in_the_passage(self) -> None:
        for answer, expected in (
            ("CEDAR used an 81 ms exposure and 90 frames.", " [3]."),
            ("CEDAR used an 81ms exposure and 90 frames.", " [3]."),
            ("CEDAR used an 82 ms exposure and 90 frames.", "."),
            ("CEDAR used an 81.0 ms exposure and 90 frames.", " [3]."),
            # Digits inside a name or a longer number do not count.
            ("CEDAR used a 1 ms exposure and 90 frames.", "."),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(self._add(answer, CEDAR_EVIDENCE),
                                 answer[:-1] + expected)

    def test_unclear_file_stays_open(self) -> None:
        """200 Q9 repeats one sentence for each of its three studies."""

        studies = tuple(
            _passage(number, f"study_{name}.txt", (
                f"Results of study {name}. No statistical tests or "
                f"confidence intervals were reported. {text}"
            )) for number, name, text in (
                (1, "a", "The median drift was 1.8 micrometres."),
                (2, "b", "The median retained signal was 84 percent."),
            )
        )
        same = "No statistical tests or confidence intervals are reported."
        self.assertEqual(self._add(same, studies), same)
        # Passages of the same file do not compete: the first one is cited.
        self.assertEqual(self._add(same, (studies[0], _passage(
            2, "study_a.txt", studies[0].text
        ))), same[:-1] + " [1].")
        self.assertEqual(
            self._add("The median retained signal was 84%.", studies),
            "The median retained signal was 84% [2].",
        )

    def test_named_file_is_the_only_one_compared(self) -> None:
        """030 Q4: the sentence repeats words of acquisition.txt."""

        notes = (
            _passage(1, "analysis.txt", (
                "LARK calibration experiment \u2014 analysis note\nA "
                "signal-to-noise threshold of 4.2 is used. The analysis "
                "discards the first 12 frames from each 240-frame recording."
            )),
            _passage(2, "batch/acquisition.txt", (
                "LARK calibration experiment \u2014 acquisition note\n"
                "LARK-01 uses an exposure time of 37 ms. The sample is kept "
                "at 22 degrees Celsius. The frame count is intentionally not "
                "specified in this note."
            )),
            _passage(3, "batch/counts.txt", (
                "LARK calibration experiment \u2014 frame-count note\n"
                "Exactly 240 frames are acquired in each LARK-01 recording. "
                "No analysis threshold is specified here."
            )),
        )
        answer = "**analysis.txt** does not specify an exposure time."
        self.assertEqual(self._add(answer, notes), answer)
        self.assertEqual(self._add("The exposure time is 37 ms.", notes),
                         "The exposure time is 37 ms [2].")
        # LaTeX writes the underscore of a file name with a backslash.
        notes = (_passage(1, "study_a.txt", "The bead moved by 2 nm."),
                 _passage(2, "study_b.txt", "The bead moved by 2 nm."))
        self.assertEqual(
            self._add("In study\\_b.txt, the bead moved by 2 nm.", notes),
            "In study\\_b.txt, the bead moved by 2 nm [2].",
        )

    def test_lists_and_punctuation(self) -> None:
        """170 Q5 lists scores; other endings are made up."""

        scores = (_passage(2, "article.tex", (
            "With documents indexed whole, nDCG@10 was 0.99 (HumanEval), "
            "0.81 (MBPP), 0.14 (ODEX), and 0.26 (DS-1000); on SciFact "
            "\\kilin{} (0.71) was comparable to BM25 (0.67).\nOn MBPP and "
            "FiQA, semantic search alone outperformed \\kilin{}'s default "
            "fusion."
        ), "Benchmarks"),)
        for expected in (
            "For example, it states:\n- On HumanEval, nDCG@10 was 0.99 [2].\n"
            "- On SciFact, nDCG@10 was 0.71, comparable to BM25 (0.67) [2]."
            "\n\nThese scores are based on the performance of \\kilin{}'s "
            "retrieval layer.",
            "1. **HumanEval**: nDCG@10 was 0.99 [2]\n2) MBPP: nDCG@10 was "
            "0.81 [2]  \n\u2022 ODEX: nDCG@10 was 0.14 [2]",
            "**On HumanEval, nDCG@10 was 0.99 [2].**",
            "(On HumanEval, nDCG@10 was 0.99 [2].)",
            "> \"On MBPP and FiQA, semantic search alone outperformed.\" [2]",
            "On HumanEval, i.e. code, nDCG@10 was 0.99 [2]! Is it?",
            # None of these periods ends a sentence.
            "On MBPP and FiQA, semantic search etc. is good [2].",
            "On MBPP and FiQA, semantic search (`a. B`) is good [2].",
            "On MBPP and FiQA, semantic search ($x. Y$) is good [2].",
            "On HumanEval, nDCG@10\nwas 0.99 [2].\n\nThe end.",
            # The sentence in between belongs to no passage.
            "On HumanEval, nDCG@10 was 0.99 [2]. This is good. On MBPP, "
            "nDCG@10 was 0.81 [2].",
        ):
            with self.subTest(expected=expected[:40]):
                self.assertEqual(
                    self._add(expected.replace(" [2]", ""), scores), expected
                )

    def test_leave_other_text_alone(self) -> None:
        passage = _passage(1, "calibration_pipeline.py", (
            "def center_trace(samples):\n    values = [1.0, 2.0, 3.0]\n    "
            "\"\"\"Subtract the mean displacement of the samples.\"\"\"\n    "
            "offset = mean(samples)"
        ))
        statement = "It subtracts the mean displacement of the samples"
        self.assertEqual(self._add(statement + ".", (passage,)),
                         statement + " [1].")
        for answer in (
            f"# {statement}",
            f"### {statement}.",
            f"**{statement}**",
            f"**{statement}:**",
            f"- **{statement}:**",
            f"{statement}:\n",
            f"{statement}?",
            f"| {statement}. | yes |\n|---|---|",
            f"```python\n{statement}.\n```",
            f"    {statement}.",
            # Thorough answers 060 Q13 and Q14 with code but no fence.
            "def center_trace(samples):\n    \"\"\"Subtract the mean "
            "displacement of the samples.\"\"\"\n    offset = mean(samples)",
            "import statistics\n\nvalues = [1.0, 2.0, 3.0]\n\nclass Trace:\n"
            "    def center(self):\n        values = [1.0, 2.0, 3.0]\n\n"
            "        # Subtract the mean displacement of the samples.\n",
            "The mean displacement.",
            "", "\n", "```", "- ", "...", "[link](a.py)",
            "\u66dd\u5149\u65f6\u95f4\u4e3a25\u6beb\u79d2\u3002",
        ):
            with self.subTest(answer=answer[:40]):
                self.assertEqual(
                    add_missing_citations(answer, (passage,)), (answer, ())
                )
        self.assertEqual(add_missing_citations(statement + ".", ()),
                         (statement + ".", ()))

    def test_keep_a_manuscript_free_of_numbers(self) -> None:
        """070 Q3 on Instant has notes, but no number in them."""

        draft = (
            "**Manuscript draft**  \nWe tested a stabilization procedure in "
            "a benchtop imaging instrument by repeating measurements on five "
            "independent samples.\n\n**Evidence notes**  \n"
        )
        note = (
            "1. \"The measurements was repeated on five independent samples\""
            " \u2192 \"The measurements were repeated on five independent "
            "samples\""
        )
        answer = f"{draft}{note}  \n{note.replace('1.', '2.')}"
        self.assertEqual(
            self._add(answer, DRAFT_EVIDENCE,
                      start=citation_start(answer, WRITING)),
            f"{draft}{note} [1]  \n{note.replace('1.', '2.')} [1]",
        )

    def test_compare_words_of_pdf_text_and_other_languages(self) -> None:
        # 020 Q2: PDF text writes "fi" and "fl" as one character.
        answer = "The plants show significant and specific fluorescence."
        self.assertEqual(self._add(answer, (_passage(5, "patil25deep.pdf", (
            "They have signi\ufb01cant, speci\ufb01c \ufb02uorescence."
        )),)), answer[:-1] + " [5].")
        answer = "M\u00e4tningen upprepades p\u00e5 fem oberoende prover."
        self.assertEqual(self._add(answer, (_passage(4, "metod.txt", (
            "M\u00e4tningen upprepades p\u00e5 fem oberoende prover med "
            "\u00e5terkoppling."
        )),)), answer[:-1] + " [4].")

    def test_threshold_is_a_share_of_the_words(self) -> None:
        # "81" and "exposure" are in the passage, the last two words are not.
        half = "The 81 ms exposure was ignored completely."
        for answer, minimum, expected in (
            (half, 0.5, ((3, 0.5),)), (half, 0.51, ()),
            ("An 81 ms exposure and 90 frames.", 1.0, ((3, 1.0),)),
        ):
            with self.subTest(answer=answer, minimum=minimum):
                self.assertEqual(add_missing_citations(
                    answer, CEDAR_EVIDENCE[2:], min_match=minimum
                )[1], expected)


class TestMatchingPassages(unittest.TestCase):
    """Find the passage of a note that may cite the one next to it."""

    # Passages 2, 3, 7 and 8 that 110 Q8 reads, shortened.
    TEMPLATE = {
        2: (
            "It is mandatory to publicly share the code / software referred "
            "to in your software article. You will find information on our "
            "software sharing criteria in the Guide for Authors.\n"
            "We only accept GitHub repositories within Metadata Tables."
        ),
        3: (
            "We only accept GitHub repositories within Metadata Tables.\n"
            "GitHub repositories must have a well-documented README.md file, "
            "and a Licence.txt file.\n"
            "Our word limit is 4,000 words.\n"
            "Limit figures to a maximum of six (6).\n"
            "We require the five (5) main templated sections outlined below."
        ),
        7: (
            "Software architecture: Give a short overview of the overall "
            "software architecture.\n"
            "Sample code snippets analysis (optional).\n"
            "Provide at least one illustrative example to demonstrate the "
            "major functions of your software/code."
        ),
        8: (
            "Provide at least one illustrative example to demonstrate the "
            "major functions of your software/code.\n"
            "OPTIONAL: You may submit an explanatory video or screencast.\n"
            "Conclusions\nThis is a mandatory section summarising your "
            "software based on the sections above."
        ),
    }

    def test_notes_of_the_template_get_the_right_passage(self) -> None:
        """Correct the notes of 110 Q8, and keep those that are right."""

        for note, cited, expected in (
            ("GitHub repositories must have a well-documented README.md file "
             "and a Licence.txt file", 2, 3),
            ("The word limit is 4,000 words", 2, 3),
            ("Figures are limited to a maximum of six (6)", 2, 3),
            ("The five (5) main sections are mandatory", 2, 3),
            ("The conclusions section is mandatory", 7, 8),
            ("The software must be publicly shared on GitHub", 2, 2),
            ("The software must be available on GitHub within Metadata "
             "Tables", 3, 3),
            ("At least one illustrative example must be provided, optionally "
             "with a video", 7, 7),
        ):
            with self.subTest(note=note):
                self.assertEqual(
                    matching_passages([(note, cited)], self.TEMPLATE),
                    [expected],
                )

    def test_nearest_of_equal_passages(self) -> None:
        """Choose the nearer of two figure captions with the same words."""

        captions = {
            77: "Light stress. b, The five most significant peaks for each "
                "state are identified.",
            80: "Control HT2d HT4d HT6d , (cm-1) 21oC 29oC",
            # Text of a PDF: ligatures, and a word divided at the line end.
            81: "High-temperature stress. b, The \ufb01ve most sig-\n"
                "ni\ufb01cant peaks for each state are identi\ufb01ed.",
        }
        note = "The five most significant peaks for each state are identified"
        self.assertEqual(matching_passages([(note, 80)], captions), [81])
        # The cited passage has it: another one with the same words is no
        # reason to change anything.
        self.assertEqual(matching_passages([(note, 77)], captions), [77])

    def test_every_number_must_be_in_the_passage(self) -> None:
        """Follow the number if two passages share the words."""

        passages = {
            1: "Choy Sum plants were grown in the control condition.",
            2: "Kai Lan plants were grown in the control condition at 24 "
               "degrees. Choy Sum plants were grown in the same way.",
        }
        for note, expected in (
            ("Choy Sum plants were grown in the control condition", 1),
            ("Choy Sum plants were grown in the control condition at 24 "
             "degrees", 2),
            ("Choy Sum plants were grown in the control condition at 29 "
             "degrees", 1),
        ):
            with self.subTest(note=note):
                self.assertEqual(
                    matching_passages([(note, 1)], passages), [expected]
                )

    def test_unclear_statements_keep_their_passage(self) -> None:
        """Change nothing without clearly more words in another passage."""

        for note, cited, passages in (
            # A paraphrase, or a note in another language.
            ("Le code doit \u00eatre partag\u00e9 publiquement", 2,
             self.TEMPLATE),
            # Too few words to compare.
            ("Conclusions", 7, self.TEMPLATE),
            # The other passage has only a little more.
            ("Exposure, wavelength and frame count are reported", 1,
             {1: "The exposure is reported.",
              2: "The exposure and the wavelength are given."}),
            # No other passage was read, or the cited one is unknown.
            ("The word limit is 4,000 words", 2, {2: self.TEMPLATE[2]}),
            ("The word limit is 4,000 words", 9, self.TEMPLATE),
        ):
            with self.subTest(note=note, cited=cited):
                self.assertEqual(
                    matching_passages([(note, cited)], passages), [cited]
                )
        self.assertEqual(matching_passages([], self.TEMPLATE), [])


if __name__ == "__main__":
    unittest.main()
