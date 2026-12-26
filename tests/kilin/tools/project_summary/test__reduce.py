"""Test the parts of a project report that code writes and checks.

Check the lists and tables, the checks of citations, values and coverage,
and the prompts that repair a section.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import re
import unittest

from kilin.tools._shared.report_templates import (
    parse_template,
    TemplateSection,
)
from kilin.tools.project_summary import (
    _configuration as _config,
    SHIPPED_TEMPLATES_DIR,
)
from kilin.tools.project_summary._documents import ProjectDocument
from kilin.tools.project_summary._mapping import Check, DocumentNotes
from kilin.tools.project_summary._reduce import (
    agreement_problem,
    chosen_numbers,
    citation_problem,
    statement_citation_problem,
    cite_document_names,
    clean_citations,
    coverage_problem,
    fitted_headline,
    fix_prompt,
    support_problem,
    documents_line,
    documents_list,
    note_groups,
    numeric_support_problem,
    per_document_markdown,
)


class TestWrittenParts(unittest.TestCase):
    """The lists, tables and numbers that code writes."""

    def setUp(self) -> None:
        self.documents = [
            ProjectDocument(n, Path(f"{n}.md"), f"Doc {n}", (), None)
            for n in (1, 2, 3, 4)
        ]

    def test_documents_that_meet_a_condition(self) -> None:
        section = TemplateSection("Models", when="x", do="y",
                                  source="per_document")
        notes = {
            1: DocumentNotes(1, checks={"Models": Check("yes", entry="A")}),
            2: DocumentNotes(2, checks={"Models": Check("no")}),
            3: DocumentNotes(3, checks={"Models": Check(
                "unclear", why="no answer")}),
            4: DocumentNotes(4, failure="stopped"),
        }
        self.assertEqual(
            per_document_markdown(section, self.documents, notes),
            "1 of 4 documents. Unclear: [3] (no answer). Not read: [4]."
            "\n\n- **Doc 1**: A [1]",
        )
        notes[1] = DocumentNotes(1, checks={"Models": Check("no")})
        self.assertEqual(
            per_document_markdown(section, self.documents, notes),
            "No confirmed matches among 4 documents. Unclear: [3] (no "
            "answer). Not read: [4].",
        )
        notes[3] = DocumentNotes(3, checks={"Models": Check("no")})
        notes[4] = DocumentNotes(4, checks={"Models": Check("no")})
        self.assertEqual(
            per_document_markdown(section, self.documents, notes),
            "None of the 4 documents.",
        )

    def test_documents_of_the_report(self) -> None:
        self.assertEqual(documents_line(self.documents[:1]),
                         "1 document, listed at the end of the report [1].")
        self.assertIn("[4] Doc 4 (`4.md`)", documents_list(self.documents))

    def test_numbers_chosen_by_the_model(self) -> None:
        self.assertEqual(chosen_numbers("I pick 4 and 2", 4, 1), [4])
        self.assertEqual(chosen_numbers("NUMBERS: 9, 2, 3", {2, 3}, 1),
                         [2])

    def test_long_headline_ends_at_a_phrase(self) -> None:
        self.assertEqual(
            fitted_headline("BRAPH tools enable network analysis of brain "
                            "connectivity in neurological conditions "
                            "through graph theory and statistics", 110),
            "BRAPH tools enable network analysis of brain connectivity in "
            "neurological conditions through graph theory",
        )
        self.assertEqual(fitted_headline("Short.", 20), "Short")

    def test_groups_of_notes(self) -> None:
        groups = note_groups([(1, "a " * 30), (2, "b"), (3, "c")], 10)
        self.assertEqual([[n for n, _ in g] for g in groups], [[1], [2, 3]])


class TestCitations(unittest.TestCase):
    """The checks of a section's citations."""

    def test_citations_of_documents(self) -> None:
        for content, cite, problem in (
            ("Shown [1, 3] and [2-3].", True, ""),
            ("Shown [n1] and [n2].", True, "[n1], [n2]"),
            ("Shown [6].", True, "[6]"),
            ("Document 4 and Documents 1 and 2 agree.", False,
             "names documents in the text"),
            ("Documents [1] and [4] both emphasize networks [1, 4].", True,
             "names documents in the text"),
            ("Shown without citations.", True, "cites no document"),
            ("Shown without citations.", False, ""),
        ):
            with self.subTest(content=content):
                found = citation_problem(content, 5, cite)
                if problem:
                    self.assertIn(problem, found)
                else:
                    self.assertEqual(found, "")

    def test_invalid_citations_are_removed(self) -> None:
        self.assertEqual(
            clean_citations("A [n1], b [2] and c [7].", 5),
            ("A, b [2] and c.", 2),
        )

    def test_named_documents_become_citations(self) -> None:
        for text, cited in (
            ("Document 1 and 4 both highlight BRAPH.",
             "[1] and [4] both highlight BRAPH."),
            ("Document [4] focuses on tools.", "[4] focuses on tools."),
            ("Documents 1, 2 and [5] share it.",
             "[1], [2] and [5] share it."),
            ("Document 9 is not one of them.",
             "Document 9 is not one of them."),
            ("No document is named.", "No document is named."),
        ):
            with self.subTest(text=text):
                self.assertEqual(cite_document_names(text, 5)[0], cited)

    def test_source_that_does_not_mention_the_claim(self) -> None:
        # A real report's Overview: [4] is BRAPH 2, the genomics is [5].
        texts = {
            1: "BRAPH: A graph theory software for the analysis of brain "
               "connectivity; freeware MATLAB, network measures",
            2: "Computational memory capacity predicts aging; reservoir "
               "computing on brain connectivity, Cam-CAN",
            3: "Deep-Learning Investigation of Vibrational Raman Spectra "
               "for Plant-Stress Analysis; variational autoencoder",
            4: "BRAPH 2 framework for network analyses in neurosciences; "
               "Genesis compiler, distributions, brain connectivity",
            5: "Genomic results for psychiatric disorders and brain cell "
               "types; genome-wide association studies, schizophrenia",
        }
        overview = (
            "The table covers graph theory software for brain connectivity "
            "[1], computational memory capacity in aging [2], deep learning "
            "for plant stress analysis [3], and genomic analysis of "
            "psychiatric disorders [4]."
        )
        self.assertIn(
            "“and genomic analysis of psychiatric disorders” cites [4], "
            "whose source text does not mention it; it may be [5]",
            support_problem(overview, texts),
        )
        self.assertEqual(
            support_problem(overview.replace("[4]", "[5]"), texts), ""
        )
        # A long clause before the citation: its last part is judged.
        self.assertIn(
            "“reservoir computing” cites [1], whose source text "
            "does not mention it; it may be [2]",
            support_problem(
                "The main differences lie in their focus areas—brain "
                "connectivity, memory capacity and psychiatric disorders—"
                "and their methods, such as reservoir computing [1], and "
                "genomic data [5].", texts,
            ),
        )
        # A list cited as a whole: each document backs one part of it.
        listed = (
            "The documents cover freeware MATLAB network measures, "
            "reservoir computing and genome-wide association studies "
            "[1, 2, 5]."
        )
        self.assertEqual(support_problem(listed, texts), "")
        self.assertIn(
            "cites [3]", support_problem(listed.replace("5]", "3]"), texts)
        )
        # Too few distinctive words to judge, or no better document.
        self.assertEqual(support_problem("As shown [4].", texts), "")
        self.assertEqual(
            support_problem("Quantum chromodynamics lattices [4].", texts),
            "",
        )

    def test_strict_check_needs_a_word_of_the_source(self) -> None:
        for text, source in (
            ("Quantum chromodynamics lattices [4].", {4: "BRAPH 2"}),
            ("FraudData [1].", {1: "BBBC source"}),
        ):
            with self.subTest(text=text):
                self.assertIn(
                    "without a recognizable anchor",
                    support_problem(text, source, strict=True),
                )

    def test_agreement_needs_two_documents(self) -> None:
        # A real report's "Agreements and Disagreements".
        self.assertIn(
            "cites only [1]",
            agreement_problem(
                "The documents agree on the use of non-parametric "
                "permutation tests [1], and on memory capacity [2]."
            ),
        )
        self.assertIn("cites only [4]", agreement_problem(
            "They agree that X [1, 2]. However, they disagree on the "
            "applications of BRAPH 2 [4]."
        ))
        for text in ("They agree that thresholds matter [1, 4].",
                     "They concur on reproducibility [2-4].",
                     "BRAPH 2 differs from BRAPH [1] in its GUI [4].",
                     "No document disagrees with another."):
            with self.subTest(text=text):
                self.assertEqual(agreement_problem(text), "")

    def test_documents_left_out(self) -> None:
        self.assertEqual(coverage_problem("A [1, 3] and [2].", [1, 2, 3]),
                         "")
        self.assertIn("leaves out [3], [5]",
                      coverage_problem("A [1, 4] and [2].", [1, 2, 3, 4, 5]))

    def test_group_agreement_and_coverage_require_independent_members(self):
        memberships = {1: {1}, 2: {2}, 3: {1, 2}, 4: {1}}
        self.assertTrue(agreement_problem(
            "The documents agree on the result [1, 4].", memberships,
        ))
        self.assertTrue(agreement_problem(
            "The documents agree on the result [1, 3].", memberships,
        ))
        self.assertFalse(agreement_problem(
            "The documents agree on the result [1, 2].", memberships,
        ))
        self.assertIn("G1, G2", coverage_problem(
            "The supplement describes results [3].", (1, 2), memberships,
        ))
        self.assertFalse(coverage_problem(
            "The papers report separate results [1, 2].", (1, 2),
            memberships,
        ))
        self.assertTrue(citation_problem("Claim [2].", {1, 3}, True))
        self.assertFalse(citation_problem("Claim [3].", {1, 3}, True))

    def test_statements_without_a_citation(self) -> None:
        for text, problem in (
            ("BBBC contains 40 images [1].", ""),
            (
                "BBBC contains 40 images [1]. The secret dataset "
                "includes 999 million samples.",
                "Uncited statement",
            ),
            (
                "BBBC contains 40 images [1]; the secret dataset "
                "includes 999 million samples.",
                "Uncited statement",
            ),
            (
                "BBBC contains 40 images [1] and 999 million samples.",
                "Uncited claim after a citation",
            ),
            ("BBBC contains 40 images [1]. ResNet is evaluated [2].", ""),
            ("- BBBC contains 40 images [1]\n- Uncited new result",
             "Uncited statement"),
            (
                "The systems, e.g. U-Net models, use BBBC [1].",
                "",
            ),
        ):
            with self.subTest(text=text):
                found = statement_citation_problem(text, 2)
                if problem:
                    self.assertIn(problem, found)
                else:
                    self.assertEqual(found, "")


class TestValues(unittest.TestCase):
    """The check of values against the text of the cited document."""

    def test_values_of_the_source(self) -> None:
        for text, source in (
            ("The dataset contains 40 images",
             "The dataset contains 40 images"),
            ("The effect is significant (p\u22640.05)",
             "The effect had p <= 0.05"),
            ("The measured change was -5%",
             "The measured change was \u22125%."),
            ("The uncertainty was \u00b15%", "The uncertainty was \u00b15%."),
            ("The threshold was 5e-3", "The threshold was 5e-3."),
            ("The effect had p<=5e-3", "The effect had p \u2264 5e\u22123."),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    numeric_support_problem(f"{text} [1].", {1: source}), ""
                )

    def test_values_that_differ(self) -> None:
        """Signs, exponents, units and directions belong to a value."""

        for text, source, problem in (
            ("The dataset contains 999 images",
             "The dataset contains 40 images", "Value 999 cited as [1]"),
            ("The sample contains 40 million images",
             "The sample contains 40 images", "Quantity 40 million"),
            ("The effect is significant (p<0.05)",
             "The effect was not significant (p>0.05)",
             "Comparison p < 0.05"),
            ("The measured change was +5%", "The measured change was -5%.",
             "Value +5%"),
            ("The measured change was -5%", "The measured change was +5%.",
             "Value -5%"),
            ("The uncertainty was \u00b15%", "The uncertainty was 5%.",
             "Value \u00b15%"),
            ("The threshold was 5e+3", "The threshold was 5e-3.",
             "Value 5e+3"),
            ("The effect had p > 5e-3", "The effect had p < 5e-3.",
             "Comparison p > 5e-3"),
        ):
            with self.subTest(text=text):
                self.assertIn(problem, numeric_support_problem(
                    f"{text} [1].", {1: source}
                ))


class TestRepairPrompts(unittest.TestCase):
    """Repairs recorded in the reports of 120 Q7, 150 Q12 and 200 Q10."""

    def setUp(self) -> None:
        self.sections = {
            section.name: section
            for name in ("literature_table", "project_overview")
            for section in parse_template(
                (SHIPPED_TEMPLATES_DIR / f"{name}.md").read_text(
                    encoding="utf-8"
                ), name, _config.TEMPLATE_RULES,
            ).sections
        }

    def test_left_out_document_comes_with_its_note(self) -> None:
        # 200 Q10. Without this note, the model wrote that [2] "addresses
        # the ethical implications of AI deployment".
        content = (
            "The main themes across the documents include the development of "
            "private AI assistants [1]. Another set of themes focuses on "
            "image drift correction [3]. Synthetic data generation and "
            "fluorescence signal retention are also central [4]. "
            "Additionally, temperature effects on image drift are discussed "
            "[5]."
        )
        notes = (
            "[1] The main themes include the development of private AI "
            "assistants.\n"
            "[2] Title (SoftwareName: Then a short title).\n"
            "[3] The main themes include image drift correction.\n"
            "[4] Main themes include synthetic data generation.\n"
            "[5] Main themes include synthetic data construction."
        )
        problem = coverage_problem(content, [1, 2, 3, 4, 5])
        self.assertIn("leaves out [2]; include what their notes say", problem)
        for logical in (False, True):
            with self.subTest(logical=logical):
                _, prompt = fix_prompt(
                    self.sections["Main Themes"], content, problem, notes,
                    logical=logical,
                )
                self.assertIn(f"{content}\n\nNotes:\n{notes}\n\n", prompt)
                self.assertIn("anything the notes do not say", prompt)
                self.assertEqual("existing [n] IDs" in prompt, logical)

    def test_named_documents_are_cited_without_the_notes(self) -> None:
        # 150 Q12. With the notes, the model began each sentence with a
        # citation, as the notes do, and added a sentence on Study C that
        # ended with [3]. Study C is document 4.
        overview = (
            "The table includes original research documents on ALDER imaging "
            "calibration, differing in methods, data, and findings. Document "
            "1 is not a research paper but provides background on "
            "calibration terminology. Studies 2, 3, and 4 report original "
            "research, with variations in focus, methodology, and data "
            "sources, including real measurements and a synthetic fixture "
            "with fictional data."
        )
        problem = citation_problem(overview, 4, True)
        for logical in (False, True):
            with self.subTest(logical=logical):
                _, prompt = fix_prompt(
                    self.sections["Overview"], overview, problem,
                    "[1] Background.\n[4] Study C is a synthetic fixture.",
                    logical=logical,
                )
                self.assertEqual(
                    prompt,
                    "This report section has a problem: It names documents "
                    "in the text (\"Document 4\", \"Document [4]\") instead "
                    "of citing them; cite them as [4] after the statement, "
                    "without the word Document.\nLength wanted: about 70 "
                    "words (40-100)\n\nSection “Overview”:\n"
                    f"{overview}\n\nRewrite it to fix that, keeping its "
                    "facts and its citations of documents, such as [2] or "
                    "[1, 4], and adding nothing. Write only the content.",
                )

    def test_no_example_number_can_be_copied(self) -> None:
        # 120 Q7 covers three documents. The model copied the example "as
        # [2] or [1, 4]" onto the four sentences of the scope section.
        scope = (
            "The collection explores synthetic image drift correction{}. It "
            "examines how temperature labels affect apparent drift in "
            "synthetic recordings{}."
        )
        problems = {
            citation_problem(scope.format("", ""), 3, True): set(),
            citation_problem(scope.format(" [2]", " [1, 4]"), 3, True):
            {"[1, 4]"},
            agreement_problem("The documents agree on image drift [2]."):
            {"[2]"},
        }
        for problem, own in problems.items():
            with self.subTest(problem=problem):
                self.assertTrue(problem)
                _, prompt = fix_prompt(
                    self.sections["Scope of the Collection"], "", problem, "",
                )
                self.assertEqual(
                    set(re.findall(r"\[\d[\d, ]*\]", prompt)), own
                )
                self.assertIn("(no document says anything about this)",
                              prompt)


class TestSharedCitationValidation(unittest.TestCase):

    def test_grouped_list_checks_each_part_and_document(self) -> None:
        sources = {
            1: "Freeware MATLAB network measures for neuroscience.",
            2: "Reservoir computing on brain connectivity.",
            3: "Genomic association studies in rare disease genetics.",
        }
        reported = (
            "The documents cover freeware MATLAB network measures, "
            "reservoir computing and genomic association studies [1-3]."
        )
        self.assertEqual(support_problem(reported, sources, strict=True), "")
        self.assertEqual(numeric_support_problem(reported, sources), "")
        missing = reported.replace("genomic association studies", (
            "a guaranteed cure for rare diseases"
        ))
        self.assertIn("Shared citation", support_problem(
            missing, sources, strict=True,
        ))
        wrong = reported.replace("[1-3]", "[1, 2]")
        self.assertIn("Shared citation", support_problem(
            wrong, sources, strict=True,
        ))

    def test_grouped_numeric_values_and_source_attribution(self) -> None:
        sources = {
            1: "Study A enrolled 40 patients and measured -5%.",
            2: "Study B enrolled 20 patients and measured +5%.",
        }
        valid = (
            "Study A enrolled 40 patients, while Study B enrolled "
            "20 patients [1, 2]."
        )
        self.assertEqual(numeric_support_problem(valid, sources), "")
        self.assertEqual(support_problem(valid, sources, strict=True), "")
        reversed_count = valid.replace("20 patients", "99 patients")
        self.assertIn("Numerical assertion", numeric_support_problem(
            reversed_count, sources,
        ))
        for reported in (
            "Study A measured +5%, and Study B measured -5% [1, 2].",
            "Study A enrolled 40 patients [1, 2].",
        ):
            with self.subTest(reported=reported):
                self.assertTrue(numeric_support_problem(reported, sources))
                self.assertTrue(support_problem(
                    reported, sources, strict=True,
                ))
        valid_signs = (
            "Study A measured -5%, while Study B measured +5% [1, 2]."
        )
        self.assertEqual(numeric_support_problem(valid_signs, sources), "")
        self.assertEqual(support_problem(
            valid_signs, sources, strict=True,
        ), "")

    def test_short_study_labels_are_not_prefix_matches(self) -> None:
        claim = (
            "Study A enrolled 40 patients, while Study B enrolled "
            "20 patients [1, 2]."
        )
        for first in (
            "Study AB enrolled 40 patients.",
            "Study a network enrolled 40 patients.",
            "Study A1 enrolled 40 patients.",
        ):
            with self.subTest(first=first):
                sources = {
                    1: first,
                    2: "Study B enrolled 20 patients.",
                }
                self.assertIn("Shared citation", support_problem(
                    claim, sources, strict=True,
                ))
                self.assertIn("Numerical assertion", numeric_support_problem(
                    claim, sources,
                ))

    def test_multi_source_single_assertion_is_not_a_list(self) -> None:
        sources = {
            1: "The study found the p < 5e-3 threshold.",
            2: "The study found the p > 5e-3 threshold.",
        }
        claim = "Both studies found p < 5e-3 [1, 2]."
        self.assertIn("Comparison p < 5e-3", numeric_support_problem(
            claim, sources,
        ))
        self.assertIn("Shared citation", support_problem(
            claim, sources, strict=True,
        ))


if __name__ == "__main__":
    unittest.main()
