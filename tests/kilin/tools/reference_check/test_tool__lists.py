"""Test which reference list of a paper is checked.

Check papers with several lists, with a list that has no heading, and
without any list.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import re
import unittest
from unittest.mock import Mock

from kilin.tools.reference_check.tool import check_references
from tests.kilin.sources._pdf_support import Page, make_pdf
from tests.kilin.tools._shared._references_support import pdf_page
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.reference_check._support import (
    PAPER,
    ReferenceCheckFixture,
)


class TestReferenceLists(ReferenceCheckFixture):

    def test_one_of_several_reference_lists_is_checked(self) -> None:
        supplement = (
            "Supplementary Information\n"
            "The supplement extends the analysis [1], [2].\n"
            "Supplementary References\n"
            "1. Extra, A. A supplementary study of brain cells. Cell 1, "
            "2 (2020).\n"
            "2. Extra, B. Another supplementary study of tissue. Cell 3, "
            "4 (2021).\n"
        )
        self.chunks[0] = chunk("p1", PAPER + supplement, path="paper.md")
        cases = (
            # (answer to the question, question, references, note part)
            (1, "check the references of paper.md", 2, "you chose"),
            (None, "check the supplementary references of paper.md", 2,
             "the question names"),
            (None, "check the main references of paper.md", 5,
             "the question names"),
        )
        for answer, question, count, note in cases:
            with self.subTest(question=question, answer=answer):
                choose = Mock(return_value=answer)
                result, context = self._run_with_choice(
                    choose, question, verify=False
                )
                self.assertEqual(result.summary["references"], count)
                self.assertIn(note, result.summary["reference_list"])
                self.assertIn(note, result.answer)
                asked = "you chose" in note
                self.assertEqual(choose.called, asked)
                if asked:
                    labels = choose.call_args.args[1]
                    self.assertEqual(
                        labels,
                        ("References (5 entries, 1–5)",
                         "Supplementary References (2 entries, 1–2)"),
                    )
        # The supplement's citations cite its own list.
        result, _ = self._run_with_choice(
            Mock(return_value=1), "check paper.md", verify=False
        )
        self.assertEqual(result.summary["uncited"], [])
        # Nobody to ask: the first list, and the answer says so.
        result, _ = self._run_with_choice(None, "check paper.md",
                                          verify=False)
        self.assertEqual(result.summary["references"], 5)
        self.assertIn("the first", result.answer)
        # Cancelled: nothing is checked.
        result, _ = self._run_with_choice(
            Mock(return_value=None), "check paper.md", verify=False
        )
        self.assertIn("No reference list was chosen", result.answer)
        self.assertNotIn("references", result.summary)

    def test_methods_behind_the_list_cite_it(self) -> None:
        for heading, first, second, listed in (
            ("STAR★METHODS", "(Abel, 2019)", "(Brook, 2020)", "{work}"),
            ("Online Methods", "[Abe19]", "[Bro20]", "[{label}] {work}"),
        ):
            text = (
                f"Kites fly well {first}.\n\nReferences\n" + "".join(
                    listed.format(label=label, work=work) + "\n"
                    for label, work in (
                        ("Abe19", "Abel, R., 2019. Kites. J. Wind 1, 2–3."),
                        ("Bro20", "Brook, M., 2020. Silk. J. Wind 4, 5–6."),
                        ("Col21", "Cole, S., 2021. Sand. J. Wind 7, 8–9.")))
                + f"{heading}\nTheir strings are made of silk {second}.\n")
            with self.subTest(heading=heading):
                report = check_references(
                    Path("a.pdf"), (pdf_page(text),), None, ())
                self.assertEqual(
                    [citation.numbers for citation in report.scan.citations],
                    [(1,), (2,)])
                self.assertEqual(report.scan.uncited, (3,))
                self.assertEqual(report.scan.unresolved, ())

    def test_untitled_supplement_verifies_its_citing_claim(self) -> None:
        main_body, entries = PAPER.split("References\n")
        first, rest = entries.split("2. Mijalkov", 1)
        second, rest = ("2. Mijalkov" + rest).split("3. Chang", 1)
        supplement = (
            second.replace("2. Mijalkov", "1. Mijalkov", 1)
            + first.replace("1. Sporns", "2. Sporns", 1)
            + "3. Chang" + rest
        )
        self.chunks[0] = chunk(
            "p1", main_body + entries
            + "\nThe supplement uses the graph software [1].\n\n"
            + supplement, path="paper.md",
        )

        def ask_model(system: str, prompt: str, tokens: int) -> str:
            """Check the selected claim and return a supported quotation."""
            self.assertIn("The supplement uses the graph software", prompt)
            self.assertNotIn("We followed the protocol", prompt)
            return (
                "VERDICT: supported\n"
                "QUOTE: BRAPH: A graph theory software for the analysis "
                "of brain connectivity\nCOMMENT: Correct work."
            )

        result, context = self._run(
            (Path("paper.md"), "named"), choose=Mock(return_value=1),
            ask=ask_model, verify=True, retry_passages=False,
        )
        self.assertEqual(result.summary["references"], 5)
        self.assertEqual(result.summary["claims_checked"], 1)
        self.assertEqual(result.summary["citations"], 1)
        self.assertEqual(result.summary["uncited"], [2, 3, 4, 5])
        context.ask_model.assert_called_once()
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8"
        )
        self.assertIn("The supplement uses the graph software", report)
        self.assertNotIn("We followed the protocol", report)

    def test_adjacent_lists_without_body_are_not_assessed(self) -> None:
        body, entries = PAPER.split("References\n")
        self.chunks[0] = chunk(
            "p1", body + entries + "\n" + entries, path="paper.md",
        )
        result, context = self._run_with_choice(
            Mock(return_value=1), "check paper.md", verify=True,
        )
        self.assertEqual(result.summary["references"], 5)
        self.assertEqual(result.summary["claims_checked"], 0)
        self.assertEqual(result.summary["uncited"], [])
        self.assertIn("citations and claims were not assessed", result.answer)
        context.ask_model.assert_not_called()

    def test_unheaded_parenthesis_list_keeps_matching_and_citations(self):
        """Match references without counting the bibliography as citations."""

        body, refs = PAPER.split("References\n")
        for number in range(1, 6):
            refs = refs.replace(f"{number}. ", f"{number}) ", 1)
        self.chunks[0] = chunk("p1", body + refs, path="paper.md")
        result, context = self._run(
            (Path("paper.md"), "named"), verify=False,
        )
        self.assertEqual(result.summary["references"], 5)
        self.assertEqual(result.summary["numbers_printed"], 5)
        self.assertEqual(result.summary["found"], 1)
        self.assertEqual(result.summary["probable"], 1)
        self.assertEqual(result.summary["citations"], 4)
        self.assertEqual(result.summary["uncited"], [5])
        context.ask_model.assert_not_called()

    def test_protocol_with_identifiers_is_not_a_reference_list(self):
        """Report uncertain detection without interpreting instructions."""

        protocol = "".join(
            f"{n}) Follow the measurement procedure described in "
            f"https://doi.org/10.1000/example{n}.\n"
            for n in range(1, 7)
        )
        self.chunks[0] = chunk("p1", protocol, path="paper.md")
        result, context = self._run(
            (Path("paper.md"), "named"), verify=False,
        )
        self.assertIn("no reference list", result.answer)
        self.assertIn("reliably", result.answer)
        self.assertIsNone(result.summary["report"])
        self.assertFalse((self.root / "outputs").exists())
        context.ask_model.assert_not_called()

    def test_paragraphs_that_are_no_references_are_named(self) -> None:
        body, refs = PAPER.split("References\n")
        before, last = refs.strip().replace("\n", "\n\n").split("5. ")
        notes = [
            "Our thanks [1] go to the whole team and to all guests.",
            "No funding.", "We baked a cake.", "It was eaten at once.",
        ]
        for count, words in (
            (1, "1 paragraph in the list does not look like a reference and "
                "was left out: “Our thanks ⁽¹⁾ go to the whole …”."),
            (4, "4 paragraphs in the list do not look like references and "
                "were left out: “Our thanks ⁽¹⁾ go to the whole …”; “No "
                "funding.”; “We baked a cake.”; … and 1 more."),
        ):
            with self.subTest(count=count):
                text = "\n\n".join((
                    body.strip(), "# References", before.strip(),
                    *notes[:count], f"5. {last}", ""))
                self.chunks[0] = chunk("p1", text, path="paper.md")
                result, _ = self._run((Path("paper.md"), "named"),
                                      verify=False)
                self.assertEqual(result.summary["references"], 5)
                self.assertEqual(result.summary["uncited"], [5])
                self.assertIn(f"*{words}*", result.answer)
                report = self.root / result.summary["report"]
                self.assertIn(words, report.read_text(encoding="utf-8"))

    def test_labels_in_place_of_numbers(self) -> None:
        text = PAPER
        for number, label in enumerate(
                ("Spo05", "MKP+17", "CMV25", "LBH15", "Nev20"), start=1):
            text = text.replace(f"\n{number}. ", f"\n[{label}] ")
            text = text.replace(f"[{number}", f"[{label}").replace(
                f", {number}]", f", {label}]")
        self.chunks[0] = chunk("p1", text, path="paper.md")
        result, _ = self._run((Path("paper.md"), "named"), verify=False,
                              max_listed=5)
        self.assertEqual(result.summary["citation_style"], "brackets")
        self.assertEqual(result.summary["citations"], 4)
        self.assertEqual(result.summary["uncited"], [5])
        self.assertIn("- **2.** [MKP+17] Mijalkov, M. et al. BRAPH",
                      result.answer)
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8")
        self.assertIn("### 2. (number inferred) [MKP+17] Mijalkov, M. et al.",
                      report)
        self.assertIn("implements these measures **⁽²,³⁾**.", report)

    def test_numbered_list_that_is_cited_by_author_and_year(self) -> None:
        for text, style, citations, uncited in (
            ("Kites fly (Abel, 2019; Brook and Cole 2018).", "author_year", 1,
             [3]),
            # Names behind which the numbers stand.
            ("Abel (2019) [1] and Brook and Cole (2018) [2] fly them [3].",
             "brackets", 3, []),
        ):
            self.chunks[0] = chunk(
                "p1", f"# Kites\n\n{text}\n\n## References\n\n"
                "1. Abel, R. (2019). Kites in spring. J. Wind 3, 4–5.\n"
                "2. Brook, M., & Cole, S. (2018). Sand. J. Wind 2, 3–4.\n"
                "3. Dunn, I. (2017). Silk. J. Wind 1, 2–3.\n",
                path="paper.md")
            with self.subTest(text=text):
                result, _ = self._run((Path("paper.md"), "named"),
                                      verify=False, max_listed=5)
                self.assertEqual(result.summary["citation_style"], style)
                self.assertEqual(result.summary["citations"], citations)
                self.assertEqual(result.summary["uncited"], uncited)

    def test_raised_number_in_a_paper_with_labels(self) -> None:
        lines = ("Kites fly well in spring [Abe19]. Their long tails",
                 "help them [BC16]. They are old.", "References",
                 "[Abe19] R. Abel. Kites in spring. J. Wind, 3:156, 2019.",
                 "[BC16] M. Brook and S. Cole. The book of kites and their "
                 "strings. Sand Press, 2016.")
        pdf = make_pdf(Page(words=(
            (72, 700, lines[0]), (276, 704, "1", 6),
            *((72, 686 - 14 * row, line)
              for row, line in enumerate(lines[1:])))))
        text = "\n".join((f"{lines[0]}1", *lines[1:]))
        report = check_references(
            Path("paper.pdf"), (pdf_page(text),), pdf, ())
        self.assertEqual(
            [citation.numbers for citation in report.scan.citations],
            [(1,), (2,)])

    def test_authors_and_year_as_labels(self) -> None:
        text = PAPER
        for number, label in enumerate((
                "Sporns, 2005", "Mijalkov et al., 2017", "Chang et al., 2025",
                "LBH, 2015", "Never, 2020"), start=1):
            text = text.replace(f"\n{number}. ", f"\n[{label}] ")
            text = text.replace(f"[{number}", f"[{label}").replace(
                f", {number}]", f"; {label}]")
        text = text.replace("protocol of [Mijalkov et al., 2017]",
                            "protocol of Mijalkov et al. [2017]")
        self.chunks[0] = chunk("p1", text, path="paper.md")
        result, _ = self._run((Path("paper.md"), "named"), verify=False,
                              max_listed=5)
        self.assertEqual(result.summary["citation_style"], "author_year")
        self.assertEqual(result.summary["citations"], 4)
        self.assertEqual(result.summary["uncited"], [5])
        self.assertIn("- **2.** [Mijalkov et al., 2017] Mijalkov, M. et al. "
                      "BRAPH", result.answer)
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8")
        self.assertIn("protocol of **Mijalkov et al. [2017]**.", report)

    def test_references_that_are_endnotes_of_word(self) -> None:
        body, refs = PAPER.split("References\n")
        works = re.split(r"(?m)^\d\. ", refs)[1:]
        remarks = ["Smith, J., flew the kites.", "We thank a guest (2020)."]
        for works, remarks, found in (
            (works, remarks, True), (works[:2], remarks, True),
            (works[:1], [], False), (works[:2], [*remarks, "None."], False),
        ):
            notes = [*remarks, *(" ".join(work.split()) for work in works)]
            with self.subTest(works=len(works), remarks=len(remarks)):
                text = "\n\n".join((body, *(
                    f"Endnote {number}: {note}"
                    for number, note in enumerate(notes, start=1)), ""))
                # Passages of a file share lines.
                self.chunks[:] = [
                    chunk("p1", text, path="letter.docx"),
                    chunk("p2", text[text.rindex("Endnote"):],
                          path="letter.docx", line=9)]
                result, _ = self._run(
                    (Path("letter.docx"), "named"),
                    question="check the references of letter.docx")
                self.assertIsNone(result.summary["report"])
                self.assertEqual(result.answer, (
                    "I can't check the references of letter.docx yet, because "
                    "they are endnotes of Word. I need a PDF version: in "
                    "Word, number the endnotes 1, 2, 3, save the file as a "
                    "PDF, and add that PDF to the project. Then ask me again."
                ) if found else (
                    "I found no reference list in letter.docx that could be "
                    "reliably identified in the indexed text."))

    def test_paper_without_reference_list(self) -> None:
        self.chunks[0] = chunk("p1", "Just text [1] here.\n", path="paper.md")
        result, _ = self._run((Path("paper.md"), "named"))
        self.assertIn("no reference list", result.answer)
        self.assertIsNone(result.summary["report"])
        self.assertFalse((self.root / "outputs").exists())


if __name__ == "__main__":
    unittest.main()
