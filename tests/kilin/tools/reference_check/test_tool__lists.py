"""Test which reference list of a paper is checked.

Check papers with several lists, with a list that has no heading, and
without any list.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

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

    def test_paper_without_reference_list(self) -> None:
        self.chunks[0] = chunk("p1", "Just text [1] here.\n", path="paper.md")
        result, _ = self._run((Path("paper.md"), "named"))
        self.assertIn("no reference list", result.answer)
        self.assertIsNone(result.summary["report"])
        self.assertFalse((self.root / "outputs").exists())


if __name__ == "__main__":
    unittest.main()
