"""Reject incomplete or invalid reports before creating output artifacts.

Use one deterministic source and a minimal template to exercise the real
report publication boundary without loading models or reading PDFs.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from kilin._model_completion import IncompleteModelResponse
from kilin.source_views import UnavailableMember
from kilin.tools import ToolRequest
from kilin.tools._shared.group_reading import GroupReading
from kilin.tools._shared.report_templates import (
    SECTION_SOURCE_REFERENCES,
    TemplateSection,
)
from kilin.tools.generate_paper_summary import tool
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.generate_paper_summary._support import (
    ReportCompletionFixture,
)


class TestReportCompletion(ReportCompletionFixture):
    """Publish only reports which have usable notes and pass validation."""

    def test_invalid_report_never_publishes_files(self) -> None:
        """Do not save invalid Markdown or invoke the PDF writer."""

        self.section.return_value = ("", ["Section remained empty"])
        result = self._run()
        self.assertEqual(result.summary["status"], "incomplete")
        self.assertFalse(result.summary["valid"])
        self.assertTrue(result.summary["problems"])
        self.assertIsNone(result.summary["saved"])
        self.assertIsNone(result.summary["saved_pdf"])
        self.assertEqual(result.evidence, ())
        self.assertIn("No report file was saved", result.answer)
        self.assertNotIn("Done:", result.answer)
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def test_valid_report_keeps_existing_publication_behavior(self) -> None:
        """Preserve successful report writing and source evidence."""

        result = self._run()
        self.assertTrue(result.summary["valid"])
        self.assertEqual(result.summary["saved"], "outputs/test.md")
        self.assertIn("Done:", result.answer)
        self.assertEqual(len(result.evidence), 1)
        self.save.assert_called_once()
        self.pdf.assert_called_once()

    def test_no_usable_notes_stops_before_section_writing(self) -> None:
        """Do not synthesize a scientific report from an empty note set."""

        self.notes.return_value = [(1, [])]
        with self.assertRaises(IncompleteModelResponse) as failure:
            self._run()
        self.assertEqual(failure.exception.reason, "no_notes")
        self.section.assert_not_called()
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def test_incomplete_reading_never_reaches_publication(self) -> None:
        """Stop on the typed failure rather than consume partial notes."""

        self.notes.side_effect = IncompleteModelResponse(
            "Truncated notes", reason="token_limit", finish_reason="length"
        )
        with self.assertRaises(IncompleteModelResponse):
            self._run()
        self.section.assert_not_called()
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def _headline_template(self):
        """Use a short generated headline instead of the fixture title."""

        self.template = replace(self.template, headline_characters=10)
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))

    def test_approved_headline_warning_saves_both_files(self):
        self._headline_template()
        self.context.ask_model = Mock(side_effect=[
            "A very long headline", "Still too long",
        ])
        self.context.choose = Mock(return_value=0)
        self.save.return_value = Path("outputs/paper_summary_with_warnings.md")
        self.pdf.return_value = (
            Path("outputs/paper_summary_with_warnings.pdf"), None,
        )
        result = self._run()
        self.assertEqual(self.context.ask_model.call_count, 2)
        self.context.choose.assert_called_once()
        question, choices = self.context.choose.call_args.args
        self.assertIn("The headline has 14 characters", question)
        self.assertEqual(choices, ("Save report anyway",))
        self.assertFalse(result.summary["valid"])
        self.assertTrue(result.summary["validation_override"])
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(result.summary["reason"], "report_validation")
        self.assertEqual(result.summary["saved_pdf"],
                         "outputs/paper_summary_with_warnings.pdf")
        self.assertEqual(len(result.evidence), 1)
        self.save.assert_called_once()
        self.assertEqual(self.save.call_args.args[1],
                         "paper_summary_with_warnings.md")
        text = self.save.call_args.args[2]
        self.assertTrue(text.startswith("# Still too long\n"))
        self.assertIn("Validation warning:", text)
        self.assertIn("The headline has 14 characters", text)
        self.pdf.assert_called_once()
        self.assertEqual(self.pdf.call_args.args[0], text)
        self.assertIn(text.strip(), result.answer)
        self.assertNotIn("Done:", result.answer)

    def test_successful_headline_repairs_do_not_prompt(self):
        self._headline_template()
        self.context.ask_model = Mock(side_effect=[
            "A very long headline", "Still too long", "Finding",
        ])
        self.context.choose = Mock(return_value=0)
        result = tool.run(
            tool.SummarySettings(repair_attempts=2),
            ToolRequest("Summary", "Summary"), self.context,
        )
        self.assertEqual(self.context.ask_model.call_count, 3)
        self.assertEqual(result.summary["repairs"], 2)
        self.assertTrue(result.summary["valid"])
        self.context.choose.assert_not_called()
        self.assertEqual(self.save.call_args.args[1], "paper_summary.md")

    def test_word_limit_warning_is_approvable(self):
        self.section.return_value = ("Short", [])
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.context.choose.assert_called_once()
        self.assertTrue(result.summary["validation_override"])
        self.assertFalse(result.summary["valid"])
        self.assertIn("Summary has 1 words", self.save.call_args.args[2])

    def test_unknown_numbers_are_an_approvable_warning(self):
        # A plan has no results, but the template asks for findings.
        self.section.return_value = (
            "In water, the diffusion coefficient was measured at 1.2 [1].", [],
        )
        self.context.choose = Mock(return_value=0)
        result = self._run()
        problem = "Summary names numbers that paper.md does not contain: 1.2."
        self.context.choose.assert_called_once()
        self.assertIn(problem, self.context.choose.call_args.args[0])
        self.assertTrue(result.summary["validation_override"])
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.summary["problems"], [problem])
        name, text = self.save.call_args.args[1:3]
        self.assertEqual(name, "paper_summary_with_warnings.md")
        self.assertIn(f"- {problem}", text)

    def test_only_numbers_of_the_saved_text_are_a_warning(self):
        # The report is too long, so the section loses its last sentence.
        self.template = replace(
            self.template, max_total_words=10,
            sections=(TemplateSection("Summary", words=(3, 12)),),
        )
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))
        late = "The ferry was late at low water."
        unknown = "The delay grew by 1.2 minutes."
        problem = "Summary names numbers that paper.md does not contain: 1.2."
        for text, saved, problems in (
            (f"{late} {unknown}", late, []),
            (f"{unknown} {late}", unknown, [problem]),
        ):
            with self.subTest(text=text):
                self.section.return_value = (text, [])
                self.context.choose = Mock(return_value=0)
                result = self._run()
                self.assertEqual(result.summary["problems"], problems)
                self.assertEqual(self.context.choose.called, bool(problems))
                self.assertIn(f"## Summary\n{saved}\n",
                              self.save.call_args.args[2])

    def test_unknown_numbers_without_approval_are_not_saved(self):
        self.section.return_value = ("The result was 1.2 at the end.", [])
        for choose in (Mock(return_value=None), None):
            with self.subTest(choose=choose):
                self.context.choose = choose
                result = self._run()
                self.assertEqual(result.summary["status"], "incomplete")
                self.assertIn("does not contain: 1.2.", result.answer)
        self.save.assert_not_called()

    def test_unknown_number_in_the_headline_is_a_warning(self):
        self.template = replace(self.template, headline_characters=40)
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))
        self.context.ask_model = Mock(return_value="Crowding costs 35 %")
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.assertEqual(result.summary["problems"], [
            "The headline names numbers that paper.md does not contain: 35."
        ])

    def test_partial_report_names_unknown_numbers_without_asking(self):
        self.stack.enter_context(patch.object(
            tool, "_choose_paper", return_value=GroupReading(
                Path("paper.md"), (chunk("1", "Supported observation."),),
                (Path("paper.md"),),
                (UnavailableMember(Path("supplement.md"), "unindexed"),),
                "named",
            ),
        ))
        self.section.return_value = ("The result was 1.2 at the end.", [])
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.context.choose.assert_not_called()
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.summary["status"], "partial")
        self.assertIn(
            "> Summary names numbers that paper.md does not contain: 1.2.",
            self.save.call_args.args[2],
        )

    def test_numbers_of_the_document_are_no_warning(self):
        self.stack.enter_context(patch.object(
            tool, "_choose_paper", return_value=GroupReading(
                Path("paper.md"), (chunk("1", "It was 1.2 at 37 °C."),),
                (Path("paper.md"),), (), "named",
            ),
        ))
        self.section.return_value = ("The result was 1.2 at 37 °C [1].", [])
        self.assertTrue(self._run().summary["valid"])

    def test_declined_warning_does_not_save(self):
        self.section.return_value = ("Short", [])
        self.context.choose = Mock(return_value=None)
        result = self._run()
        self.context.choose.assert_called_once()
        self.assertFalse(result.summary["validation_override"])
        self.assertEqual(result.summary["status"], "incomplete")
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def test_warning_without_callback_does_not_save(self):
        self.section.return_value = ("Short", [])
        result = self._run()
        self.assertFalse(result.summary["validation_override"])
        self.assertEqual(result.summary["status"], "incomplete")
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def test_empty_section_cannot_be_approved(self):
        self.section.return_value = ("", [])
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.context.choose.assert_not_called()
        self.assertFalse(result.summary["valid"])
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def test_invalid_citation_cannot_be_approved(self):
        self.section.return_value = ("Unsupported observation [99].", [])
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.context.choose.assert_not_called()
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.evidence, ())
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def test_missing_references_cannot_be_approved(self):
        self.template = replace(self.template, sections=(
            TemplateSection("References", items=(2, 3),
                            source=SECTION_SOURCE_REFERENCES),
        ))
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.context.choose.assert_not_called()
        self.assertFalse(result.summary["valid"])
        self.assertIn("reference list could not be read", result.answer)
        self.save.assert_not_called()
        self.pdf.assert_not_called()


class TestWarningFormat(ReportCompletionFixture):
    """Keep the warnings readable in the question."""

    def test_single_warning_has_its_own_bulleted_line(self):
        self.section.return_value = ("Short", [])
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.assertTrue(result.summary["validation_override"])
        self.assertEqual(len(result.summary["problems"]), 1)
        self.context.choose.assert_called_once_with(
            "The report has the following validation warnings:\n\n"
            + "\u2022 " + result.summary["problems"][0]
            + "\n\nSave the report despite these warnings?",
            ("Save report anyway",),
        )

    def test_multiple_warnings_are_separated_from_omission_notice(self):
        self.template = replace(self.template, sections=(
            *self.template.sections,
            TemplateSection("References", items=(2, 3),
                            source=SECTION_SOURCE_REFERENCES),
        ))
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.assertTrue(result.summary["validation_override"])
        problems = result.summary["problems"]
        self.assertEqual(len(problems), 2)
        self.assertIn("References lists 0 items", problems[0])
        self.assertIn("reference list could not be read", problems[1])
        self.context.choose.assert_called_once_with(
            "The report has the following validation warnings:\n\n"
            + "\u2022 " + problems[0] + "\n\u2022 " + problems[1]
            + "\n\nUnavailable references will remain explicitly marked."
            + "\n\nSave the report despite these warnings?",
            ("Save report anyway",),
        )


if __name__ == "__main__":
    unittest.main()
