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
from kilin.tools._shared.outputs import save_output_file
from kilin.tools.generate_paper_summary import tool
from kilin.tools.generate_paper_summary._report_format import markdown_to_html
from kilin.tools.generate_paper_summary._report_template import (
    SECTION_SOURCE_CITATION,
    SECTION_SOURCE_REFERENCES,
    TemplateSection,
)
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
        # 216 Q9: the plan has no results, the template asks for findings.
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
                "named", False,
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
                (Path("paper.md"),), (), "named", False,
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


class TestUnavailableReferences(ReportCompletionFixture):
    """Keep useful summaries when the bibliography cannot be extracted."""

    def setUp(self) -> None:
        """Exercise real publication with a model-free report fixture."""

        pdf_writer = tool._write_pdf
        super().setUp()
        self.save.side_effect = save_output_file
        self.pdf.side_effect = pdf_writer
        self.context.choose = Mock(return_value=0)
        self.context.ask_model = Mock(side_effect=AssertionError(
            "No model call is needed for unavailable references."
        ))
        self.template = replace(self.template, sections=(
            TemplateSection("References", items=(2, 3),
                            source=SECTION_SOURCE_REFERENCES),
            *self.template.sections,
        ))
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))

    def test_approved_omission_preserves_report_and_pdf(self):
        """Save the existing report without inventing reference entries."""

        def render(text, staged, *, label):
            self.assertEqual(label, self.template.title)
            html = markdown_to_html(text, label=label)
            self.assertIn("<i>Validation warning:", html)
            self.assertIn("<i>Not available:", html)
            staged.write_bytes(b"Nonempty PDF writer fixture")
            return 1

        self.context.write_pdf = Mock(side_effect=render)
        output = self.root / "outputs"
        output.mkdir()
        original = output / "paper_summary.md"
        original.write_text("Existing complete report", encoding="utf-8")
        original_pdf = output / "paper_summary.pdf"
        original_pdf.write_bytes(b"Existing complete PDF")
        previous = output / "paper_summary_with_warnings.md"
        previous.write_text("Existing warning report", encoding="utf-8")
        result = self._run()
        self.context.choose.assert_called_once()
        question, choices = self.context.choose.call_args.args
        self.assertIn("References lists 0 items", question)
        self.assertIn("reference list could not be read", question)
        self.assertEqual(choices, ("Save report anyway",))
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(result.summary["reason"], "report_validation")
        self.assertFalse(result.summary["valid"])
        self.assertTrue(result.summary["validation_override"])
        self.assertTrue(result.summary["reading_complete"])
        self.assertEqual(len(result.evidence), 1)
        self.assertEqual(result.summary["saved"],
                         "outputs/paper_summary_with_warnings-2.md")
        self.assertEqual(result.summary["saved_pdf"],
                         "outputs/paper_summary_with_warnings-2.pdf")
        text = (self.root / result.summary["saved"]).read_text(
            encoding="utf-8"
        )
        self.assertIn("## References\n*Not available:", text)
        self.assertIn("## Summary\nA supported report", text)
        self.assertIn("References lists 0 items", text)
        self.assertIn("reference list could not be read", text)
        self.assertIn(text.strip(), result.answer)
        self.assertNotIn("Done:", result.answer)
        self.context.write_pdf.assert_called_once()
        self.assertEqual(self.context.write_pdf.call_args.args[0], text)
        self.assertTrue((self.root / result.summary["saved_pdf"]).is_file())
        self.assertEqual(original.read_text(encoding="utf-8"),
                         "Existing complete report")
        self.assertEqual(original_pdf.read_bytes(), b"Existing complete PDF")
        self.assertEqual(previous.read_text(encoding="utf-8"),
                         "Existing warning report")
        self.context.ask_model.assert_not_called()
        self.assertNotIn("References", [
            name for name, _ in self.section.call_args.args[4]
        ])

    def test_omission_without_length_warning_still_requires_approval(self):
        """A disclosed omission is not a validated report on its own."""

        self.template = replace(self.template, sections=(
            replace(self.template.sections[0], items=None),
            self.template.sections[1],
        ))
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))
        result = self._run()
        self.context.choose.assert_called_once()
        self.assertTrue(result.summary["validation_override"])
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.summary["problems"], [
            "References: the paper's reference list could not be read."
        ])

    def test_declined_or_invalid_choice_does_not_save(self):
        for choice in (None, -1, 1, True):
            with self.subTest(choice=choice):
                self.context.choose.reset_mock()
                self.context.choose.return_value = choice
                result = self._run()
                self.context.choose.assert_called_once()
                self.assertEqual(result.summary["status"], "incomplete")
                self.assertFalse(result.summary["validation_override"])
                self.save.assert_not_called()
                self.pdf.assert_not_called()

    def test_no_choice_callback_does_not_save(self):
        del self.context.choose
        result = self._run()
        self.assertEqual(result.summary["status"], "incomplete")
        self.assertFalse(result.summary["validation_override"])
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def test_only_citation_and_omission_are_not_approvable(self):
        self.template = replace(self.template, sections=(
            TemplateSection("Citation", source=SECTION_SOURCE_CITATION),
            self.template.sections[0],
        ))
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))
        result = self._run()
        self.assertEqual(result.summary["status"], "incomplete")
        self.assertFalse(result.summary["valid"])
        self.context.choose.assert_not_called()
        self.section.assert_not_called()
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def test_omission_does_not_override_invalid_prose(self):
        for content in ("", "Observation [99].", "## Unexpected\n\nText"):
            with self.subTest(content=content):
                self.section.return_value = (content, [])
                result = self._run()
                self.assertFalse(result.summary["valid"])
                self.context.choose.assert_not_called()
                self.save.assert_not_called()
                self.pdf.assert_not_called()

    def test_omission_does_not_rescue_failed_synthesis(self):
        self.section.side_effect = IncompleteModelResponse(
            "Truncated", reason="token_limit", raw_text="Unsafe text"
        )
        result = self._run()
        self.assertEqual(result.summary["status"], "incomplete")
        self.assertFalse(result.summary["valid"])
        self.context.choose.assert_not_called()
        self.save.assert_not_called()
        self.pdf.assert_not_called()
        self.assertNotIn("Unsafe text", result.answer)

    def test_omission_with_incomplete_reading_cannot_be_approved(self):
        group = GroupReading(
            Path("paper.md"),
            (chunk("1", "First observation."),
             chunk("2", "Unread observation.", line=10)),
            (Path("paper.md"),), (), "named", False,
        )
        self.stack.enter_context(patch.object(
            tool, "_choose_paper", return_value=group
        ))
        self.stack.enter_context(patch.object(
            GroupReading, "parts", return_value=[[0], [1]]
        ))
        result = self._run()
        self.assertEqual(result.summary["passages_read"], 1)
        self.assertFalse(result.summary["valid"])
        self.context.choose.assert_not_called()
        self.save.assert_not_called()
        self.pdf.assert_not_called()

    def test_omission_with_surviving_sections_keeps_partial_recovery(self):
        self.template = replace(self.template, sections=(
            *self.template.sections,
            TemplateSection("Conclusion", words=(3, 30)),
        ))
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))
        self.section.side_effect = [
            ("A supported report contains useful results.", []),
            IncompleteModelResponse("Truncated", reason="token_limit"),
        ]
        result = self._run()
        self.assertEqual(result.summary["status"], "partial")
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.summary["saved"],
                         "outputs/paper_summary_partial.md")
        self.assertEqual([item["item"] for item in
                          result.summary["incomplete_items"]], ["Conclusion"])
        self.context.choose.assert_not_called()
        self.pdf.assert_not_called()
        text = (self.root / result.summary["saved"]).read_text(
            encoding="utf-8"
        )
        self.assertIn("## References\n*Not available:", text)
        self.assertIn("## Summary\nA supported report", text)
        self.assertIn("Not completed: Truncated", text)

    def test_complete_unheaded_bibliography_uses_real_extractor(self):
        """Select unusual entries without triggering warning publication."""

        from kilin.sources._extraction import PdfPageExtraction
        from kilin.tools._shared.references import reference_entries
        from tests.kilin.tools._shared._pdf_support import pdf_chunk

        fixture = (Path(__file__).resolve().parents[3] / "fixtures"
                   / "references" / "synthetic_59.txt")
        path = Path("paper.pdf")
        pages = fixture.read_text(encoding="utf-8").split("\f")
        passages = tuple(
            replace(pdf_chunk(str(n), page, page=n, path=path.name),
                    pdf_extraction=PdfPageExtraction(n, "native"))
            for n, page in enumerate(pages, 1)
        )
        self.stack.enter_context(patch.object(
            tool, "_choose_paper", return_value=GroupReading(
                path, passages, (path,), (), "named", False,
            ),
        ))
        self.stack.enter_context(patch.object(
            tool, "reference_entries", new=reference_entries,
        ))
        self.context.ask_model.side_effect = None
        self.context.ask_model.return_value = "46, 49, 59"
        result = self._run()
        self.assertTrue(result.summary["valid"])
        self.assertEqual(result.summary["saved"],
                         "outputs/paper_summary.md")
        self.context.choose.assert_not_called()
        self.context.ask_model.assert_called_once()
        text = (self.root / result.summary["saved"]).read_text(
            encoding="utf-8",
        )
        self.assertIn("- See Supplemental Material at ", text)
        self.assertIn("- The normalization is arbitrary.", text)
        self.assertIn("- F. Example, An estimation method", text)
        self.assertNotIn("Not available:", text)
        self.assertNotIn("120603-6", text)

    def test_readable_references_keep_normal_publication(self):
        tool.reference_entries.return_value = [
            "First actual reference", "Second actual reference",
        ]
        self.context.ask_model.side_effect = None
        self.context.ask_model.return_value = "1, 2"
        result = self._run()
        self.assertTrue(result.summary["valid"])
        self.assertEqual(result.summary["saved"], "outputs/paper_summary.md")
        self.context.choose.assert_not_called()
        text = (self.root / result.summary["saved"]).read_text(
            encoding="utf-8"
        )
        self.assertIn("- First actual reference\n- Second actual reference",
                      text)
        self.assertNotIn("Not available:", text)


if __name__ == "__main__":
    unittest.main()
