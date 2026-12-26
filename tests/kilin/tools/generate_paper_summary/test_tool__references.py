"""Test reports of papers whose reference list cannot be read.

The omission is shown, and the report is saved only if the user agrees
and nothing else is wrong.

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
