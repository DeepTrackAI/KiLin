"""Reject incomplete or invalid reports before creating output artifacts.

Use one deterministic source and a minimal template to exercise the real
report publication boundary without loading models or reading PDFs.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin._model_completion import IncompleteModelResponse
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


if __name__ == "__main__":
    unittest.main()
