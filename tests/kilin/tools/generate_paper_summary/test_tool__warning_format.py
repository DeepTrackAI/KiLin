"""Keep report validation warnings readable in the approval question.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from kilin.tools.generate_paper_summary import tool
from kilin.tools.generate_paper_summary._report_template import (
    SECTION_SOURCE_REFERENCES,
    TemplateSection,
)
from tests.kilin.tools.generate_paper_summary._support import (
    ReportCompletionFixture,
)


class TestWarningFormat(ReportCompletionFixture):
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
