"""Compose project instructions into report text, never into its notes.

Run the real reading, headline and section calls of a shipped template with
a fake model. No model, PDF renderer or network is needed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from kilin._instructions import InstructionContext
from kilin.project_type import project_type
from kilin.tools import ToolRequest
from kilin.tools._shared.document_notes import take_notes
from kilin.tools._shared.group_reading import GroupReading
from kilin.tools.generate_paper_summary import tool
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.generate_paper_summary import (
    _support as report_fixtures,
)

READING = "You read one part of a document for KíLín and take notes."
STUDY = (
    "Ten synthetic recordings of fixed fluorescent beads were used. Each had "
    "120 frames with a nominal exposure time of 25 ms under 532 nm "
    "illumination."
)


class TestReportInstructions(unittest.TestCase):
    """Write a popular-science report with the instructions of a project."""

    def setUp(self):
        """Use the shipped template and the literature instructions."""

        self.section_writer = tool._write_section
        report_fixtures.ReportCompletionFixture.setUp(self)
        self.template = tool.load_template(
            "popular_science_summary", tool.SHIPPED_TEMPLATES_DIR
        )
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))
        self.stack.enter_context(patch.object(
            tool, "_choose_paper", return_value=GroupReading(
                Path("study_a.txt"),
                (chunk("1", STUDY, path="study_a.txt"),),
                (Path("study_a.txt"),), (), "named",
            ),
        ))
        self.notes.side_effect = take_notes
        self.section.side_effect = self.section_writer
        self.literature = project_type("literature").system_prompt
        self.context.instruct = InstructionContext(self.literature).compose
        self.context.trace.include_content = False

    def test_notes_are_isolated_and_prose_is_composed(self):
        """Read literally, then write with the project instructions."""

        def model(system, prompt, tokens):
            if READING in system:
                return "- Ten recordings with 120 frames at 25 ms [1]"
            return "Ten recordings of 120 frames each were compared [1]."

        self.context.ask_model = Mock(side_effect=model)
        question = (
            "Write a report of study_a.txt using the "
            "popular_science_summary template. Explicitly retain its "
            "synthetic-data status."
        )
        tool.run(
            tool.SummarySettings(repair_attempts=0),
            ToolRequest(question, question), self.context,
        )
        systems = [c.args[0] for c in self.context.ask_model.call_args_list]
        self.assertTrue(systems[0].startswith(READING))
        self.assertGreater(len(systems), 2)
        for system in systems[1:]:
            self.assertNotIn(READING, system)
            self.assertTrue(system.startswith(f"{self.literature}\n\n"))


if __name__ == "__main__":
    unittest.main()
