"""Prepare report templates and report runs without a model.

The same real tool path serves complete and partially failed report tests
without model inference or PDF rendering. The tests of settings and
templates share an empty project.

"""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin.tools import ToolRequest
from kilin.tools._registry import TOOL_GENERATE_PAPER_SUMMARY
from kilin.tools._shared.group_reading import GroupReading
from kilin.tools.generate_paper_summary import tool
from kilin.tools.generate_paper_summary._report_template import (
    ReportTemplate,
    TemplateSection,
)
from kilin.workspace_resources import templates_folder
from tests.kilin.tools._shared._support import chunk, tool_context


class TemplateFolderFixture(unittest.TestCase):
    """Prepare an empty project with a folder for report templates."""

    def setUp(self) -> None:
        """Create an empty project root for isolated tool tests.

        """

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.folder = templates_folder(
            self.root, TOOL_GENERATE_PAPER_SUMMARY
        )
        self.folder.mkdir(parents=True)


class ReportCompletionFixture(unittest.TestCase):
    """Prepare a model-free report publication context."""

    def setUp(self) -> None:
        """Build a minimal report context with no inference dependency."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.context = tool_context(
            instruct=lambda system: system,
            project_root=self.root, progress=Mock(), done=Mock(),
            trace=SimpleNamespace(emit=Mock()), trace_turn_id="t",
            model_id="fake", write_pdf=None,
        )
        self.template = ReportTemplate(
            "test", "Test Report", "", (TemplateSection(
                "Summary", words=(3, 30),
            ),),
        )
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(
            tool, "choose_template", return_value=self.template
        ))
        self.stack.enter_context(patch.object(
            tool, "_choose_paper", return_value=GroupReading(
                Path("paper.md"), (chunk("1", "Supported observation."),),
                (Path("paper.md"),), (), "named",
            ),
        ))
        self.stack.enter_context(patch.object(
            tool, "confirm_plan", return_value=("continue", False)
        ))
        self.notes = self.stack.enter_context(patch.object(
            tool, "take_notes", return_value=[(1, ["Observation [1]"])]
        ))
        self.stack.enter_context(patch.object(
            tool, "reference_entries", return_value=[]
        ))
        self.section = self.stack.enter_context(patch.object(
            tool, "_write_section",
            return_value=("A supported report contains useful results.", []),
        ))
        self.save = self.stack.enter_context(patch.object(
            tool, "save_output_file", return_value=Path("outputs/test.md")
        ))
        self.pdf = self.stack.enter_context(patch.object(
            tool, "_write_pdf", return_value=(None, "")
        ))

    def _run(self):
        """Run the real publication path with the prepared template."""

        return tool.run(
            tool.SummarySettings(), ToolRequest("Summary", "Summary"),
            self.context,
        )
