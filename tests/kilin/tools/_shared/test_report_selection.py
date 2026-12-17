"""Check shared report selection and the distinct policies of both tools.

Use real workspace templates and model-free choice callbacks. The tools
must preserve their selection diagnostics and routing contracts while
sharing their implementation.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from kilin.tools import generate_paper_summary as document
from kilin.tools import project_summary as project
from kilin.tools._shared.report_selection import sibling_report_entries


class TestReportSelection(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tools = (
            (document, "generate_paper_summary", document.SummarySettings),
            (project, "project_summary", project.ProjectSummarySettings),
        )
        for _, name, _ in self.tools:
            (self.root / "templates" / name).mkdir(parents=True)

    def _template(self, owner, name, title, description="Short notes."):
        """Install a minimal report with the owner's valid scope."""

        folder = self.root / "templates" / owner
        scope = "scope: project\n" if owner == "project_summary" else ""
        (folder / f"{name}.md").write_text(
            f"---\ntitle: {title}\ndescription: {description}\n"
            f"max_words: 300\n{scope}---\n\n"
            "## Notes (50-80 words)\n\nNotes.\n",
            encoding="utf-8",
        )
        return folder

    def test_choice_preserves_scope_specific_prompt_and_order(self):
        for tool, owner, _ in self.tools:
            self._template(owner, "second_report", "Second Report")
            folder = self._template(owner, "first_report", "First Report")
            prompt = ("Which report on the whole project?"
                      if tool is project else
                      "Which template should the report use?")
            for index in (0, 1, None, -1, 2, True, 0.0):
                with self.subTest(owner=owner, index=index):
                    choose = Mock(return_value=index)
                    selected = tool.choose_template(
                        "Write a report", folder, tool.TEMPLATE_CHOOSE,
                        choose,
                    )
                    choose.assert_called_once_with(prompt, (
                        "First Report (first_report)",
                        "Second Report (second_report)",
                    ))
                    if type(index) is int and 0 <= index <= 1:
                        self.assertEqual(selected.name,
                                         ("first_report", "second_report")
                                         [index])
                    else:
                        self.assertIsNone(selected)

    def test_explicit_names_precede_defaults_and_keep_diagnostics(self):
        for tool, owner, _ in self.tools:
            folder = self._template(owner, "first_report", "First Report")
            self._template(owner, "second_report", "Second Report")
            (folder / "broken.md").write_text("invalid", encoding="utf-8")
            with self.subTest(owner=owner):
                choose = Mock()
                selected = tool.choose_template(
                    "Use second_report.md", folder, "missing", choose,
                )
                self.assertEqual(selected.name, "second_report")
                prefix = ("Several project report templates" if
                          tool is project else "Several report templates")
                with self.assertRaises(ValueError) as error:
                    tool.choose_template(
                        "Use first_report.md and second_report.md", folder,
                        "first_report", choose,
                    )
                self.assertEqual(str(error.exception), (
                    f"{prefix} match this question: `first_report.md`, "
                    "`second_report.md`. Name exactly one template by "
                    "its filename."
                ))
                with self.assertRaises(ValueError) as error:
                    tool.choose_template(
                        "Use broken.md", folder, "first_report", choose,
                    )
                if tool is project:
                    self.assertTrue(str(error.exception).startswith(
                        "`broken.md` cannot be used: "
                    ))
                else:
                    self.assertFalse(str(error.exception).startswith(
                        "`broken.md` cannot be used: "
                    ))
                choose.assert_not_called()

    def test_shared_titles_do_not_bypass_namespace_resolution(self):
        for _, owner, _ in self.tools:
            self._template(owner, "shared_report", "Shared Report")
        for tool, owner, _ in self.tools:
            folder = self.root / "templates" / owner
            other = sibling_report_entries(self.root, owner)
            with self.subTest(owner=owner):
                choose = Mock()
                with self.assertRaisesRegex(ValueError, "qualified path"):
                    tool.choose_template(
                        "Write a shared report", folder,
                        tool.TEMPLATE_CHOOSE, choose, other=other,
                    )
                selected = tool.choose_template(
                    f"Use templates/{owner}/shared_report.md", folder,
                    "missing", choose, other=other,
                )
                self.assertEqual(selected.name, "shared_report")
                self.assertEqual(selected.scope, "project" if
                                 tool is project else "document")
                choose.assert_not_called()

    def test_routing_vocabulary_limits_and_truncation_remain_distinct(self):
        # The first 120 characters end inside the word after the comma.
        description = "word " * 22 + "value, boundary and more words."
        for tool, owner, settings in self.tools:
            for number in range(32):
                self._template(owner, f"report_{number:02d}",
                               f"Report {number:02d}", description)
            self._template(owner, "minutes", "Minutes")
            self._template(owner, "reserved_report", "Reserved Report")
            with self.subTest(owner=owner):
                routing = tool.routing(
                    settings(template=tool.TEMPLATE_CHOOSE), self.root,
                    (settings(template="reserved_report"),),
                )
                self.assertNotIn("Reserved Report", routing.description)
                self.assertEqual(len(routing.cues), 64)
                if tool is project:
                    self.assertIn("Report 31 (report_31)",
                                  routing.description)
                    self.assertIn("Minutes (minutes)", routing.description)
                    self.assertIn("value,…", routing.description)
                else:
                    self.assertNotIn("Report 31 (report_31)",
                                     routing.description)
                    self.assertIn("Report 28 (report_28)",
                                  routing.description)
                    self.assertIn("value…", routing.description)
                    self.assertNotIn("value,…", routing.description)
                for question, expected in (
                    ("turn this into report 00", tool is document),
                    ("build a report 00", tool is project),
                    ("report 00 across the project", tool is project),
                    ("write report 31", True),
                    ("write minutes", False),
                    ("write reserved report", False),
                ):
                    with self.subTest(question=question):
                        self.assertEqual(any(re.search(cue, question, re.I)
                                             for cue in routing.cues),
                                         expected)
                self.assertIsNone(tool.routing(
                    settings(template="report_00"), self.root,
                ))


if __name__ == "__main__":
    unittest.main()
