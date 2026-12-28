"""Test which template a project report uses.

Check the settings, the packaged templates, the choice between several
templates, and the words that lead a question to them.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import re
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.answering import _cued_intent
from kilin.project_type import project_type, with_project_routing
from kilin.tools import registered_tools
from kilin.tools._contract import ToolRequest
from kilin.tools._shared.report_templates import parse_template
from kilin.tools.project_summary import (
    _configuration as _config,
    SHIPPED_TEMPLATES_DIR,
    TEMPLATE_CHOOSE,
    ProjectSummarySettings,
    choose_template,
    parse_settings,
    project_templates,
    routing,
    run,
    workspace_resources,
)
from tests.kilin.tools._shared._support import bind_sources
from tests.kilin.tools.project_summary._support import (
    LAB,
    ProjectReportFixture,
)


class TestTemplates(ProjectReportFixture):

    def test_settings_and_registry(self) -> None:
        self.assertEqual(parse_settings({}, "x"), ProjectSummarySettings())
        for bad in ({"template": "../x"}, {"document_tokens": 10},
                    {"unknown": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_settings(bad, "x")
        self.assertIn("project_summary", registered_tools())
        shipped = {r.destination for r in workspace_resources(
            ProjectSummarySettings())}
        self.assertEqual(shipped, {
            "templates/project_summary/project_overview.md",
            "templates/project_summary/literature_table.md",
            "templates/project_summary/README.md",
        })

    def test_shipped_templates(self) -> None:
        for path in SHIPPED_TEMPLATES_DIR.glob("*.md"):
            shutil.copy(path, self.templates)
        found = {name: template for name, template, error in
                 project_templates(self.templates)}
        self.assertEqual(set(found),
                         {"lab_overview", "literature_table",
                          "project_overview"})
        self.assertTrue(all(found.values()))

    def test_choose(self) -> None:
        self.assertEqual(
            choose_template("write the lab overview", self.templates,
                            TEMPLATE_CHOOSE).name, "lab_overview",
        )
        self.assertEqual(
            choose_template("summarize the project", self.templates,
                            TEMPLATE_CHOOSE).name, "lab_overview",
        )
        shutil.copy(SHIPPED_TEMPLATES_DIR / "project_overview.md",
                    self.templates)
        choose = Mock(return_value=1)
        self.assertEqual(
            choose_template("summarize the project", self.templates,
                            TEMPLATE_CHOOSE, choose).name,
            "project_overview",
        )
        with self.assertRaisesRegex(ValueError, "Which project report"):
            choose_template("summarize the project", self.templates,
                            TEMPLATE_CHOOSE)

    def test_overlapping_template_names_and_ambiguous_requests(
        self,
    ) -> None:
        (self.templates / "lab.md").write_text(
            LAB.replace("Lab Overview", "Lab")
        )
        (self.templates / "lab_notes.md").write_text(
            LAB.replace("Lab Overview", "Lab Notes")
        )
        for question, expected in (
            ("write lab_notes.md for the project", "lab_notes"),
            ("make Lab Notes report", "lab_notes"),
            ("write LAB-NOTES.MD", "lab_notes"),
            ("use templates/project_summary/lab_notes.md", "lab_notes"),
            ("make lab.md report", "lab"),
            ("write the lab report", "lab"),
            ("make a collaboration report", "lab_overview"),
        ):
            with self.subTest(question=question):
                actual = choose_template(
                    question, self.templates, "lab_overview"
                )
                self.assertEqual(actual.name, expected)
        with self.assertRaisesRegex(
            ValueError, "Several project report templates match"
        ) as error:
            choose_template(
                "use lab_notes and lab", self.templates, TEMPLATE_CHOOSE
            )
        self.assertIn("`lab.md`", str(error.exception))
        self.assertIn("`lab_notes.md`", str(error.exception))

    def test_invalid_choice_does_not_start_generation(self) -> None:
        shutil.copy(
            SHIPPED_TEMPLATES_DIR / "project_overview.md", self.templates
        )
        for value in (-1, 999, True, "1", None):
            with self.subTest(value=value):
                choice = Mock(return_value=value)
                self.assertIsNone(choose_template(
                    "write a project report", self.templates,
                    TEMPLATE_CHOOSE, choice,
                ))
                result, context = self._run(
                    question="write a project report", choose=choice,
                )
                self.assertEqual(result.answer, "No template was chosen.")
                context.ask_model.assert_not_called()
                self.assertEqual(
                    context.trace.emit.call_args_list[1].args[0],
                    "tool.choice.decided",
                )
                self.assertIsNone(
                    context.trace.emit.call_args_list[1].kwargs["data"]
                    ["index"]
                )

    def test_choice_announced_to_gui_before_callback(self) -> None:
        shutil.copy(
            SHIPPED_TEMPLATES_DIR / "project_overview.md", self.templates
        )
        seen = []

        def progress(message, **details):
            seen.append(("progress", message, details))

        def choose(question, options):
            self.assertEqual(seen[0][0], "progress")
            self.assertEqual(seen[0][1], "Waiting for your choice")
            self.assertEqual(
                seen[0][2]["choice"],
                {"question": question, "options": list(options)},
            )
            return 0

        context = SimpleNamespace(
            project_root=self.root, chunks=[], progress=progress,
            done=Mock(), trace=SimpleNamespace(emit=Mock()),
            trace_turn_id="turn-1", choose=choose,
        )
        bind_sources(context)
        result = run(
            ProjectSummarySettings(),
            ToolRequest("write a project report", "write a project report"),
            context,
        )
        self.assertIn("no indexed documents", result.answer)
        self.assertEqual(
            [call.args[0] for call in context.trace.emit.call_args_list],
            ["tool.choice.proposed", "tool.choice.decided"],
        )
        self.assertEqual(
            context.trace.emit.call_args_list[0].kwargs["turn_id"],
            "turn-1",
        )

    def test_invalid_templates_and_fixed_scope(self) -> None:
        broken = self.templates / "bad_encoding.md"
        broken.write_bytes(
            b"---\nscope: project\ntitle: Bad\n---\n\xff"
        )
        found = {name: (template, error) for name, template, error in
                 project_templates(self.templates)}
        self.assertIsNone(found["bad_encoding"][0])
        self.assertTrue(found["bad_encoding"][1])
        with self.assertRaisesRegex(ValueError, "cannot be used"):
            choose_template(
                "use bad_encoding.md", self.templates, TEMPLATE_CHOOSE
            )

        from kilin.tools.generate_paper_summary import (
            SHIPPED_TEMPLATES_DIR as PAPER_TEMPLATES,
        )
        shutil.copy(PAPER_TEMPLATES / "research_briefing.md", self.templates)
        with self.assertRaisesRegex(ValueError, "individual-document"):
            choose_template(
                "use research_briefing.md", self.templates, TEMPLATE_CHOOSE
            )
        with self.assertRaisesRegex(ValueError, "individual documents"):
            choose_template(
                "make a report", self.templates, "research_briefing"
            )
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            choose_template("make a report", self.templates, "bad_encoding")

    def test_per_document_section_limit(self) -> None:
        extra = "".join(
            f"\n## Added {n} (per document)\n\n"
            "When: it uses imaging.\nDo: list the technique.\n"
            for n in range(24)
        )
        template = parse_template(
            LAB + extra, "maximum", _config.TEMPLATE_RULES
        )
        self.assertEqual(
            sum(s.source == "per_document" for s in template.sections), 26
        )
        with self.assertRaisesRegex(ValueError, "at most 26"):
            parse_template(LAB + extra + (
                "\n## Overflow (per document)\n\n"
                "When: it uses imaging.\nDo: list the technique.\n"
            ), "overflow", _config.TEMPLATE_RULES)

    def test_routing(self) -> None:
        found = routing(ProjectSummarySettings(), self.root)
        self.assertIn("Lab Overview (lab_overview): What our papers say "
                      "together", found.description)
        cues = [re.compile(cue, re.I) for cue in found.cues]
        self.assertTrue(any(c.search("write a lab overview") for c in cues))
        for type_id in ("literature", "writing"):
            project = with_project_routing(project_type(type_id), self.root)
            for question, intent in (
                ("write a lab overview of the project",
                 "templated_project_report"),
                ("summarize the whole project", "templated_project_report"),
                ("make a literature table of all the papers",
                 "templated_project_report"),
                ("wrap up everything in the collection",
                 "templated_project_report"),
                ("how many papers are in this project?", None),
            ):
                with self.subTest(type_id=type_id, question=question):
                    self.assertEqual(_cued_intent(project, question),
                                     intent)


if __name__ == "__main__":
    unittest.main()
