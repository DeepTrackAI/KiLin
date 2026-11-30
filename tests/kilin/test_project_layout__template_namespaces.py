"""Check the namespaced template contract and report selection.

Use the actual project and plugin catalog without loading language models.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import kilin
from kilin.answering import _cued_intent
from kilin.project_layout import plan_project_layout
from kilin.project_type import project_type, with_project_routing
from kilin.tools import (
    WorkspaceResource,
    ToolRequest,
    registered_tools,
    template_resource,
    templates_folder,
)
from kilin.tools._shared.report_selection import (
    sibling_report_entries,
    without_report_references,
)
from kilin.tools.generate_paper_summary import (
    SummarySettings,
    choose_template as choose_paper_template,
    run as run_paper_report,
    templates_answer,
)
from kilin.tools.project_summary import (
    ProjectSummarySettings,
    choose_template as choose_project_template,
    run as run_project_report,
    project_templates,
)

_PAPER = "generate_paper_summary"
_PROJECT = "project_summary"
_DOC = """---
title: Shared Summary
description: A report on an individual document.
max_words: 100
---

# Shared Summary

## Methods (10-50 words)

Describe the document's methods.
"""
_COLLECTION = """---
title: Shared Summary
description: A report on all documents.
max_words: 100
scope: project
---

# Shared Summary

## Themes (10-50 words)

Describe themes across the collection.
"""


class TestTemplateNamespaces(unittest.TestCase):
    """Exercise project-owned resources, exact identity and safe discovery."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = kilin.initialize_project(
            self.root / "project", "literature"
        )
        self.paper = templates_folder(self.project.root, _PAPER)
        self.collection = templates_folder(self.project.root, _PROJECT)

    def test_creation_installs_only_namespaced_resources(self) -> None:
        self.assertEqual({path.name for path in self.paper.iterdir()}, {
            "README.md", "experimental_protocol.md",
            "popular_science_summary.md", "technical_summary.md",
            "research_briefing.md",
        })
        self.assertEqual({path.name for path in self.collection.iterdir()}, {
            "README.md", "literature_table.md", "project_overview.md",
        })
        self.assertEqual(len(plan_project_layout("literature").resources), 8)
        code = kilin.initialize_project(self.root / "code", "code")
        self.assertEqual(list(templates_folder(code.root).iterdir()), [])

    def test_same_name_is_namespaced_and_ambiguous_requests_stop(self) -> None:
        (self.paper / "shared_summary.md").write_text(_DOC)
        (self.collection / "shared_summary.md").write_text(_COLLECTION)
        other = sibling_report_entries(self.project.root, _PAPER)
        for chooser, folder, sibling in (
            (choose_paper_template, self.paper, other),
            (choose_project_template, self.collection,
             sibling_report_entries(self.project.root, _PROJECT)),
        ):
            with self.subTest(chooser=chooser.__name__):
                with self.assertRaisesRegex(ValueError, "qualified path"):
                    chooser("write a shared summary", folder, "choose",
                            other=sibling)
        question = f"write templates/{_PROJECT}/shared_summary.md"
        self.assertEqual(choose_project_template(
            question, self.collection, "choose",
            other=sibling_report_entries(self.project.root, _PROJECT),
        ).scope, "project")
        self.assertEqual(choose_paper_template(
            "write a shared summary of one paper", self.paper, "choose",
            other=other,
        ).scope, "document")
        with self.assertRaisesRegex(ValueError, "whole-project reports"):
            choose_paper_template(question, self.paper, "choose", other=other)
        config = with_project_routing(project_type("literature"),
                                      self.project.root)
        self.assertEqual(_cued_intent(config, question),
                         "templated_project_report")
        self.assertEqual(_cued_intent(config,
                         "write a shared summary of the whole project"),
                         "templated_project_report")
        self.assertEqual(_cued_intent(config,
                         "write a shared summary of one paper"),
                         "templated_report")
        self.assertEqual(_cued_intent(config,
                         f"check template templates/{_PROJECT}/"
                         "shared_summary.md"),
                         "templated_report")
        self.assertNotIn("shared_summary.md", without_report_references(
            f"use templates/{_PAPER}/shared_summary.md for study.pdf"
        ))

    def test_unrelated_and_wrong_scope_resources_do_not_become_formats(self):
        unrelated = templates_folder(self.project.root, "source_note")
        unrelated.mkdir()
        (unrelated / "guide.md").write_text("This is not a report template.")
        (self.collection / "wrong_scope.md").write_text(_DOC)
        (self.paper / "invalid.md").write_bytes(b"\xff")
        entries = sibling_report_entries(self.project.root, _PAPER)
        self.assertIn("wrong_scope", {name for name, _, _ in entries})
        answer = templates_answer(self.paper, other=entries)
        self.assertIn("wrong_scope.md` cannot be used", answer)
        self.assertIn("invalid.md` cannot be used", answer)
        self.assertNotIn("source_note", answer)
        self.assertNotIn("guide.md`", answer)
        with self.assertRaisesRegex(ValueError, "individual-document"):
            choose_project_template("use wrong_scope.md", self.collection,
                                    "choose")
        self.assertTrue(any(name == "wrong_scope" and template is None
                            for name, template, _ in
                            project_templates(self.collection)))

    def test_ambiguous_runs_never_request_sources_or_model(self):
        (self.paper / "shared_summary.md").write_text(_DOC)
        (self.collection / "shared_summary.md").write_text(_COLLECTION)
        question = "write a shared summary"
        context = SimpleNamespace(project_root=self.project.root,
                                  trace=Mock(), done=Mock(), choose=None)
        # The context deliberately has no retrieval or generation services.
        for runner, settings in (
            (run_paper_report, SummarySettings(template="choose")),
            (run_project_report, ProjectSummarySettings()),
        ):
            result = runner(settings, ToolRequest(question, question), context)
            self.assertIn(
                "Name exactly one by its qualified path", result.answer
            )
            self.assertNotIn("template", result.summary)
        request = f"check template templates/{_PROJECT}/shared_summary.md"
        result = run_paper_report(SummarySettings(template="choose"),
                                 ToolRequest(request, request), context)
        self.assertTrue(result.summary["checked_template"])
        self.assertIn(f"templates/{_PROJECT}/shared_summary.md", result.answer)

    def test_flat_files_are_not_reinstalled_or_used(self):
        profile = (self.project.root / "profile.ini").read_bytes()
        missing = self.paper / "technical_summary.md"
        missing.unlink()
        old = templates_folder(self.project.root) / missing.name
        old.write_text(_DOC)
        reopened = kilin.open_project(self.project.root)
        self.assertEqual(reopened.creation_provenance,
                         self.project.creation_provenance)
        self.assertFalse(missing.exists())
        self.assertEqual(old.read_text(), _DOC)
        self.assertEqual(
            (self.project.root / "profile.ini").read_bytes(), profile
        )
        with self.assertRaisesRegex(ValueError, "Unknown report template"):
            choose_paper_template("write a report", self.paper,
                                  "technical_summary")

    def test_resource_namespace_validated_against_registered_owner(self):
        registry = dict(registered_tools())
        owner = registry[_PAPER]
        source = owner.resource_root / "templates/technical_summary.md"
        self.assertEqual(template_resource(source, _PAPER).destination,
                         f"templates/{_PAPER}/technical_summary.md")
        for destination in (
            "templates/report.md", "templates/project_summary/report.md",
            "Templates/generate_paper_summary/report.md",
            "templates/generate_paper_summary/../report.md",
        ):
            with self.subTest(destination=destination):
                registry[_PAPER] = replace(owner, workspace_resources=lambda _:
                    (WorkspaceResource(source, destination),))
                with patch("kilin.project_layout.registered_tools",
                           return_value=registry):
                    with self.assertRaises(ValueError):
                        plan_project_layout("literature")
        other_owner = registry[_PROJECT]
        other_source = (
            other_owner.resource_root / "templates/project_overview.md"
        )
        registry[_PAPER] = replace(owner, workspace_resources=lambda _:
            (template_resource(source, _PAPER),))
        registry[_PROJECT] = replace(other_owner, workspace_resources=lambda _:
            (WorkspaceResource(other_source,
                               f"templates/{_PROJECT}/{source.name}"),))
        with patch("kilin.project_layout.registered_tools",
                   return_value=registry):
            plan = plan_project_layout("literature")
        self.assertEqual({r.destination for r in plan.resources}, {
            f"templates/{_PAPER}/{source.name}",
            f"templates/{_PROJECT}/{source.name}",
        })

    def test_linked_namespace_is_rejected(self):
        outside = self.root / "outside"
        outside.mkdir()
        root = self.root / "linked"
        root.mkdir()
        try:
            (root / "templates").symlink_to(outside, target_is_directory=True)
        except (NotImplementedError, OSError):
            self.skipTest("Symbolic links are unavailable")
        with self.assertRaisesRegex(ValueError, "link"):
            templates_folder(root, _PAPER)
        target = templates_folder(self.project.root, "linked_tool")
        target.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "link"):
            templates_folder(self.project.root, "linked_tool")

    def test_project_guide_example_parses(self):
        from kilin.tools.project_summary import SHIPPED_TEMPLATES_DIR
        from kilin.tools._shared.report_templates import parse_template
        from kilin.tools.project_summary._configuration import TEMPLATE_RULES

        guide = (SHIPPED_TEMPLATES_DIR / "README.md").read_text(
            encoding="utf-8"
        )
        text = re.search(r"```markdown\n(.*?)```", guide, re.S).group(1)
        template = parse_template(text, "lab_overview", TEMPLATE_RULES)
        self.assertEqual(template.scope, "project")
        self.assertEqual(template.title, "Lab Overview")


if __name__ == "__main__":
    unittest.main()
