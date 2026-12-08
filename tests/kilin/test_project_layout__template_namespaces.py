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
from unicodedata import normalize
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
    qualified_references,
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

from tests.kilin.tools._shared._support import chunk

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
        whole = choose_project_template(
            "write a shared summary of the whole project", self.collection,
            "choose",
            other=sibling_report_entries(self.project.root, _PROJECT),
        )
        self.assertEqual(whole.scope, "project")
        self.assertEqual(whole.sections[0].name, "Themes")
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

    def test_recorded_report_requests_and_source_filename(self) -> None:
        """Route whole-collection formats and leave source names alone."""

        config = with_project_routing(project_type("literature"),
                                      self.project.root)
        for name in ("literature_table", "project_overview"):
            question = (
                f"Summarize this collection using the {name} project "
                "template. Cover all three synthetic studies without "
                "merging their numerical results."
            )
            for wording in (
                question, f"Use the {name} template to summarize "
                "this collection.",
                f"Use templates/project_summary/{name}.md.",
            ):
                with self.subTest(wording=wording):
                    self.assertEqual(_cued_intent(config, wording),
                                     "templated_project_report")
                    template = choose_project_template(
                        wording, self.collection, "choose",
                    )
                    self.assertEqual(template.name, name)
        for kind in ("literature", "writing"):
            config = with_project_routing(project_type(kind),
                                          self.project.root)
            for question in (
                "Which submission requirements come from "
                "softwarex-osp-template.tex? Separate those instructions "
                "from evidence about what the KíLín implementation does.",
                "Check softwarex-osp-template.tex.",
                "Explain the requirements from journal-template.md.",
            ):
                with self.subTest(kind=kind, question=question):
                    self.assertNotIn(_cued_intent(config, question), (
                        "templated_report", "templated_project_report",
                    ))
            for question in (
                "Write a report using templates/generate_paper_summary/"
                "technical_summary.md for study.txt.",
                "Use the technical_summary template for study.txt.",
                "Check template templates/generate_paper_summary/"
                "technical_summary.md.",
            ):
                with self.subTest(kind=kind, question=question):
                    self.assertIn(_cued_intent(config, question), (
                        "technical_summary", "templated_report",
                    ))

    def test_exact_qualified_names_in_both_namespaces(self) -> None:
        names = (
            "lab", "lab notes", "lab_notes", "lab-notes", "lab.v2", "_lab",
            "\u00e9valuation", "lab.md.v2", "check template", "list templates",
            "lab.md notes",
        )
        for name in names:
            (self.paper / f"{name}.md").write_text(_DOC, encoding="utf-8")
            (self.collection / f"{name}.md").write_text(
                _COLLECTION, encoding="utf-8"
            )
        configs = {
            kind: with_project_routing(project_type(kind), self.project.root)
            for kind in ("literature", "writing")
        }
        for owner, chooser, folder, scope, section, intent in (
            (_PAPER, choose_paper_template, self.paper, "document", "Methods",
             "templated_report"),
            (_PROJECT, choose_project_template, self.collection, "project",
             "Themes", "templated_project_report"),
        ):
            other = sibling_report_entries(self.project.root, owner)
            for name in names:
                delimiters = ("`", '"', "'")
                if name != "lab.md notes":
                    delimiters += ("",)
                for delimiter in delimiters:
                    with self.subTest(owner=owner, name=name, quote=delimiter):
                        path = f"templates/{owner}/{name}.md"
                        question = f"write using {delimiter}{path}{delimiter}"
                        question += " for study.md"
                        self.assertEqual(qualified_references(question), (
                            (owner, name.casefold()),
                        ))
                        remaining = without_report_references(question)
                        self.assertEqual(
                            remaining, "write using   for study.md"
                        )
                        for config in configs.values():
                            self.assertEqual(_cued_intent(config, question),
                                             intent)
                        template = chooser(
                            question, folder, "lab", other=other
                        )
                        self.assertEqual(normalize("NFC", template.name), name)
                        self.assertEqual(template.scope, scope)
                        self.assertEqual(template.sections[0].name, section)
            # A decomposed Unicode spelling must match the same file too.
            name = "\u00e9valuation"
            path = normalize("NFD", f"templates/{owner}/{name}.md")
            template = chooser(f"use `{path}`", folder, "lab", other=other)
            self.assertEqual(normalize("NFC", template.name), name)

    def test_scope_resolves_collision_with_fixed_report_intent(self) -> None:
        name = "technical_summary"
        (self.collection / f"{name}.md").write_text(
            _COLLECTION, encoding="utf-8"
        )
        config = with_project_routing(project_type("literature"),
                                      self.project.root)
        for scope, expected in (
            ("one paper", "technical_summary"),
            ("the whole project", "templated_project_report"),
        ):
            question = f"write a technical summary of {scope}"
            with self.subTest(question=question):
                self.assertEqual(_cued_intent(config, question), expected)
                tool = config.intents[expected].tool
                owner = tool.name
                chooser = (choose_paper_template if owner == _PAPER else
                           choose_project_template)
                folder = templates_folder(self.project.root, owner)
                selected = chooser(
                    question, folder, tool.settings.template,
                    other=sibling_report_entries(self.project.root, owner),
                )
                self.assertEqual(selected.name, name)
                self.assertEqual(selected.scope, "document" if owner == _PAPER
                                 else "project")
        # With neither scope nor path, neither fixed defaults nor intent
        # order are allowed to decide the choice.
        question = "write a technical summary"
        for owner, chooser, folder in (
            (_PAPER, choose_paper_template, self.paper),
            (_PROJECT, choose_project_template, self.collection),
        ):
            with self.subTest(owner=owner), self.assertRaisesRegex(
                ValueError, "qualified path"
            ):
                chooser(question, folder, name, other=sibling_report_entries(
                    self.project.root, owner
                ))

    def test_missing_invalid_or_multiple_paths_never_fall_back(self) -> None:
        for folder, text in ((self.paper, _DOC),
                             (self.collection, _COLLECTION)):
            (folder / "lab.md").write_text(text, encoding="utf-8")
            (folder / "lab.md notes.md").write_text(text, encoding="utf-8")
        # An absent project format is present in the other namespace.
        (self.paper / "lab notes.md").write_text(_DOC, encoding="utf-8")
        (self.collection / "lab.v2.md").write_bytes(b"\xff")
        (self.paper / "lab.v2.md").write_text(_DOC, encoding="utf-8")
        path = f"templates/{_PROJECT}"
        other = sibling_report_entries(self.project.root, _PROJECT)
        config = with_project_routing(project_type("literature"),
                                      self.project.root)
        for question, message in (
            (f"use {path}/lab notes.md", "Unknown report template"),
            (f"use `{path}/lab notes.md`", "Unknown report template"),
            (f"use {path}/lab.v2.md", "cannot be used"),
            (f"use {path}/lab.md notes.md", "Ambiguous unquoted report path"),
            (f"use {path}/lab.md/sub.md", "Unknown report template"),
            (f"use {path}/lab notes", "Unknown report template"),
            (f"use `{path}/lab.md", "Invalid qualified report reference"),
            (f"use {path}/lab.md and templates/{_PAPER}/lab.md",
             "Several report templates match"),
        ):
            with self.subTest(question=question):
                self.assertEqual(_cued_intent(config, question),
                                 "templated_project_report")
                with self.assertRaisesRegex(ValueError, message):
                    choose_project_template(question, self.collection, "lab",
                                            other=other)
                context = SimpleNamespace(project_root=self.project.root,
                                          trace=Mock(), done=Mock(),
                                          choose=None)
                result = run_project_report(ProjectSummarySettings(),
                                            ToolRequest(question, question),
                                            context)
                self.assertIn(message, result.answer)
                self.assertNotIn("template", result.summary)
        with self.assertRaisesRegex(ValueError, "individual-document"):
            choose_project_template(f"use templates/{_PAPER}/lab notes.md",
                                    self.collection, "lab", other=other)
        with self.assertRaisesRegex(ValueError, "whole-project reports"):
            choose_paper_template(f"use `{path}/lab.md notes.md`", self.paper,
                                  "lab", other=sibling_report_entries(
                                      self.project.root, _PAPER))

    def test_qualified_filename_is_not_a_list_or_check_command(self) -> None:
        for name in ("list templates", "check template"):
            (self.paper / f"{name}.md").write_text(_DOC, encoding="utf-8")
            path = f"templates/{_PAPER}/{name}.md"
            context = SimpleNamespace(project_root=self.project.root,
                                      trace=Mock(), done=Mock(),
                                      progress=Mock(), choose=None)
            question = f"write using `{path}` for study.pdf"
            with self.subTest(name=name), patch(
                "kilin.tools.generate_paper_summary.tool._choose_paper",
                return_value="No paper selected",
            ) as choose:
                result = run_paper_report(SummarySettings(template="choose"),
                                          ToolRequest(question, question),
                                          context)
                self.assertEqual(result.summary["template"], name)
                self.assertNotIn("listed_templates", result.summary)
                self.assertNotIn("checked_template", result.summary)
                choose.assert_called_once()
            question = f"check template `{path}`"
            result = run_paper_report(SummarySettings(template="choose"),
                                      ToolRequest(question, question), context)
            self.assertTrue(result.summary["checked_template"])
            self.assertIn(path, result.answer)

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
        # A non-report path must not resolve to a built-in report alias.
        for folder, text in ((self.paper, _DOC),
                             (self.collection, _COLLECTION)):
            (folder / "guide.md").write_text(text, encoding="utf-8")
        for owner, chooser, folder in (
            (_PAPER, choose_paper_template, self.paper),
            (_PROJECT, choose_project_template, self.collection),
        ):
            with self.subTest(owner=owner), self.assertRaisesRegex(
                ValueError, "belongs to another tool"
            ):
                chooser(
                    "use `templates/source_note/guide.md`", folder, "guide",
                    other=sibling_report_entries(self.project.root, owner),
                )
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

    def test_invalid_template_precedes_bibliography_eligibility(self) -> None:
        """Reject a missing template even with only bibliography sources.

        """

        context = SimpleNamespace(
            project_root=self.project.root,
            chunks=[chunk("bib", "Reference entry", path="refs.bib")],
            trace=Mock(), done=Mock(), choose=Mock(), card=Mock(),
            ask_model=Mock(), rank=Mock(), confirm=Mock(),
        )
        question = f"use templates/{_PROJECT}/missing.md"
        result = run_project_report(
            ProjectSummarySettings(), ToolRequest(question, question), context
        )
        self.assertIn("Unknown report template", result.answer)
        self.assertNotIn("template", result.summary)
        self.assertFalse(result.evidence)
        context.done.assert_called_once_with(
            "No project template", evidence_count=0,
        )
        for callback in (context.choose, context.card, context.ask_model,
                         context.rank, context.confirm):
            callback.assert_not_called()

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
            project = kilin.initialize_project(
                self.root / "shared_resources", "literature"
            )
        self.assertEqual({r.destination for r in plan.resources}, {
            f"templates/{_PAPER}/{source.name}",
            f"templates/{_PROJECT}/{source.name}",
        })
        paper_copy = templates_folder(project.root, _PAPER) / source.name
        project_copy = templates_folder(project.root, _PROJECT) / source.name
        self.assertEqual(paper_copy.read_bytes(), source.read_bytes())
        self.assertEqual(project_copy.read_bytes(), other_source.read_bytes())
        self.assertNotEqual(paper_copy.read_bytes(), project_copy.read_bytes())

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
