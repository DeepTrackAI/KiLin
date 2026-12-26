"""Test full runs of the project_summary tool without a live model.

Run it on a small project with a stand-in model: the report and its
evidence, failed documents, limits, and the instructions of the project.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from kilin._instructions import InstructionContext
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools.project_summary import _configuration as _config
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.project_summary._support import (
    LAB,
    ProjectReportFixture,
    _model,
)


class TestRun(ProjectReportFixture):

    def test_group_report_preserves_page_and_cell_coordinates(self):
        template = (
            "---\ntitle: Coordinate Report\nscope: project\n"
            "max_words: 200\n---\n\n"
            "## Measurements (per document, table)\n\n"
            "When: the document describes memory measurements.\n"
            "Do: | Measurement | Outcome |\n"
        )
        (self.templates / "lab_overview.md").write_text(template)
        self.chunks = [
            chunk("a", "We describe the experiment.", path="paper.md"),
            replace(chunk("s", "Memory measurements were recorded.",
                          path="methods.pdf", line=19),
                    kind="pdf", section="Page 7"),
            replace(chunk("n", "The outcome was a robust response.",
                          path="results.ipynb", line=47),
                    kind="notebook", cell=3),
        ]
        result, context = self._run(
            model=lambda *args: (
                "CHECK A: YES\nQUOTE A: Memory measurements were recorded."
                "\nVALUE A1 Measurement: Memory measurements"
                "\nVALUE A2 Outcome: robust response"
            ),
            links=(("methods.pdf", "paper.md", "supplement_to"),
                   ("results.ipynb", "paper.md", "supplement_to")),
            roles={"paper.md": "paper", "methods.pdf": "supplementary",
                   "results.ipynb": "supplementary"},
            target_roles=("paper",), related_evidence=("supplement_to",),
        )
        context.ask_model.assert_called_once()
        self.assertTrue(result.summary["valid"], result.answer)
        self.assertIn("Memory measurements [2] | robust response [3]",
                      result.answer)
        locations = result.summary["physical_locations"]
        self.assertEqual(locations["2"]["section"], "Page 7")
        self.assertEqual(locations["2"]["start_line"], 19)
        self.assertEqual(locations["3"]["cell"], 3)
        self.assertEqual(locations["3"]["start_line"], 47)
        self.assertIsNone(result.evidence[1]["symbol"])
        self.assertEqual(result.evidence[1]["section"], "Page 7")
        self.assertEqual(result.evidence[1]["page"], 7)
        self.assertEqual(result.evidence[1]["kind"], "pdf")
        self.assertEqual(result.evidence[2]["cell"], 3)

    def test_unindexed_logical_anchor_makes_no_model_call(self):
        self.chunks = []
        result, context = self._run(selected=(Path("paper.md"),))
        context.ask_model.assert_not_called()
        self.assertEqual(result.summary["coverage"]["selected"], 1)
        self.assertEqual(result.summary["coverage"]["read"], 0)
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(result.evidence, ())

    def test_report_propagation_and_prompt_work(self):
        """Compose the report's text, not its notes or its selection."""

        instructions = InstructionContext("Project marker", "Intent marker")
        with patch(
            "kilin.tools.project_summary._configuration.GROUP_TOKENS", 1
        ):
            result, context = self._run(instructions=instructions)
        calls = context.ask_model.call_args_list
        isolated = ("Document [", "Condense", "NUMBERS")
        for kind in isolated:
            self.assertTrue(any(kind in c.args[1] for c in calls), kind)
        written = 0
        for call in calls:
            system, prompt, _ = call.args
            if any(kind in prompt for kind in isolated):
                self.assertNotIn("marker", system)
            else:
                written += 1
                self.assertTrue(system.startswith(
                    "Project marker\n\nIntent marker\n\n"
                ))
        self.assertGreaterEqual(written, 2)  # The section and the headline.
        self.assertEqual(result.summary["work"]["model_calls"], len(calls))
        self.assertEqual(
            result.summary["work"]["prompt_tokens"],
            sum(estimate_tokens(c.args[0] + "\n" + c.args[1]) for c in calls),
        )

    def test_report(self) -> None:
        result, context = self._run()
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertEqual(result.summary["report"],
                         "outputs/lab_overview_project_report.md")
        self.assertTrue(report.startswith(
            "# Deep learning dominates our microscopy papers\n\n"
            "> **Partial report:** Not everything could be read or "
        ))
        self.assertIn(
            "**Documents:** 3 documents, listed at the end of the report "
            "[1–3].\n\n## Themes\n\nDeep learning for nuclei and cells "
            "[1, 3], reviewed in [2].",
            report,
        )
        self.assertIn(
            "## Models\n\n1 of 3 documents. Unclear: [3] (the quoted words "
            "are not in the document). Not found in the text read: [2].\n\n"
            "- **Study A**: U-Net [1]",
            report,
        )
        self.assertIn(
            "## Datasets\n\n1 of 3 documents. Not found in the text read: "
            "[2], [3].\n\n"
            "| Document | Dataset | "
            "Size |\n| --- | --- | --- |\n| Study A [1] | BBBC | 40 images |",
            report,
        )
        self.assertIn("## Start Here\n\n- b.md [2]", report)
        self.assertTrue(report.rstrip().endswith(
            "**Documents**\n\n[1] Study A (`a.md`)  \n[2] b.md  \n[3] c.md"
        ))
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(len(result.summary["uncertain_checks"]), 1)
        self.assertIn("**Check**", report)
        self.assertIn("open point", report)
        self.assertEqual([e["citation"] for e in result.evidence],
                         [1, 2, 3])
        self.assertEqual(result.evidence[0]["path"], Path("a.md"))
        self.assertIn("*Saved to `outputs/lab_overview_project_report.md`",
                      result.answer)
        # Three documents, one section, one choice and one headline, and two
        # repairs of the section: "[1, 3]" does not tell what each one says.
        self.assertEqual(context.ask_model.call_count, 8)

    def test_failed_document_and_groups(self) -> None:
        def model(system, prompt, tokens):
            if "Document [2]" in prompt:
                raise RuntimeError("model stopped")
            return _model(system, prompt, tokens)
        with patch(
            "kilin.tools.project_summary._configuration.GROUP_TOKENS", 1
        ):
            result, context = self._run(model=model)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertEqual(result.summary["failed"], [2])
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(result.summary["coverage"]["read"], 2)
        self.assertEqual(result.summary["coverage"]["failed"], [2])
        self.assertIn("Not read: G2.", report)
        self.assertIn("Not read: G2.", result.answer)
        self.assertNotIn(2, [item["citation"] for item in result.evidence])
        prompts = [c.args[1] for c in context.ask_model.call_args_list]
        self.assertEqual(sum("Condense" in p for p in prompts), 2)

    def test_model_that_stops_while_writing(self) -> None:
        def model(system, prompt, tokens):
            if "Document [3]" in prompt:
                return "<think>What is it?</think>"
            if "Document [" in prompt:
                return _model(system, prompt, tokens)
            raise RuntimeError("model stopped")

        result, _ = self._run(model=model)
        self.assertEqual(result.summary["failed"], [3])
        self.assertTrue(result.answer.startswith("# Lab Overview\n"))
        self.assertIn("## Themes\n\n(This section could not be written.)",
                      result.answer)
        for problem in ("- Themes: model stopped",
                        "- Start Here: model stopped",
                        "- Headline: model stopped"):
            self.assertIn(problem, result.answer)
        self.assertIn("**Study A (G1)**: U-Net [1]", result.answer)

    def test_supplement_belongs_to_its_document(self) -> None:
        def model(system, prompt, tokens):
            if "Logical document G1" in prompt:
                return ("NOTE 1: Segments nuclei [1].\nCHECK A: UNCLEAR\n"
                        "QUOTE A: NONE\nCHECK B: UNCLEAR\nQUOTE B: NONE")
            return _model(system, prompt, tokens)

        self.chunks.append(chunk("s", "Extra images.", path="extra.md"))
        result, context = self._run(
            model=model, links=(("extra.md", "a.md", "supplement_to"),),
            roles={"extra.md": "supplementary"},
            related_evidence=("supplement_to",),
        )
        prompts = [c.args[1] for c in context.ask_model.call_args_list]
        self.assertIn("Extra images.", prompts[0])
        # Everything was read, so nothing can be missing.
        self.assertIn("Documents read: 3 of 3, from 4 files.\n", result.answer)
        self.assertRegex(result.answer, r"- G1: `a\.md`: .*; `extra\.md`: ")
        self.assertEqual(
            result.summary["member_coverage"][0]["members"][1]["path"],
            "extra.md",
        )

    def test_many_unclear_checks(self) -> None:
        self.chunks = [chunk(str(n), f"Paper {n}.", path=f"{n:02}.md")
                       for n in range(1, 13)]
        result, _ = self._run(model=lambda *_: "nothing to say")
        self.assertEqual(len(result.summary["uncertain_checks"]), 24)
        self.assertIn("24 open points", result.answer)
        self.assertIn("14 more", result.answer)

    def test_document_that_is_not_there(self) -> None:
        result, context = self._run("write a lab overview of missing.md")
        self.assertIn("missing.md", result.answer)
        self.assertIn("source_resolution", result.summary)
        context.ask_model.assert_not_called()

    def test_headline_and_coverage(self) -> None:
        (self.templates / "lab_overview.md").write_text(LAB.replace(
            "## Themes (3-40 words)", "## Themes (3-40 words, all documents)"
        ).replace("(max 80 characters)", "(max 40 characters)"))

        def model(system, prompt, tokens):
            if "Section: Themes" in prompt:
                return "Nuclei are segmented with deep learning [1]."
            if "has a problem" in prompt:
                return "Nuclei are segmented [1], cells classified [3], " \
                    "and methods reviewed [2]."
            if "Write the headline" in prompt:
                return "Deep learning dominates the segmentation of nuclei " \
                    "in our papers"
            if "shorter headline" in prompt:
                return "Deep learning segments nuclei and the cells we study"
            return _model(system, prompt, tokens)
        result, context = self._run(model=model)
        fix = next(c.args[1] for c in context.ask_model.call_args_list
                   if "has a problem" in c.args[1])
        self.assertIn("leaves out [2], [3]", fix)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertIn("and methods reviewed [2].", report)
        # Still too long after asking: cut at a word, without a final
        # "and the".
        self.assertTrue(report.startswith(
            "# Deep learning segments nuclei\n"
        ))

    def test_headline_repair_respects_budget(self) -> None:
        (self.templates / "lab_overview.md").write_text(LAB.replace(
            "(max 80 characters)", "(max 15 characters)"
        ))
        replies = iter(["Still too long title", "A new finding"])

        def model(system, prompt, tokens):
            if "shorter headline" in prompt:
                return next(replies)
            if "Write the headline" in prompt:
                return "A very long initial report headline"
            return _model(system, prompt, tokens)

        result, context = self._run(model=model, repair_attempts=2)
        calls = [c for c in context.ask_model.call_args_list
                 if "shorter headline" in c.args[1]]
        self.assertEqual(len(calls), 2)
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8"
        )
        self.assertTrue(report.startswith("# A new finding\n"))

    def test_unfittable_headline_warning_is_preserved(self) -> None:
        (self.templates / "lab_overview.md").write_text(LAB.replace(
            "(max 80 characters)", "(max 8 characters)"
        ))

        def model(system, prompt, tokens):
            if "Write the headline" in prompt:
                return "Unbrokenword"
            return _model(system, prompt, tokens)

        result, context = self._run(model=model, repair_attempts=0)
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.summary["status"], "partial")
        self.assertFalse(any("shorter headline" in c.args[1]
                             for c in context.ask_model.call_args_list))
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8"
        )
        self.assertTrue(report.startswith("# Unbrokenword\n"))
        self.assertIn("The headline has 12 characters", report)

    def test_all_documents_include_those_without_a_note(self) -> None:
        (self.templates / "lab_overview.md").write_text(LAB.replace(
            "## Themes (3-40 words)", "## Themes (3-40 words, all documents)"
        ))

        def model(system, prompt, tokens):
            if "Document [2]" in prompt:  # Nothing on the themes.
                return "NOTE 1: NONE\nCHECK A: NO\nQUOTE A: x\nCHECK B: NO"
            if "Section: Themes" in prompt:
                return "Nuclei are segmented [1] and cells classified [3]."
            if "has a problem" in prompt:
                return ("Nuclei are segmented [1], cells classified [3], and "
                        "methods reviewed [2].")
            if "Write the headline" in prompt:
                return "Deep learning for nuclei [1, 3]"
            return _model(system, prompt, tokens)
        result, context = self._run(model=model)
        prompts = [c.args[1] for c in context.ask_model.call_args_list]
        themes = next(p for p in prompts if "Section: Themes" in p)
        # The document without a note is there, by its title.
        self.assertIn("[2] b.md.", themes)
        fix = next(p for p in prompts if "has a problem" in p)
        self.assertIn("leaves out [2]", fix)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertTrue(report.startswith("# Deep learning for nuclei\n"))
        self.assertIn("and methods reviewed [2].", report)

    def test_rewrites_get_the_notes_of_the_section(self) -> None:
        (self.templates / "lab_overview.md").write_text(LAB.replace(
            "## Themes (3-40 words)", "## Themes (10-40 words, all documents)"
        ))
        drafts = [
            "Document 1 segments nuclei and Document 3 classifies cells.",
            "Nuclei are segmented and cells classified with deep learning.",
            "Nuclei are segmented [1] and cells classified [3].",
            "Nuclei are segmented [1], cells classified [3], reviewed [2].",
            "Deep learning segments nuclei [1] and classifies cells [3], and "
            "one review covers segmentation methods [2].",
        ]
        replies = iter(drafts)

        def model(system, prompt, tokens):
            if "Section: Themes" in prompt or "has a problem" in prompt:
                return next(replies)
            return _model(system, prompt, tokens)
        result, context = self._run(model=model, repair_attempts=4)
        prompts = [c.args[1] for c in context.ask_model.call_args_list]
        draft = next(p for p in prompts if "Section: Themes" in p)
        notes = draft.split("Notes:\n")[1].split("\n\nWrite only")[0]
        self.assertEqual(notes.count("\n"), 2)
        self.assertIn("[2] Reviews segmentation methods.", notes)
        named, *fixes = [p for p in prompts if "has a problem" in p]
        # This one needs nothing from the notes.
        self.assertIn("It names documents", named)
        self.assertNotIn("Notes:", named)
        self.assertEqual(len(fixes), 3)
        for fix, text, problem in zip(fixes, drafts[1:], (
            "It cites no document", "leaves out [2]", "it should have 10-40",
        )):
            with self.subTest(problem=problem):
                self.assertIn(problem, fix)
                self.assertIn(
                    f"Section “Themes”:\n{text}\n\nNotes:\n{notes}\n\n"
                    "Rewrite the section", fix,
                )
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertIn(f"## Themes\n\n{drafts[-1]}", report)

    def test_rewrite_of_condensed_notes_gets_the_condensed_notes(self) -> None:
        def model(system, prompt, tokens):
            if "Section: Themes" in prompt:
                return "Nuclei are segmented and cells are classified."
            return _model(system, prompt, tokens)
        with patch.object(_config, "GROUP_TOKENS", 10):
            _, context = self._run(model=model)
        prompts = [c.args[1] for c in context.ask_model.call_args_list]
        self.assertTrue(any("Condense" in p for p in prompts))
        fix = next(p for p in prompts if "has a problem" in p)
        self.assertIn(
            "Notes:\nDeep learning for nuclei [1, 3]. Reviews [2].", fix
        )

    def test_cancel_and_quick(self) -> None:
        result, context = self._run(confirm=Mock(return_value="cancel"),
                                    confirmation="always")
        self.assertEqual(result.answer,
                         "The Lab Overview was not written (cancelled).")
        context.ask_model.assert_not_called()
        plan = context.confirm.call_args.args[0]
        self.assertEqual((plan.items, plan.batches), (3, 6))
        self.assertIn("3 documents of the project, 1 with a source card",
                      plan.scope)
        result, _ = self._run(confirm=Mock(return_value="quick"),
                              confirmation="always")
        self.assertEqual(result.summary["choice"], "quick")

    def test_document_limit_disclosed_in_saved_report(self) -> None:
        result, context = self._run(max_documents=1)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertFalse(result.summary["valid"])
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(result.summary["left_out"], 2)
        self.assertEqual(result.summary["coverage"], {
            "indexed": 3, "selected": 1, "read": 1,
            "omitted": ["b.md", "c.md"], "failed": [],
        })
        self.assertIn("**Coverage**", report)
        self.assertIn("it covers only 1 of 3 documents", report)
        self.assertIn("`max_documents` is 1", report)
        self.assertIn("`b.md`, `c.md`", report)
        self.assertIn("**Documents**\n\n[1] Study A", report)
        self.assertEqual([e["citation"] for e in result.evidence], [1])

    def test_large_omitted_list_is_bounded_in_the_report(self) -> None:
        self.chunks.extend(
            chunk(str(i), "Additional indexed document.",
                  path=f"extra_{i:02d}.md")
            for i in range(13)
        )
        result, _ = self._run(max_documents=1)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertEqual(result.summary["left_out"], 15)
        self.assertEqual(len(result.summary["coverage"]["omitted"]), 15)
        self.assertIn("and 5 more.", report)
        self.assertNotIn("`extra_12.md`", report)
        self.assertFalse(result.summary["valid"])

    def test_no_documents_or_templates(self) -> None:
        self.chunks = []
        result, _ = self._run()
        self.assertIn("no indexed documents", result.answer)
        (self.templates / "lab_overview.md").unlink()
        result, _ = self._run()
        self.assertIn("no project report template", result.answer)


if __name__ == "__main__":
    unittest.main()
