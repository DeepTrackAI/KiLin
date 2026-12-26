"""Test complete paper reports, from the question to the saved files.

The replies of the model are fixed. Everything else is the tool's own way
from the template of the project to the report: choosing the paper, reading
it in parts, writing and checking each piece, and saving.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from kilin.tools import ToolRequest
from kilin.tools.generate_paper_summary import tool
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    run_context,
)

TEMPLATE = """---
title: Lab Note
description: A short note.
max_words: 100
---

# Headline (max 40 characters)

**Source paper:** {citation}

## Finding (3-12 words)

What was found.

## Reading (1-2 items)

Papers from {references} on the method.
"""
REFERENCES = "References\n" + "\n".join(
    f"{n}. Berg, B. {topic} of cells in tissue. Cell {n}, 1-9 (201{n})."
    for n, topic in enumerate(
        ("Staining", "Tracking", "Counting", "Sorting", "Imaging"), start=1
    )
)


class TestReport(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare a project with a template and a paper of three parts."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        folder = self.root / "templates/generate_paper_summary"
        folder.mkdir(parents=True)
        (folder / "lab_note.md").write_text(TEMPLATE, encoding="utf-8")
        self.finding = "Tracking works in living tissue [1]."
        self.picked = "2"
        self.context = run_context(
            [
                chunk("p1", "Tracking works in tissue. " * 90,
                      path="paper.md"),
                chunk("p2", "It takes 40 hours. " * 90, path="paper.md",
                      line=2),
                chunk("p3", REFERENCES, path="paper.md", line=3),
                chunk("x", "Extra tracks. " * 90, path="extra.md"),
            ],
            project_root=self.root, ask_model=Mock(side_effect=self._model),
        )
        bind_sources(
            self.context, links=(("extra.md", "paper.md", "supplement_to"),),
            roles={"extra.md": "supplementary"},
        )

    def _model(self, system, prompt, tokens):
        """Reply to a prompt for notes, a headline, a section or numbers.

        Parameters
        ----------
        system: str
            The instructions, which tell what is asked.
        prompt: str
            The question.
        tokens: int | None
            Limit of the reply.

        Returns
        -------
        str
            The reply.

        """

        if "take notes" in system:
            number = prompt.split("\n[")[1].split("]")[0]
            return f"- Tracking of cells in tissue works [{number}]"
        if "write headlines" in system:
            return "Cells can be tracked in tissue"
        if "choose references" in system:
            return self.picked
        return self.finding

    def _run(self, question="Write a lab note of paper.md.", choice=None,
             **settings):
        """Write a report with a choice of the user, if one is given.

        Parameters
        ----------
        question: str, optional
            The question.
        choice: str | None, optional
            What the user answers to the plan; None asks nobody.
        **settings
            Settings of the tool.

        Returns
        -------
        ToolResult
            The answer.

        """

        self.context.confirm = Mock(return_value=choice) if choice else None
        settings = {
            "confirmation": "always" if choice else "never",
            "part_tokens": 1000, "template": "choose", **settings,
        }
        return tool.run(tool.SummarySettings(**settings),
                        ToolRequest(question, question), self.context)

    def _saved(self, result) -> str:
        """Return the text of the saved report.

        Parameters
        ----------
        result: ToolResult
            The answer.

        Returns
        -------
        str
            The Markdown file.

        """

        return (self.root / result.summary["saved"]).read_text(
            encoding="utf-8"
        )

    def test_report(self) -> None:
        result = self._run()
        self.assertTrue(result.summary["valid"])
        self.assertEqual(result.summary["saved"],
                         "outputs/paper_summary.md")
        text = self._saved(result)
        self.assertTrue(text.startswith("# Cells can be tracked in tissue\n"))
        self.assertIn("**Source paper:** paper.md (", text)
        self.assertIn("## Finding\nTracking works in living tissue.", text)
        self.assertIn("## Reading\n- Berg, B. Tracking of cells", text)
        self.assertIn(text.strip(), result.answer)
        self.assertEqual(
            [item["citation"] for item in result.evidence], [1, 2, 3]
        )
        self.assertEqual(
            [call.args[0] for call in
             self.context.trace.emit.call_args_list
             if "summary" in call.args[0]],
            [f"tool.generate_paper_summary.{step}" for step in (
                "loaded", "references", "checked", "saved", "result"
            )],
        )

    def test_plan_and_its_choices(self) -> None:
        result = self._run(choice="cancel")
        plan = self.context.confirm.call_args.args[0]
        self.assertEqual((plan.items, plan.batches, plan.quick_items),
                         (3, 2, 1))
        self.assertIn("outputs/paper_summary.md", " ".join(plan.details))
        self.assertGreater(plan.estimated_seconds, plan.quick_seconds)
        self.assertEqual(result.summary["choice"], "cancel")
        self.context.ask_model.assert_not_called()
        result = self._run(choice="quick")
        self.assertEqual(result.summary["passages_read"], 1)
        self.assertEqual(result.summary["saved"],
                         "outputs/paper_summary_partial.md")
        self.assertIn("1 of 3 passages (quick version", result.answer)
        result = self._run(max_model_calls=1)
        self.assertIn("1 of 3 passages (reading coverage", result.answer)

    def test_linked_file(self) -> None:
        result = self._run(related_evidence=("supplement_to",))
        prompt = self.context.ask_model.call_args_list[-2].args[1]
        self.assertIn("[4] (physical source: extra.md)", prompt)
        text = self._saved(result)
        self.assertIn("- paper.md: 1, 2, 3\n- extra.md: 4", text)
        self.assertEqual(result.evidence[-1]["path"], Path("extra.md"))

    def test_references_chosen_by_words(self) -> None:
        self.picked = "9, none"
        text = self._saved(self._run())
        self.assertIn("- Berg, B. Tracking of cells", text)
        self.assertNotIn("Staining", text)

    def test_pdf_next_to_the_report(self) -> None:
        def write(text, file, *, label):
            file.write_bytes(b"%PDF " + label.encode())
            return 1

        self.context.write_pdf = write
        result = self._run()
        self.assertEqual(result.summary["saved_pdf"],
                         "outputs/paper_summary.pdf")
        pdf = self.root / result.summary["saved_pdf"]
        self.assertEqual(pdf.read_bytes(), b"%PDF Lab Note")
        self.assertIn("`outputs/paper_summary.pdf`", result.answer)

    def test_questions_about_templates(self) -> None:
        result = self._run("Which templates do I have?")
        self.assertTrue(result.summary["listed_templates"])
        self.assertIn("Lab Note", result.answer)
        result = self._run("Check my lab_note template.")
        self.assertTrue(result.summary["checked_template"])
        self.context.ask_model.assert_not_called()

    def test_no_template_or_paper(self) -> None:
        result = self._run("Write a lab note of missing.md.")
        self.assertIn("missing.md", result.answer)
        self.assertEqual(result.summary["template"], "lab_note")
        result = self._run("Summarize paper.md.", template="other")
        self.assertIn("other", result.answer)
        self.assertNotIn("template", result.summary)
        bind_sources(self.context, selected=[Path("scan.pdf")])
        result = self._run("Write a lab note of scan.pdf.")
        self.assertIn("scan.pdf", result.answer)
        self.assertEqual(result.evidence, ())
        self.context.ask_model.assert_not_called()

    def test_saved_file_of_the_user(self) -> None:
        folder = self.root / "outputs"
        folder.mkdir()
        (folder / "draft.md").write_text(
            "Tracking works in tissue.\n\n" + REFERENCES, encoding="utf-8"
        )
        result = self._run("Write a lab note of outputs/draft.md.")
        self.assertEqual(result.summary["saved"],
                         "outputs/draft_summary.md")
        (folder / "broken.pdf").write_bytes(b"no PDF")
        result = self._run("Write a lab note of outputs/broken.pdf.")
        self.assertNotIn("paper", result.summary)
        self.assertEqual(result.evidence, ())


if __name__ == "__main__":
    unittest.main()
