"""Test the writing check without live model backends.

Check the intent, settings validation, and full runs on a small LaTeX project
with a stub model: the part checked, the plan and its quick and cancelled
versions, the saved report, failed calls, a part the document does not have,
and Word files read through their source reader.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from docx import Document as WordDocument

from kilin._instructions import InstructionContext
from kilin.answering import _cued_intent
from kilin.project_type import project_type
from kilin.source_views import SourceViewConflict
from kilin.tools import writing_check as tool
from kilin.tools._contract import ToolResult
from kilin.tools._registry import TOOL_WRITING_CHECK
from kilin.tools.writing_check._followup import shown_findings
from tests.kilin.sources._pdf_support import Page, make_pdf
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.writing_check._support import (
    DRAFT,
    WritingCheckFixture,
    _model,
)


class TestWritingCheckPackage(unittest.TestCase):

    def test_levels(self) -> None:
        from kilin.tools.writing_check.tool import _levels
        for level, question, expected in (
            ("auto", "check the grammar of draft.tex", ("grammar",)),
            ("auto", "check the wording of the methods",
             ("grammar", "style")),
            ("auto", "make the results clearer", ("grammar", "style")),
            ("all", "check draft.tex", ("grammar", "style")),
            ("style", "check draft.tex", ("style",)),
        ):
            with self.subTest(level=level, question=question):
                self.assertEqual(_levels(level, question), expected)

    def test_invalid_project_type_settings(self) -> None:
        for values in (
            {"level": "everything"}, {"unknown": 1}, {"chat_findings": 201},
            {"confirmation": "sometimes"}, {"quick_paragraphs": 0},
            {"max_model_calls": 0}, {"max_model_calls": 501},
            {"max_prompt_characters": 1999},
            {"max_prompt_characters": 100001},
            {"max_prompt_characters": True},
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_literature_intent_uses_the_tool(self) -> None:
        intent = project_type("literature").intents["writing_check"]
        self.assertEqual(intent.tool.name, TOOL_WRITING_CHECK)

    def test_writing_questions_are_cued_in_the_project_types(self) -> None:
        for type_id in ("literature", "writing", "reviewing"):
            project = project_type(type_id)
            self.assertEqual(
                project.intents["writing_check"].tool.name,
                TOOL_WRITING_CHECK,
            )
            for question in (
                "check the grammar of the methods of draft.tex",
                "proofread the methods section",
                "check the English of the second paragraph",
                "are there typos in my manuscript?",
                "suggest a better phrasing for line 75",
                "split the sentence at line 75",
                "line 75 · style: “DeepTrack2 complements platforms like "
                "BiaPy” (47 words; consider splitting it)\n\n"
                "suggest a better phrasing",
            ):
                with self.subTest(type_id=type_id, question=question):
                    self.assertEqual(_cued_intent(project, question),
                                     "writing_check")
            for question in (
                "check the references of draft.tex",
                "which papers discuss writing style?",
                "summarize the paper",
                "what does line 3 of the table show?",
            ):
                with self.subTest(type_id=type_id, question=question):
                    self.assertNotEqual(_cued_intent(project, question),
                                        "writing_check")
        # The reviewer's own text stays with review_writing.
        reviewing = project_type("reviewing")
        for question in (
            "proofread my comments",
            "rewrite my report",
            "check the grammar of my comments: The author claim that",
            "check the English of my review",
            "any typos in my report?",
            "rephrase my comment on line 75 of the manuscript",
        ):
            with self.subTest(question=question):
                self.assertEqual(_cued_intent(reviewing, question),
                                 "review_writing")
        for question in (
            "check the wording of my assessment",
            "check the style of my evaluation",
            "check the grammar in our critique",
            "check the English of my feedback",
            "check the spelling of my recommendation",
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    _cued_intent(reviewing, question), "review_writing"
                )
        # Rewriting stays with the writing assistant's own intent.
        writing = project_type("writing")
        for question in ("rewrite this abstract",
                         "proofread this: The cells was moving."):
            with self.subTest(question=question):
                self.assertEqual(_cued_intent(writing, question), "writing")
        self.assertIn(".tex", writing.extensions)


class TestWritingCheckRun(WritingCheckFixture):

    def test_whole_document(self) -> None:
        result, context = self._run("check the grammar and style of "
                                    "draft.tex")
        answer = result.answer
        self.assertTrue(answer.startswith(
            "**Writing check of draft.tex** (the whole document)"
        ))
        for line in (
            "- line 4 · grammar: “the the” → “the” (the word is written "
            "twice)",
            "- line 6 · grammar: “We tracks” → “We tracked” (agreement)",
            "- line 6 · style: “in order to estimate” → “to estimate” "
            "(concise)",
            "- line 8 · consistency: “data set” → “dataset”",
            "- line 8 · style: “novel”",
        ):
            with self.subTest(line=line):
                self.assertIn(line, answer)
        self.assertNotIn("12 particles", answer)
        # The paragraphs behind the findings are the answer's evidence.
        self.assertIn("(agreement) [2]", answer)
        self.assertEqual(
            [(item["citation"], item["start_line"], item["end_line"])
             for item in result.evidence],
            [(1, 4, 4), (2, 6, 6), (3, 8, 8)],
        )
        self.assertIn("\\cite{a}", result.evidence[1]["text"])
        self.assertIn(
            "1 suggested change was dropped (1 numbers changed); they are "
            "listed in the report.", answer,
        )
        self.assertIn("draft_writing_check.md", answer)
        self.assertIn("scientific meaning", answer)
        # One brief call (no card), then grammar and style per paragraph.
        self.assertEqual(context.ask_model.call_count, 1 + 4 * 2)
        self.assertEqual(result.summary["model_calls"], 9)
        self.assertEqual(result.summary["model_checks"], 8)
        self.assertEqual(result.summary["model_attempted_checks"], 8)
        context.done.assert_called_once_with(
            "Checked 4 paragraphs", evidence_count=3
        )
        report = (self.root / "outputs" / "draft_writing_check.md")
        text = report.read_text(encoding="utf-8")
        self.assertIn("## 2 Methods", text)
        self.assertIn("| 6 | grammar | We tracks | We tracked | agreement |",
                      text)
        self.assertEqual(result.summary["findings"],
                         {"grammar": 2, "consistency": 1, "style": 2})
        self.assertEqual(result.summary["dropped_reasons"],
                         {"numbers changed": 1})
        self.assertIn("## Dropped suggestions", text)
        self.assertIn("| 6 | style | particles | 12 particles | it changes "
                      "numbers |", text)
        # Progress names each paragraph once, grammar then style.
        steps = [c.args[0] for c in context.progress.call_args_list
                 if c.args[0].startswith("Checking ") and "paragraph" in
                 c.args[0]]
        self.assertEqual(steps[:2], ["Checking grammar of paragraph 1 of 4",
                                     "Checking style of paragraph 1 of 4"])

    def test_part_and_card(self) -> None:
        card = Mock(return_value={"title": "Tracking", "aim": "Diffusion."})
        context = self._context(card=card)
        result, _ = self._run("proofread the methods section",
                              context, level="grammar")
        self.assertIn("(section 2 Methods)", result.answer)
        self.assertNotIn("the the", result.answer)
        # With a card, no brief call; grammar only, two paragraphs.
        self.assertEqual(context.ask_model.call_count, 2)
        prompt = context.ask_model.call_args_list[0].args[1]
        self.assertIn("Title: Tracking", prompt)
        card.assert_called_once_with(Path("draft.tex"))

    def test_quick_and_cancelled_plans(self) -> None:
        context = self._context("quick")
        result, _ = self._run("check the grammar of draft.tex", context,
                              confirmation="always", quick_paragraphs=1)
        context.confirm.assert_called_once()
        self.assertEqual(context.ask_model.call_count, 1 + 1)
        self.assertIn("Quick version: grammar of the first paragraph of 4.",
                      result.answer)
        context = self._context("cancel")
        result, _ = self._run("check the grammar of draft.tex", context,
                              confirmation="always")
        self.assertEqual(context.ask_model.call_count, 0)
        self.assertIn("The model checks were cancelled", result.answer)
        self.assertIn("“the the”", result.answer)

    def test_failed_calls_give_a_partial_result(self) -> None:
        context = self._context(
            ask_model=Mock(side_effect=RuntimeError("down")),
            card=Mock(return_value={"title": "T"}),
        )
        result, _ = self._run("check the grammar of draft.tex", context,
                              level="grammar")
        self.assertIn("“the the”", result.answer)
        self.assertEqual(result.summary.get("status"), "incomplete")

    def _check_notes(self, model) -> tuple[ToolResult, str]:
        """Check two paragraphs with a model; the answer and the report."""

        (self.root / "sources" / "notes.txt").write_text(
            "The birds sings at dawn.\n\nEach nest have two eggs.\n",
            encoding="utf-8",
        )
        result, _ = self._run("check the grammar of notes.txt", self._context(
            chunks=[chunk("n1", "notes", path="notes.txt")],
            source_files=lambda: {Path("notes.txt"): 1},
            card=Mock(return_value={"title": "Notes"}),
            ask_model=Mock(side_effect=model),
        ))
        report = self.root / "outputs" / "notes_writing_check.md"
        return result, report.read_text(encoding="utf-8")

    def test_reply_in_another_form_loses_no_finding(self) -> None:
        """Read a form that is a little different, and ask about another."""

        def model(system, prompt, tokens):
            if "Notes on this paragraph" in prompt:
                return ("ORIGINAL: Each nest have\nSUGGESTION: Each nest has"
                        "\nREASON: agreement")
            if '"""\nThe birds' in prompt:
                return ("**Original:** The birds sings\n"
                        "**Suggested:** The birds sing\n**Reason:** plural")
            return "\"have\" should be \"has\"."

        result, _ = self._check_notes(model)
        self.assertIn("2 grammar findings.", result.answer)
        self.assertIn("“The birds sings” → “The birds sing” (plural)",
                      result.answer)
        self.assertIn("“Each nest have” → “Each nest has” (agreement)",
                      result.answer)
        self.assertNotIn("Incomplete", result.answer)
        self.assertEqual(result.summary["model_checks"], 2)
        self.assertEqual(result.summary["model_attempted_checks"], 2)
        self.assertEqual(result.summary["model_calls"], 3)

    def test_paragraph_whose_reply_cannot_be_read_is_named(self) -> None:
        """Never say "No findings" for a paragraph that was not read."""

        def model(system, prompt, tokens):
            first = '"""\nThe birds' in prompt
            return "NONE" if first else "One verb is wrong."

        result, report = self._check_notes(model)
        for text in (result.answer, report):
            self.assertIn(
                "**Incomplete items** (not negative findings):\n- Paragraph "
                "at line 3 (grammar): The model's reply could not be read",
                text,
            )
        self.assertNotIn("by the model", result.answer)
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(result.summary["model_checks"], 1)
        self.assertEqual(result.summary["model_attempted_checks"], 2)
        self.assertEqual(result.summary["model_calls"], 3)

    def test_piece_of_a_sentence_is_dropped_and_listed(self) -> None:
        def model(system, prompt, tokens):
            if '"""\nThe birds' not in prompt:
                return "NONE"
            return ("ORIGINAL: The birds sings at dawn.\nSUGGESTION: birds "
                    "sings\nREASON: agreement")

        result, report = self._check_notes(model)
        self.assertIn("No findings.", result.answer)
        self.assertIn("1 suggested change was dropped (1 words left out); "
                      "they are listed in the report.", result.answer)
        self.assertIn("| 1 | grammar | The birds sings at dawn. | birds sings "
                      "| it is only a piece of the original |", report)
        self.assertEqual(result.summary["dropped_reasons"],
                         {"words left out": 1})

    def test_missing_section(self) -> None:
        result, _ = self._run("check the discussion section of draft.tex")
        self.assertEqual(
            result.answer,
            "There is no section called “discussion”. The headings of "
            "draft.tex are: 1 Introduction; 2 Methods; 3 Results. Name "
            "one, for example: check the grammar of section 1.",
        )
        choose = Mock(return_value=1)
        result, context = self._run(
            "check the discussion section of draft.tex",
            self._context(choose=choose), level="grammar",
        )
        self.assertIn("(section 2 Methods)", result.answer)
        self.assertEqual(choose.call_args.args[1][-1], "The whole document")
        # The page is shown the question and its options before the wait.
        shown = [
            call.kwargs["choice"] for call in context.progress.call_args_list
            if "choice" in call.kwargs
        ]
        self.assertEqual(shown[0]["options"][-1], "The whole document")

    def test_whole_document_instead_of_a_missing_section(self) -> None:
        context = self._context(choose=lambda question, options: (
            len(options) - 1
        ))
        result, _ = self._run("check the discussion section of draft.tex",
                              context, level="grammar")
        self.assertEqual(result.summary["scope"], "the whole document")
        self.assertIn("“the the”", result.answer)
        context.choose = lambda question, options: None
        result, _ = self._run("check the discussion section of draft.tex",
                              context)
        self.assertIn("no section called", result.answer)

    def test_findings_beyond_the_limit_stay_in_the_report(self) -> None:
        result, _ = self._run("check the grammar and style of draft.tex",
                              chat_findings=1)
        self.assertIn("“the the” → “the”", result.answer)
        self.assertNotIn("We tracked", result.answer)
        self.assertRegex(result.answer, r"\b4 more\b")
        report = (self.root / "outputs" / "draft_writing_check.md")
        self.assertIn("We tracked", report.read_text(encoding="utf-8"))

    def test_acronyms_without_a_definition_stand_below_the_findings(
        self,
    ) -> None:
        # They may be names, so they are not counted. The words around them
        # let the reader judge, and a number of the text is no citation.
        result, report = self._check_file("buoy.md", (
            "# A buoy\n\nThe tide gauge belongs to SMHI. Its tower is from "
            "NVE.\n\n"
            "The ZK and the WL sensors of the the new buoy were calibrated\n"
            "in the autumn by two divers who had never seen a buoy from\n"
            "below before, with the help of PTB [12] (left | right).\n"
        ))
        lines = result.answer.split("\n")
        self.assertEqual(lines[2], "1 grammar finding.")
        start = lines.index("**No definition found.** Some may be names; "
                            "check which ones your readers know.")
        self.assertEqual(lines[start - 2:start + 6], [
            "- line 5 · grammar: “the the” → “the” (the word is written "
            "twice) [1]", "", lines[start],
            "- line 3 · SMHI: “The tide gauge belongs to SMHI.” [2]",
            "- line 3 · NVE: “Its tower is from NVE.” [2]",
            "- line 5 · ZK, WL, PTB: “The ZK and the WL sensors of the the "
            "new buoy … below before, with the help of PTB (12) (left | "
            "right).” [1]",
            "",
            "*Suggested edits require author verification for scientific "
            "meaning.*",
        ])
        self.assertEqual(
            [item["start_line"] for item in result.evidence], [5, 3])
        self.assertEqual(sum(result.summary["findings"].values()), 1)
        # The report has the whole sentence. A later question about a line
        # finds only the finding.
        self.assertIn(
            "## No definition found\n\nSome may be names; check which ones "
            "your readers know.\n\n| Line | Acronyms | Sentence |\n"
            "| ---: | --- | --- |\n"
            "| 3 | SMHI | The tide gauge belongs to SMHI. |\n"
            "| 3 | NVE | Its tower is from NVE. |\n"
            "| 5 | ZK, WL, PTB | The ZK and the WL sensors of the the new "
            "buoy were calibrated in the autumn by two divers who had never "
            "seen a buoy from below before, with the help of PTB [12] (left "
            "\\| right). |\n", report)
        self.assertEqual([found.original for found in
                          shown_findings(result.answer)], ["the the"])

    def test_ten_acronyms_without_a_definition_in_the_chat(self) -> None:
        names = [f"Q{chr(65 + number)}" for number in range(12)]
        result, report = self._check_file("names.txt", "".join(
            f"The boat {name} is red.\n\n" for name in names))
        # A report is saved for the other two, also without a finding.
        self.assertIn("No findings.", result.answer)
        self.assertEqual(result.answer.count("is red.”"), 10)
        self.assertIn("“The boat QJ is red.” [10]\n\n*… and 2 more in the "
                      "report.*", result.answer)
        self.assertEqual(report.count("is red. |"), 12)
        self.assertIn("names_writing_check.md", result.answer)

    def test_acronyms_without_a_definition_in_a_part(self) -> None:
        text = ("# Nets\n\n## Abstract\n\nThe KX net floats.\n\n"
                "## Methods\n\nThe KX net is red, and the LY net is blue."
                "\n\n## Results\n\nThe LY net sank.\n")
        one, report = self._check_file(
            "nets.md", text, "the abstract of {name}")
        whole, _ = self._check_file("nets.md", text)
        part, _ = self._check_file(
            "nets.md", text, "the methods section of {name}")
        other, _ = self._check_file(
            "nets.md", text, "the results section of {name}")
        # Each is named once, where it first stands in what is checked.
        self.assertIn("- line 5 · KX: “The KX net floats.” [1]\n"
                      "- line 9 · LY: “", whole.answer)
        for shown in (one.answer, report):
            self.assertIn("It may be a name; check whether your readers "
                          "know it.", shown)
        self.assertIn("- line 9 · KX, LY: “The KX net is", part.answer)
        self.assertNotIn("No definition found", other.answer)

    def test_acronym_without_a_definition_in_the_question(self) -> None:
        result, _ = self._check_file(
            "notes.txt", "Nothing of it.\n",
            "\"The TQ boat sails on Sundays.\"")
        self.assertIn("- question text · TQ: “The TQ boat sails on Sundays.”"
                      "\n", result.answer)
        self.assertEqual(result.evidence, ())

    def test_text_in_other_files_is_mentioned(self) -> None:
        (self.root / "sources" / "draft.tex").write_text(DRAFT.replace(
            "\\section{Results}", "\\input{methods}\n\\section{Results}"
        ), encoding="utf-8")
        result, _ = self._run("check the grammar of draft.tex")
        self.assertIn("“the the”", result.answer)
        self.assertIn("only this selected file was checked", result.answer)

    def test_file_that_cannot_be_opened(self) -> None:
        (self.root / "sources" / "draft.docx").write_bytes(b"no Word file")
        context = self._context(
            chunks=[chunk("w", "Methods", path="draft.docx")],
            source_files=lambda: {Path("draft.docx"): 1},
        )
        for question in ("check the grammar of draft.docx",
                         "rephrase line 1 of draft.docx"):
            with self.subTest(question=question):
                result, _ = self._run(question, context)
                self.assertIn("I could not read draft.docx. Please check",
                              result.answer)
                self.assertEqual(result.evidence, ())
        context.ask_model.assert_not_called()

    def test_document_without_sections(self) -> None:
        (self.root / "sources" / "notes.txt").write_text(
            "We tracks the the particles.\n", encoding="utf-8"
        )
        context = self._context(
            chunks=[chunk("n1", "notes", path="notes.txt")],
            source_files=lambda: {Path("notes.txt"): 1},
            card=Mock(return_value={"title": "Notes"}),
        )
        result, _ = self._run("check the grammar of notes.txt", context)
        report = (self.root / "outputs" / "notes_writing_check.md")
        self.assertIn("## Findings", report.read_text(encoding="utf-8"))
        self.assertNotIn("**", result.answer.split("\n", 2)[2])

    def test_clean_text_says_what_was_checked(self) -> None:
        (self.root / "sources" / "notes.txt").write_text(
            "We track particles.\n\nThey move fast.\n", encoding="utf-8"
        )
        context = self._context(
            chunks=[chunk("n1", "notes", path="notes.txt")],
            source_files=lambda: {Path("notes.txt"): 1},
            card=Mock(return_value={"title": "Notes"}),
        )
        result, _ = self._run("check the grammar of notes.txt", context)
        self.assertIn("No findings.", result.answer)
        self.assertIn(
            "*Checked 2 paragraphs (6 words): grammar by the model; "
            "acronyms, terms, spelling and sentence length by rules.*",
            result.answer,
        )

    def test_project_text_does_not_add_a_false_finding(self):
        """Check a paragraph without the instructions of the project.

        The fake model replies as Qwen3-8B did: with the instructions of the
        writing assistant it flagged the correct plural "analyses", without
        them it found nothing to change.

        """

        paragraph = (
            "We analyzed 40 synthetic recordings. The analyses used NMF "
            "with four components and an MLP with one hidden layer of 16 "
            "units."
        )
        (self.root / "sources" / "paper.md").write_text(
            f"# Paper\n\n## 2.1 Data analysis\n\n{paragraph}\n",
            encoding="utf-8",
        )
        writing = project_type("writing").system_prompt

        def model(system, prompt, tokens):
            if writing in system:
                return ("ORIGINAL: The analyses used NMF\n"
                        "SUGGESTION: The analysis used NMF\n"
                        "REASON: Subject-verb agreement\n")
            return "NONE"

        context = self._context(
            instruct=InstructionContext(writing).compose,
            chunks=[chunk("p1", paragraph, path="paper.md")],
            source_files=lambda: {Path("paper.md"): len(paragraph)},
            card=Mock(return_value={"title": "Paper"}),
            ask_model=Mock(side_effect=model),
        )
        result, _ = self._run(
            "Check the grammar of section 2.1 of paper.md", context,
            level="grammar",
        )
        self.assertEqual(result.summary["scope"],
                         "section 2.1 Data analysis")
        self.assertEqual(result.summary["model_checks"], 1)
        self.assertEqual(result.summary["findings"]["grammar"], 0)
        self.assertEqual(result.summary["dropped"], 0)
        self.assertNotIn("The analysis used NMF", result.answer)

    def test_parent_latex_file_is_not_silently_checked_as_empty(self) -> None:
        """Keep referenced files behind explicit source selection.

        """

        (self.root / "sources" / "main.tex").write_text(
            "\\begin{document}\n\\input{chapter}\n"
            "\\end{document}\n", encoding="utf-8"
        )
        context = self._context(
            chunks=[chunk("main", "text", path="main.tex")],
            source_files=lambda: {Path("main.tex"): 1},
        )
        result, _ = self._run("check the grammar of main.tex", context)
        self.assertIn(
            "does not assemble multi-file manuscripts", result.answer
        )
        context.ask_model.assert_not_called()

    def test_quoted_text_not_in_the_document(self) -> None:
        result, context = self._run(
            "check the grammar of this sentence: The results was clear "
            "and robust.", level="grammar",
        )
        self.assertIn("(the text in the question)", result.answer)
        self.assertEqual(result.evidence, ())
        self.assertEqual(context.ask_model.call_count, 1 + 1)

    def test_question_text_is_never_attributed_to_a_source(self) -> None:
        """Do not cite the selected file for user-provided words.

        """

        result, context = self._run(
            "check the grammar of this: The the results was clear and "
            "robust.", level="grammar",
        )
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.summary["text_origin"], "question")
        self.assertIn("text supplied in the question", result.answer)
        self.assertNotIn("[1]", result.answer)
        self.assertNotIn("line 1", result.answer)
        report = self.root / "outputs" / "question_writing_check.md"
        self.assertTrue(report.exists())
        self.assertIn("text supplied in the question", report.read_text())
        context.done.assert_called_once_with(
            "Checked 1 paragraph", evidence_count=0
        )

    def test_unselected_document(self) -> None:
        context = self._context(source_files=lambda: {})
        result, _ = self._run("check draft.tex", context)
        self.assertIn("could not be identified", result.answer)
        self.assertEqual(result.evidence, ())
        context.ask_model.assert_not_called()
        self.assertFalse((self.root / "outputs").exists())

    def test_changed_source_rejected_before_review(self) -> None:
        context = self._context()
        (self.root / "sources" / "draft.tex").write_text(
            "Changed after capture.", encoding="utf-8",
        )
        with self.assertRaises(SourceViewConflict):
            self._run("check draft.tex", context)
        context.ask_model.assert_not_called()
        self.assertFalse((self.root / "outputs").exists())

    def test_changed_source_rejected_before_report(self) -> None:
        context = self._context()

        def edit_then_reply(system, prompt, tokens):
            (self.root / "sources" / "draft.tex").write_text(
                "Changed during review.", encoding="utf-8",
            )
            return _model(system, prompt, tokens)

        context.ask_model.side_effect = edit_then_reply
        with self.assertRaises(SourceViewConflict):
            self._run("check draft.tex", context)
        context.ask_model.assert_called()
        self.assertFalse((self.root / "outputs").exists())

    def test_marks_of_a_pdf_are_not_checked(self) -> None:
        """Send the model what the authors wrote, not a line of the library."""

        page = Page([
            (72, 700, "We tracks particles in order to estimate diffusion."),
            (580, 600, "This copy are for the harbour library", 8, 0, 270),
        ])
        (self.root / "sources" / "draft.pdf").write_bytes(
            make_pdf(page, page)
        )
        context = self._context(
            chunks=[chunk("w1", "We tracks", path="draft.pdf")],
            source_files=lambda: {Path("draft.pdf"): 1},
        )
        result, _ = self._run("check the grammar of draft.pdf", context,
                              level="grammar")
        self.assertIn("“We tracks” → “We tracked”", result.answer)
        context.ask_model.assert_called()
        for call in context.ask_model.call_args_list:
            self.assertNotIn("harbour", str(call))

    def test_word_document(self) -> None:
        word = WordDocument()
        word.add_heading("Methods", level=1)
        word.add_paragraph("We tracks particles in order to estimate "
                           "diffusion.")
        word.save(self.root / "sources" / "draft.docx")
        context = self._context(
            chunks=[chunk("w1", "Methods", path="draft.docx")],
            source_files=lambda: {Path("draft.docx"): 1},
        )
        result, _ = self._run("check the grammar of draft.docx", context,
                              level="grammar")
        self.assertIn("**Methods**", result.answer)
        self.assertIn("“We tracks” → “We tracked”", result.answer)
        self.assertIn("extracted-text line", result.answer)
        self.assertIn("not native PDF or Word", result.answer)
        self.assertEqual(context.done.call_args.kwargs["evidence_count"],
                         len(result.evidence))


if __name__ == "__main__":
    unittest.main()
