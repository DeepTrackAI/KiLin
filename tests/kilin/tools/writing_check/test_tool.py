"""Test the writing_check tool package without live model backends.

Check the registry entry and intent, settings validation, and full runs
on a small LaTeX project with a stub model: the part checked, the plan
and its quick and cancelled versions, the saved report, failed calls, a
part the document does not have, and Word files read through their
source reader.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from docx import Document as WordDocument

from kilin.answering import _cued_intent
from kilin.project_type import project_type
from kilin.source_views import SourceViewConflict
from kilin.tools import writing_check as tool
from kilin.tools._contract import EarlierTurn, ToolRequest
from kilin._instructions import InstructionContext
from kilin.tools._registry import TOOL_WRITING_CHECK
from tests.kilin.tools._contract_support import (
    assert_packaged_defaults,
    assert_registry_entry,
)
from tests.kilin.tools._shared._support import bind_sources, chunk

DRAFT = r"""\documentclass{article}
\begin{document}
\section{Introduction}
Single-particle tracking (SPT) reveals the the diffusion of molecules.
\section{Methods}
We tracks particles in order to estimate diffusion \cite{a}.

The SPT data set was analysed with a novel pipeline.
\section{Results}
The dataset showed that the dataset is large.
\end{document}
"""


def _model(system: str, prompt: str, tokens: int | None) -> str:
    """Answer like a model: a brief, rewrites, or a paragraph's changes."""
    if "rewrite text" in system:
        return (
            "OPTION: We tracked particles to estimate diffusion [cite].\n"
            "OPTION: We tracked particles in order to...\n"
            "OPTION: We tracked particles with remarkable new hardware to "
            "estimate diffusion [cite].\n"
        )
    if "describe documents" in system:
        return "A biophysics article on particle tracking."
    checked = '"""\nWe tracks' in prompt  # The paragraph, not context.
    if checked and "Find the grammar errors" in prompt:
        return ("ORIGINAL: We tracks\nSUGGESTION: We tracked\n"
                "REASON: agreement\n")
    if checked:
        return ("ORIGINAL: in order to estimate\nSUGGESTION: to estimate\n"
                "REASON: concise\nORIGINAL: particles\nSUGGESTION: 12 "
                "particles\nREASON: invented\n")
    return "NONE"


class TestWritingCheckPackage(unittest.TestCase):

    def test_registry_uses_package_entry_points(self) -> None:
        assert_registry_entry(self, "writing_check", tool, non_followup=True)

    def test_packaged_defaults_are_documented(self) -> None:
        assert_packaged_defaults(self, tool, tool.WritingCheckSettings)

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


class TestWritingCheckRun(unittest.TestCase):

    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "sources").mkdir()
        (self.root / "sources" / "draft.tex").write_text(
            DRAFT, encoding="utf-8"
        )

    def _context(self, choice: str = "continue", **extra) -> SimpleNamespace:
        values = dict(
            instruct=lambda system: system,
            project_root=self.root,
            source_root=self.root / "sources",
            chunks=[chunk("d1", DRAFT, path="draft.tex")],
            source_files=lambda: {Path("draft.tex"): len(DRAFT)},
            rank=lambda text: [],
            retrieval_count=5,
            progress=Mock(), done=Mock(),
            ask_model=Mock(side_effect=_model),
            ask_router=Mock(return_value="NONE"),
            confirm=Mock(return_value=choice),
            choose=None,
            trace=SimpleNamespace(emit=Mock()), trace_turn_id=None,
            card=None,
        )
        values.update(extra)
        context = SimpleNamespace(**values)
        bind_sources(context, selected=context.source_files())
        return context

    def _run(self, question: str, context=None, earlier=(), **settings):
        context = context or self._context()
        request = ToolRequest(question, question, earlier=earlier)
        return tool.run(
            tool.WritingCheckSettings(**settings), request, context
        ), context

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

    def test_rewrite_follow_up(self) -> None:
        first, _ = self._run("check the grammar of draft.tex")
        earlier = (EarlierTurn(
            1, "check the grammar of draft.tex", answer=first.answer,
            paths=tuple(item["path"] for item in first.evidence),
        ),)
        context = self._context()
        result, context = self._run(
            "suggest a better phrasing for line 6", context, earlier
        )
        answer = result.answer
        self.assertTrue(answer.startswith(
            "**Rewriting line 6 of draft.tex**\n\nText: “We tracks "
            "particles in order to estimate diffusion [cite].” [1]"
        ))
        self.assertIn(
            "1. “We tracked particles to estimate diffusion [cite].”",
            answer,
        )
        self.assertNotIn("2. ", answer)
        for why in ("cut short with an ellipsis",
                    "adds words the paragraph does not have"):
            with self.subTest(why=why):
                self.assertIn(why, answer)
        self.assertEqual(context.ask_model.call_count, 1)
        self.assertEqual(result.evidence[0]["start_line"], 6)
        self.assertEqual(result.summary["rewrites"], 1)

    def test_rewrite_without_an_earlier_check(self) -> None:
        result, _ = self._run("rephrase line 6 of draft.tex")
        self.assertIn("**Rewriting line 6 of draft.tex**", result.answer)
        result, _ = self._run("rephrase line 2 of draft.tex")
        self.assertEqual(result.answer,
                         "Line 2 of draft.tex holds no prose to rewrite.")

    def test_failed_rewrite_does_not_claim_completion(self) -> None:
        """A failed model request must not report a successful rewrite.

        """

        context = self._context(
            ask_model=Mock(side_effect=RuntimeError("model unavailable")),
        )
        result, _ = self._run("rephrase line 6 of draft.tex", context)
        self.assertEqual(result.summary["status"], "incomplete")
        self.assertIn("no rewrite was produced", result.answer)
        context.done.assert_called_once_with(
            "Rewrite failed at line 6", evidence_count=1
        )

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

    def test_absolute_call_cap_without_confirmation(self) -> None:
        """Stop at a hard limit even in a script without callbacks.

        """

        context = self._context(confirm=None)
        result, _ = self._run(
            "check grammar and style of draft.tex", context,
            level="all", max_model_calls=2,
        )
        self.assertEqual(context.ask_model.call_count, 2)
        self.assertEqual(result.summary["model_calls"], 2)
        self.assertEqual(result.summary["model_checks"], 1)
        self.assertEqual(result.summary["omitted_model_checks"], 7)
        self.assertEqual(result.summary["status"], "partial")
        self.assertIn("7 model checks were not run", result.answer)
        self.assertIn("Unreviewed paragraphs", result.answer)
        plan = context.trace.emit.call_args_list[0].kwargs["data"]
        self.assertEqual(plan["batches"], 9)
        self.assertEqual(plan["batches_to_run"], 2)
        self.assertTrue((self.root / "outputs" /
                         "draft_writing_check.md").exists())

    def test_one_call_is_used_for_review_not_optional_brief(self) -> None:
        """A tight budget prioritizes checking the requested prose.

        """

        context = self._context(confirm=None)
        result, _ = self._run(
            "check the grammar of draft.tex", context,
            level="grammar", max_model_calls=1,
        )
        self.assertEqual(context.ask_model.call_count, 1)
        self.assertNotIn("Describing the document", [
            call.args[0] for call in context.progress.call_args_list
        ])
        self.assertEqual(result.summary["model_checks"], 1)
        self.assertEqual(result.summary["model_calls"], 1)
        self.assertEqual(result.summary["omitted_model_checks"], 3)

    def test_model_failures_still_use_the_budget(self) -> None:
        """Count failed requests and do not retry past the limit.

        """

        context = self._context(
            confirm=None, card=Mock(return_value={"title": "Draft"}),
            ask_model=Mock(side_effect=RuntimeError("offline")),
        )
        result, _ = self._run(
            "check the grammar of draft.tex", context,
            level="grammar", max_model_calls=2,
        )
        self.assertEqual(context.ask_model.call_count, 2)
        self.assertEqual(result.summary["model_calls"], 2)
        self.assertEqual(result.summary["omitted_model_checks"], 2)
        self.assertEqual(result.summary["model_checks"], 0)
        self.assertEqual(result.summary["model_attempted_checks"], 2)
        context.done.assert_called_once_with(
            "Completed 0 of 4 model checks",
            evidence_count=len(result.evidence),
        )
        self.assertEqual(result.summary["status"], "incomplete")

    def test_mixed_model_results_report_only_completed_checks(self) -> None:
        """A failed request must not inflate completion counters.

        """

        model = Mock(side_effect=[RuntimeError("offline"), "NONE",
                                  "NONE", "NONE"])
        context = self._context(
            card=Mock(return_value={"title": "Draft"}), ask_model=model,
        )
        result, _ = self._run(
            "check the grammar of draft.tex", context,
            level="grammar",
        )
        self.assertEqual(result.summary["model_calls"], 4)
        self.assertEqual(result.summary["model_attempted_checks"], 4)
        self.assertEqual(result.summary["model_checks"], 3)
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(context.done.call_args.args[0],
                         "Completed 3 of 4 model checks")

    def test_oversized_paragraph_is_not_sent_to_the_model(self) -> None:
        """Bound every prompt without silently truncating the source.

        """

        (self.root / "sources" / "draft.tex").write_text(
            "\\begin{document}\n\\section{Short}\n"
            "We tracks particles.\n\n\\section{Long}\n"
            + "Longword sentence. " * 1300 + "\n\\end{document}\n",
            encoding="utf-8",
        )
        context = self._context(
            card=Mock(return_value={"title": "Draft"}),
        )
        result, _ = self._run(
            "check the grammar of draft.tex", context,
            level="grammar", max_prompt_characters=3000,
        )
        self.assertEqual(context.ask_model.call_count, 1)
        self.assertEqual(result.summary["model_checks"], 1)
        self.assertEqual(result.summary["model_attempted_checks"], 1)
        self.assertEqual(result.summary["prompt_skipped_checks"], 1)
        self.assertEqual(result.summary["omitted_model_checks"], 1)
        self.assertEqual(result.summary["budget_omitted_checks"], 0)
        self.assertEqual(result.summary["status"], "partial")
        self.assertIn("not truncated", result.answer)
        self.assertEqual(context.done.call_args.args[0],
                         "Completed 1 of 2 model checks")
        self.assertLess(
            sum(len(text) for text in context.ask_model.call_args.args[:2]),
            3001,
        )

    def test_instruction_overhead_is_included_in_hard_prompt_limit(self):
        """Bound a composed rewrite; checks do not carry the text."""

        instructions = InstructionContext("Neutral wording. " * 300)
        context = self._context(instruct=instructions.compose)
        result, _ = self._run(
            "check grammar of draft.tex", context,
            level="grammar", max_prompt_characters=3000,
        )
        self.assertEqual(result.summary["model_checks"], 4)
        self.assertEqual(result.summary["prompt_skipped_checks"], 0)
        context.ask_model.reset_mock()
        result, _ = self._run(
            "rephrase line 6 of draft.tex", context,
            max_prompt_characters=3000,
        )
        context.ask_model.assert_not_called()
        self.assertEqual(result.summary["reason"], "prompt_limit")

    def test_checks_are_isolated_and_rewrites_composed(self):
        """Keep project text out of the brief and findings only."""

        instructions = InstructionContext("Project marker", "Intent marker")
        context = self._context(instruct=instructions.compose)
        result, _ = self._run("check the grammar and style of draft.tex",
                              context)
        systems = [c.args[0] for c in context.ask_model.call_args_list]
        self.assertEqual(len(systems), 1 + 4 * 2)
        self.assertNotIn("marker", "".join(systems))
        self.assertIn("We tracked", result.answer)
        context.ask_model.reset_mock()
        self._run("rephrase line 6 of draft.tex", context)
        self.assertTrue(context.ask_model.call_args.args[0].startswith(
            "Project marker\n\nIntent marker\n\n"
        ))

    def test_project_text_does_not_add_a_false_finding(self):
        """Check IU040 Q2's paragraph as the writing project type does.

        The fake model replies as Qwen3-8B did: with the writing
        assistant's instructions it flagged the correct plural "analyses",
        without them it found nothing to change.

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

    def test_oversized_optional_brief_is_skipped(self) -> None:
        """An oversized document description must not block a short check.

        """

        headings = "".join(
            f"# Heading number {i} with a long description\n\n"
            for i in range(120)
        )
        (self.root / "sources" / "outline.md").write_text(
            headings + "# Last\n\nWe tracks particles.\n",
            encoding="utf-8",
        )
        context = self._context(
            chunks=[chunk("o1", "text", path="outline.md")],
            source_files=lambda: {Path("outline.md"): 1},
        )
        result, _ = self._run(
            "check grammar of outline.md", context,
            level="grammar", max_prompt_characters=3000,
        )
        self.assertTrue(result.summary["brief_skipped_for_prompt_size"])
        self.assertEqual(result.summary["model_calls"], 1)
        self.assertEqual(result.summary["model_checks"], 1)
        self.assertIn("document description was skipped", result.answer)

    def test_oversized_rewrite_is_skipped(self) -> None:
        """Follow-up rewrites obey the same prompt-size limit.

        """

        (self.root / "sources" / "long.txt").write_text(
            "word " * 4000, encoding="utf-8"
        )
        context = self._context(
            chunks=[chunk("l1", "text", path="long.txt")],
            source_files=lambda: {Path("long.txt"): 1},
        )
        result, _ = self._run(
            "rephrase line 1 of long.txt", context,
            max_prompt_characters=3000,
        )
        context.ask_model.assert_not_called()
        self.assertEqual(result.summary["model_calls"], 0)
        self.assertEqual(result.summary["reason"], "prompt_limit")
        self.assertEqual(result.evidence, ())
        self.assertIn("not truncated", result.answer)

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

    def test_word_followup_rewrites_flagged_sentence_only(self) -> None:
        """Parse extracted-text findings rather than the full paragraph.

        """

        word = WordDocument()
        word.add_heading("Methods", level=1)
        word.add_paragraph("We tracks particles. This sentence is fine.")
        word.save(self.root / "sources" / "draft.docx")
        context = self._context(
            chunks=[chunk("w1", "Methods", path="draft.docx")],
            source_files=lambda: {Path("draft.docx"): 1},
        )
        first, _ = self._run(
            "check the grammar of draft.docx", context, level="grammar"
        )
        self.assertIn("extracted-text line", first.answer)
        earlier = (EarlierTurn(
            1, "check the grammar of draft.docx", answer=first.answer,
            paths=(Path("draft.docx"),),
        ),)
        context.ask_model.reset_mock()
        result, _ = self._run(
            "rephrase extracted-text line 3 of draft.docx",
            context, earlier=earlier,
        )
        self.assertIn("Rewriting extracted-text line", result.answer)
        prompt = context.ask_model.call_args.args[1]
        self.assertIn('Text to rewrite:\n"""\nWe tracks particles.',
                      prompt)
        self.assertIn("Paragraph, for reference only", prompt)
        self.assertNotIn('Text to rewrite:\n"""\nWe tracks particles. '
                         "This sentence is fine.", prompt)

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
