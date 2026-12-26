"""Test rewriting a sentence or paragraph after a writing check.

Check follow-up requests, their options, the limit of their prompt, and
that only rewrites get the instructions of the project.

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
from kilin.tools._contract import EarlierTurn
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.writing_check._support import WritingCheckFixture


class TestRewrites(WritingCheckFixture):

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

    def test_rewrite_of_an_unclear_document(self) -> None:
        files = ("draft.tex", "notes.tex")
        (self.root / "sources" / "notes.tex").write_text(
            "\\section{Notes}\nWe tracks cells.\n", encoding="utf-8"
        )
        context = self._context(
            chunks=[chunk(name, "text", path=name) for name in files],
            source_files=lambda: dict.fromkeys(map(Path, files), 1),
        )
        for question, name in (
            ("rephrase line 6", "draft.tex"),
            ("rephrase line 6 of missing.tex", "missing.tex"),
        ):
            with self.subTest(question=question):
                result, _ = self._run(question, context)
                self.assertIn(name, result.answer)
                self.assertEqual(result.evidence, ())
        context.ask_model.assert_not_called()
        context.choose = lambda question, options: 0
        result, _ = self._run("rephrase line 6", context)
        self.assertIn("**Rewriting line 6 of draft.tex**", result.answer)

    def test_rewrite_in_two_documents(self) -> None:
        files = ("draft.tex", "notes.tex")
        (self.root / "sources" / "notes.tex").write_text(
            "\\section{Notes}\nWe tracks cells.\n", encoding="utf-8"
        )
        context = self._context(
            chunks=[chunk(name, "text", path=name) for name in files],
            source_files=lambda: dict.fromkeys(map(Path, files), 1),
        )
        question = "rephrase line 2 of draft.tex and notes.tex"
        earlier = (EarlierTurn(
            1, "check notes.tex", paths=(Path("notes.tex"),),
            answer="**Writing check of notes.tex** (the whole document)",
        ),)
        for turns in ((), earlier):
            with self.subTest(earlier=len(turns)):
                context.choose = None
                answer = self._run(question, context, turns)[0].answer
                self.assertIn("No single document was chosen", answer)
                self.assertIn("draft.tex, notes.tex", answer)
                self.assertIn("rephrase line 2 of draft.tex", answer)
                context.choose = Mock(return_value=1)
                answer = self._run(question, context, turns)[0].answer
                self.assertIn("**Rewriting line 2 of notes.tex**", answer)
                self.assertEqual(
                    context.choose.call_args.args[0],
                    "In which document should I rewrite the line?",
                )

    def test_document_that_was_removed(self) -> None:
        earlier = (EarlierTurn(
            1, "check the grammar of old.tex", paths=(Path("old.tex"),),
            answer="**Writing check of old.tex** (the whole document)",
        ),)
        result, context = self._run(
            "suggest a better phrasing for line 6", earlier=earlier
        )
        self.assertEqual(result.evidence, ())
        self.assertNotIn("draft.tex", result.answer)
        context.ask_model.assert_not_called()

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


if __name__ == "__main__":
    unittest.main()
