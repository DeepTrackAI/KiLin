"""Test the limits of a writing check: model calls and prompt size.

Check what is left out when a limit is reached, and that the answer says
so.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.writing_check._support import WritingCheckFixture


class TestLimits(WritingCheckFixture):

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

    def test_second_requests_count_and_stop_at_the_limit(self) -> None:
        """Ask again for an unreadable reply only within the budget.

        """

        for most, checked, omitted in ((1, 0, 3), (2, 0, 3), (5, 0, 1)):
            with self.subTest(most=most):
                context = self._context(
                    confirm=None, card=Mock(return_value={"title": "Draft"}),
                    ask_model=Mock(return_value="It is not quite right."),
                )
                result, _ = self._run(
                    "check the grammar of draft.tex", context,
                    level="grammar", max_model_calls=most,
                )
                self.assertEqual(context.ask_model.call_count, most)
                self.assertEqual(result.summary["model_calls"], most)
                self.assertEqual(result.summary["model_checks"], checked)
                self.assertEqual(result.summary["budget_omitted_checks"],
                                 omitted)
                self.assertEqual(
                    result.answer.count("reply could not be read"),
                    4 - omitted,
                )

    def test_second_request_obeys_the_limit_of_its_prompt(self) -> None:
        """A long unreadable reply is reported, not sent back or cut.

        """

        context = self._context(
            card=Mock(return_value={"title": "Draft"}),
            ask_model=Mock(return_value="It is not quite right. " * 200),
        )
        result, _ = self._run(
            "check the grammar of the methods of draft.tex", context,
            level="grammar", max_prompt_characters=3000,
        )
        self.assertEqual(context.ask_model.call_count, 2)
        self.assertEqual(result.summary["model_attempted_checks"], 2)
        self.assertEqual(result.summary["prompt_skipped_checks"], 0)
        self.assertEqual(result.answer.count("reply could not be read"), 2)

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


if __name__ == "__main__":
    unittest.main()
