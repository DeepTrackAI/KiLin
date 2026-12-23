"""Test the batch_review tool package without live model backends.

Check configuration ownership, public registry entries, settings validation,
and deterministic execution behavior.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin.retrievals.code_graph import CodeGraph
from kilin.tools import ToolRequest
from kilin.tools import batch_review as tool
from kilin.tools.batch_review import tool as implementation

from tests.kilin.tools._contract_support import (
    assert_packaged_defaults,
    assert_registry_entry,
)
from tests.kilin.tools._shared._support import bind_sources, chunk


def _review(question, passages, notes, answer):
    """Read passages of one file and answer with the given replies."""

    context = SimpleNamespace(
        instruct=lambda system, **kwargs: system,
        chunks=passages, graph=CodeGraph((), ()), retrieval_count=5,
        rank=Mock(return_value=[]), ask_model=Mock(return_value=notes),
        write=Mock(return_value=answer), progress=Mock(), done=Mock(),
        trace=SimpleNamespace(emit=Mock(), include_content=True),
        trace_turn_id="test", model_id="fake", confirm=None,
    )
    bind_sources(context)
    with (
        patch.object(implementation, "term_hits", return_value=([], [])),
        patch.object(implementation, "confirm_plan",
                     return_value=("continue", False)),
    ):
        result = tool.run(
            tool.ReviewSettings(), ToolRequest(question, question), context
        )
    return result, context


class TestBatchReview(unittest.TestCase):
    """Verify independent configuration and offline functionality."""

    def test_registry_uses_package_entry_points(self) -> None:
        """Resolve parser and runner to the packaged implementation.

        """

        assert_registry_entry(
            self, "batch_review", tool
        )

    def test_packaged_defaults_and_project_type_overrides(self) -> None:
        """Use the tool-local JSON when settings are not supplied.

        """

        assert_packaged_defaults(
            self, tool, tool.ReviewSettings,
        )

    def test_invalid_project_type_settings(self) -> None:
        """Reject out-of-range, mistyped and unknown overrides.

        """

        invalid_settings = (
            {'part_tokens': 20},
            {'confirmation': 'invalid'},
            {"unknown": True},
        )
        for values in invalid_settings:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_answer_prompt_requires_citations(self) -> None:
        """Build a grounded answer prompt without calling any model.

        """

        system, question = tool.answer_prompt(
            "What happened?", "paper.pdf", [(1, ["[4] evidence"])],
            1, "Short answer",
        )
        self.assertIn("cite passage numbers", system)
        self.assertIn("[4] evidence", question)
        self.assertIn("Short answer", question)
        # 110 Q8 repeated all 13 notes. The project's guidance comes last.
        self.assertIn("Leave out details the question does not ask\nfor.\n\n"
                      "Short answer", question)
        empty_system, empty_question = tool.answer_prompt(
            "What happened?", "paper.pdf", [(1, [])], 1, None,
        )
        self.assertIn("If none are given, do not cite.", empty_system)
        self.assertNotRegex(
            empty_system + empty_question, r"\[\d+\]",
        )

    def test_worded_citations_are_linked(self) -> None:
        """Put brackets around a number that the answer names in words."""

        passages = [
            chunk("a", "The exposure is 37 ms.", path="paper_a.md"),
            chunk("b", "The study has no replicate.", path="paper_a.md",
                  line=5),
        ]
        question = "Read the whole paper_a.md and explain its method."
        notes = "- The exposure is 37 ms [1]\n- There is no replicate [2]"
        for answer, expected, linked in (
            ("The exposure is 37 ms (citation 1).",
             "The exposure is 37 ms (citation [1]).", 1),
            ("The exposure is 37 ms [1].", "The exposure is 37 ms [1].",
             None),
            # No note cites a passage 3.
            ("The exposure is 37 ms (citation 3).",
             "The exposure is 37 ms (citation 3).", None),
        ):
            with self.subTest(answer=answer):
                result, _ = _review(question, passages, notes, answer)
                self.assertEqual(result.answer, expected)
                self.assertEqual(
                    result.summary.get("linked_citations"), linked
                )


if __name__ == "__main__":
    unittest.main()
