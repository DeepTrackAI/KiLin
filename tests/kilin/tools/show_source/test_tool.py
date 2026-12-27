"""Test the settings and the prompt of the explanation of a source.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools import show_source as tool


class TestShowSource(unittest.TestCase):
    """Verify independent configuration and offline functionality."""

    def test_invalid_project_type_settings(self) -> None:
        """Reject out-of-range, mistyped and unknown overrides.

        """

        invalid_settings = (
            {'max_passages': 0},
            {'context_sentences': 11},
            {"unknown": True},
        )
        for values in invalid_settings:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_explanation_prompt_includes_exact_text(self) -> None:
        """Preserve the cited passage and its source label.

        """

        system, prompt = tool.explain_prompt(
            "Explain this", [(1, "paper.md", ">>Important<<")]
        )
        self.assertIn("Use only the text shown", system)
        self.assertIn("paper.md", prompt)
        self.assertIn(">>Important<<", prompt)

    def test_wishes_stand_after_the_question(self) -> None:
        passage = [(1, "paper.md", ">>Important<<")]
        system, prompt = tool.explain_prompt("Explain this", passage)
        self.assertTrue(prompt.endswith("Question: Explain this"))
        self.assertEqual(
            tool.explain_prompt("Explain this", passage, "In German."),
            (system, prompt + "\n\nIn German."))


if __name__ == "__main__":
    unittest.main()
