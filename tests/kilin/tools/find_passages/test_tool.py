"""Test the settings, prompts and sentences of the passage search.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools import find_passages as tool


class TestFindPassages(unittest.TestCase):
    """Verify independent configuration and offline functionality."""

    def test_invalid_project_type_settings(self) -> None:
        """Reject out-of-range, mistyped and unknown overrides.

        """

        invalid_settings = (
            {'batch_tokens': 0},
            {'quick_passages': 4},
            {"unknown": True},
        )
        for values in invalid_settings:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_topic_and_judgement_prompts(self) -> None:
        """Generate complete, deterministic model prompts.

        """

        _, prompt = tool.topic_prompt("List papers using deep learning")
        self.assertIn("deep learning", prompt)
        from tests.kilin.tools._shared._support import chunk
        sentences = tool.split_sentences([
            chunk("1", "This sentence has enough words for testing."
                  " Another sentence has enough useful words.")
        ])
        self.assertEqual(len(sentences), 2)
        _, judge = tool.judge_prompt("testing", sentences)
        self.assertIn("testing", judge)

    def test_overlapping_passages_do_not_duplicate_sentences(self) -> None:
        """Deduplicate source sentences across overlapping chunks.

        """

        from tests.kilin.tools._shared._support import chunk
        same = "This sentence clearly contains enough words."
        pieces = [chunk("1", same), chunk("2", same)]
        self.assertEqual(len(tool.split_sentences(pieces)), 1)


if __name__ == "__main__":
    unittest.main()
