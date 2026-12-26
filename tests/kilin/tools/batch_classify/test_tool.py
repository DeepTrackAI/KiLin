"""Test the settings, categories and labels of the classification.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools import batch_classify as tool


class TestBatchClassify(unittest.TestCase):
    """Verify independent configuration and offline functionality."""

    def test_invalid_project_type_settings(self) -> None:
        """Reject out-of-range, mistyped and unknown overrides.

        """

        invalid_settings = (
            {'batch_tokens': 100},
            {'categories': ['only_one']},
            {"unknown": True},
        )
        for values in invalid_settings:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_obsolete_candidates_setting_is_rejected(self) -> None:
        """Mention collection is intrinsic to classification.

        """

        self.assertFalse(hasattr(tool.ClassifySettings(), "candidates"))
        for value in ("mentions", "chunks"):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "unknown settings.*candidates"
            ):
                tool.parse_settings({"candidates": value}, "example")

    def test_category_validation(self) -> None:
        """Reject malformed categories and preserve valid label order.

        """

        self.assertEqual(
            tool.validated_categories(
                '{"categories": ["method", "result"]}'
            ),
            ("method", "result"),
        )
        self.assertEqual(tool.validated_categories("broken JSON"), ())
        self.assertEqual(
            tool.validated_categories('{"categories": ["only"]}'), ()
        )

    def test_label_validation(self) -> None:
        """Discard labels outside the batch or allowed categories.

        """

        reply = (
            '[{"id": 1, "category": "method", "reason": "yes"},'
            '{"id": 3, "category": "method"}]'
        )
        parsed = tool.parse_labels(reply, [1, 2], ["method", "result"])
        self.assertEqual(set(parsed), {1})
        self.assertEqual(parsed[1].category, "method")


if __name__ == "__main__":
    unittest.main()
