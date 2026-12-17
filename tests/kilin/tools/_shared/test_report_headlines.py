"""Exercise bounded headline generation without a live model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest
from unittest.mock import Mock

from kilin._model_completion import IncompleteModelResponse
from kilin.tools._shared.report_headlines import generate_headline


class TestReportHeadlines(unittest.TestCase):
    def _run(self, replies, repair_attempts=2, limit=10):
        ask = Mock(side_effect=replies)
        progress = Mock()
        headline, fixes = generate_headline(
            "System", "Original", limit, repair_attempts, ask, progress,
            max_tokens=128,
        )
        return headline, fixes, ask, progress

    def test_compliant_headline_needs_no_repair(self):
        headline, fixes, ask, progress = self._run([
            '<think>Working</think>\n# "Finding" [1].',
        ])
        self.assertEqual(headline, "Finding")
        self.assertEqual(fixes, [])
        ask.assert_called_once_with("System", "Original", 128)
        progress.assert_called_once_with("Writing the headline")

    def test_scientific_brackets_are_preserved(self):
        headline, fixes, ask, _ = self._run(
            ["[13C] NMR [2, 4-5]"], limit=30,
        )
        self.assertEqual(headline, "[13C] NMR")
        self.assertEqual(fixes, [])
        self.assertEqual(ask.call_count, 1)

    def test_each_repair_is_checked(self):
        headline, fixes, ask, progress = self._run([
            "A finding with a long title", "Still too long", "Finding",
        ])
        self.assertEqual(headline, "Finding")
        self.assertEqual(len(fixes), 2)
        self.assertEqual(ask.call_count, 3)
        self.assertEqual(progress.call_count, 3)
        for call, problem in zip(ask.call_args_list[1:], fixes):
            self.assertIn(problem, call.args[1])
            self.assertIn("never more than 10", call.args[1])
            self.assertEqual(call.args[2], 128)

    def test_exhausted_repairs_keep_shortest_usable_headline(self):
        headline, fixes, ask, _ = self._run([
            "A very long first title", "Still too long", "#",
        ])
        self.assertEqual(headline, "Still too long")
        self.assertEqual(len(fixes), 2)
        self.assertEqual(ask.call_count, 3)

    def test_zero_repairs(self):
        headline, fixes, ask, _ = self._run(
            ["Still too long"], repair_attempts=0,
        )
        self.assertEqual(headline, "Still too long")
        self.assertEqual(fixes, [])
        self.assertEqual(ask.call_count, 1)

    def test_empty_headline_is_repaired(self):
        headline, fixes, ask, _ = self._run(["#", "Finding"])
        self.assertEqual(headline, "Finding")
        self.assertEqual(fixes, ["The headline is empty."])
        self.assertIn("Original", ask.call_args.args[1])

    def test_no_usable_headline_is_an_incomplete_item(self):
        with self.assertRaises(IncompleteModelResponse) as error:
            self._run(["#", '""', "***"])
        self.assertEqual(error.exception.reason, "invalid_output")

    def test_typed_model_failure_is_not_a_usable_headline(self):
        error = IncompleteModelResponse(
            "Truncated", reason="token_limit", raw_text="Unsafe fragment"
        )
        with self.assertRaises(IncompleteModelResponse) as caught:
            self._run(["Still too long", error])
        self.assertIs(caught.exception, error)


if __name__ == "__main__":
    unittest.main()
