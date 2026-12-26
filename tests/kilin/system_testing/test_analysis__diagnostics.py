"""Check that the views of a comparison count only what they can."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest

from kilin.system_testing.analysis import (
    batch_overview, event_inventory, question_explorer,
    _release_agreement_rows, _release_totals,
)
from tests.kilin.system_testing._analysis_support import report


class TestDiagnostics(unittest.TestCase):
    def test_independent_inventory_requires_valid_counts_and_totals(self):
        for counts, total in ((None, 2), ({"ask": True}, 1),
                              ({"ask": -1}, -1), ({"ask": 2.0}, 2),
                              ({1: 2}, 2), ({"ask": 2}, 1),
                              ({"ask": 2}, 2.0), ({"ask": 1}, True)):
            with self.subTest(counts=counts, total=total):
                data = report()
                data["replayed"].update(event_counts=counts,
                                        event_count=total)
                inventory = event_inventory(data)
                self.assertFalse(inventory["complete"])
                self.assertEqual(inventory["counts"]["original"], {"ask": 2})
                self.assertEqual(inventory["differences"], [])

    def test_current_aggregate_uses_counts_not_saved_snapshots(self):
        rows = [{"snapshot": status, "execution_status": execution,
                 "release_measurements": {"agreement": {
                     "metric": dict(equal=a, available=b, total=b)}}}
                for status, execution, a, b in (
                    ("current", "complete", 1, 2),
                    ("current", "complete", 8, 8),
                    ("saved", "saved snapshot", 40, 40))]
        rows.append({"snapshot": "current", "execution_status": "blocked",
                     "release_measurements": {}})
        self.assertEqual(_release_agreement_rows(rows), [
            ("metric", 9, 10, 10, "2/3")])
        totals = _release_totals(rows)
        self.assertEqual(totals["complete"], 2)
        self.assertEqual(totals["saved"], 1)
        self.assertEqual(totals["blocked"], 1)
        self.assertEqual(totals["fresh"], 0)
        html = batch_overview({}, runs=rows)
        self.assertIn("Current complete comparisons", html)
        self.assertIn("saved snapshots: 1", html)
        self.assertIn("2/3", html)

    def test_differences_include_incomplete_equal_answers(self):
        data = report()
        question = {"answer": {"exact_equal": True},
                    "original_turn_uuid": "a", "replayed_turn_uuid": "b"}
        op = {"original_sequence": 1, "question": question, "stages": [{
            "event_type": "tool", "original": {"count": 1},
            "replayed": {"count": 1}}]}
        data["operations"] = [op]
        self.assertIn("Showing 0 of 1", question_explorer(
            data, differences_only=True))
        question["tool_comparison"] = {"functional_equal": True,
                                      "outcomes": {"original": {
                                          "status": "incomplete"}}}
        self.assertIn("Showing 1 of 1", question_explorer(
            data, differences_only=True))
        question.pop("tool_comparison")
        question["evidence"] = {"citations": {"original_unresolved": [1]}}
        self.assertIn("Showing 1 of 1", question_explorer(
            data, differences_only=True))


if __name__ == "__main__":
    unittest.main()
