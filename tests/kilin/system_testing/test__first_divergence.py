"""Test first-difference diagnostics independently of model execution."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from types import SimpleNamespace
import unittest

from kilin.system_testing._first_divergence import (
    first_divergence, operation_divergence,
)


class _Operation:
    """Provide recorded event locations without a model or workspace."""

    def __init__(self, events):
        self.events = events

    def matching(self, event_type):
        """Return events of the requested type in recording order."""
        return [SimpleNamespace(sequence=seq)
                for name, seq in self.events if name == event_type]


def _call(stage, start, end, **flags):
    """Build a paired model observation with independent sequences."""
    return {"stage": stage, "occurrence": 1,
            "original": {"input_sequence": start, "output_sequence": end},
            "replayed": {"input_sequence": start + 100,
                         "output_sequence": end + 100},
            "inference": {"model_equal": True, "settings_equal": True,
                          "rendered_prompt_equal": True,
                          "input_token_count_equal": True,
                          "output_equal": True, "finish_reason_equal": True,
                          **flags}}


class TestFirstDivergence(unittest.TestCase):
    """Check chronological attribution, uncertainty and propagation notes."""

    def test_prompt_precedes_later_output_in_unsorted_calls(self):
        row = {"model_calls": [
            _call("answer", 20, 21, output_equal=False),
            _call("router", 10, 11, rendered_prompt_equal=False,
                  normalized_structured_prompt_equal=True),
        ]}
        d = operation_divergence(row, _Operation([]), _Operation([]))
        self.assertEqual(d["first"]["category"], "model_prompt")
        self.assertEqual(d["first"]["original_sequence"], 10)
        self.assertEqual(d["first"]["replayed_sequence"], 110)
        self.assertEqual(d["first"]["detail"],
                         "normalized structured prompts equal")

    def test_context_precedes_model_and_unavailable_is_not_equal(self):
        stage = "history.selection.result"
        row = {"context": [{"event_type": stage, "occurrence": 1,
                            "identity_equal": False}],
               "model_calls": [_call("answer", 20, 21,
                                     rendered_prompt_equal=None)]}
        d = operation_divergence(row, _Operation([(stage, 12)]),
                                 _Operation([(stage, 312)]))
        self.assertEqual(d["first"]["category"], "context")
        self.assertEqual(d["first"]["replayed_sequence"], 312)
        self.assertEqual(d["unavailable_observations"], 1)

    def test_output_categories(self):
        for temperature in ("zero_temperature", "nonzero_temperature", None):
            with self.subTest(temperature=temperature):
                row = {"model_calls": [_call(
                    "answer", 20, 21, output_equal=False,
                    conditional_category=temperature)]}
                d = operation_divergence(row, _Operation([]), _Operation([]))
                expected = (f"{temperature}_output" if temperature else
                            "output_with_unverified_or_changed_inputs")
                self.assertEqual(d["first"]["category"], expected)
                self.assertEqual(d["first"]["original_sequence"], 21)

    def test_replay_only_call_is_not_assigned_original_sequence(self):
        call = _call("router", 10, 11)
        call["original"] = None
        d = operation_divergence({"model_calls": [call]},
                                 _Operation([]), _Operation([]))
        self.assertIsNone(d["first"])
        self.assertEqual(len(d["unlocalized"]), 1)
        self.assertEqual(d["unlocalized"][0]["category"],
                         "unmatched_model_call")
        self.assertEqual(first_divergence([
            {"original_sequence": 1, "divergence": d}],
            "complete")["status"], "observed")

    def test_summary_preserves_alignment_and_later_question_numbers(self):
        rows = []
        for i in range(3):
            d = operation_divergence({"model_calls": [_call(
                "answer", 10 * i + 1, 10 * i + 2, output_equal=i == 0)]},
                _Operation([]), _Operation([]))
            rows.append({"original_sequence": 10 * i, "question": {},
                         "divergence": d})
        summary = first_divergence(rows, "partial")
        self.assertEqual(summary["alignment"], "partial")
        self.assertEqual(summary["first"]["question_number"], 2)
        self.assertEqual(summary["later_changed_questions"], [3])
        self.assertEqual(first_divergence([], "partial")["status"],
                         "unavailable")
        self.assertEqual(first_divergence(rows[:1], "complete")["status"],
                         "not_observed")


if __name__ == "__main__":
    unittest.main()
