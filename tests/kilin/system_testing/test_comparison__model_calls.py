"""Pair the model calls of a recorded command with those of its replay."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from hashlib import sha256
import unittest

from kilin.system_testing.comparison import _call_comparison
from kilin.system_testing.timeline import TimelineOperation
from tests.kilin.system_testing._analysis_support import _event

_IDENTITIES = ({"chat": "copy"}, {"turn": "again"})


def _command(*calls):
    """Record calls as stage, prompt and answer. None is not recorded."""
    events, sequence = [], 0
    for number, (stage, prompt, answer) in enumerate(calls):
        span = f"span {number}"
        steps = [("llm.call.input", {"call_id": str(number), "model_id": "m"},
                  "02_rendered_prompt", prompt)]
        if stage is not None:
            events.append(_event(sequence := sequence + 1,
                                 f"{stage}.started", {}))
            events[-1].metadata.update(span_id=span, started_elapsed_ms=1)
        if answer is not None:
            steps.append(("llm.call.output", {"call_id": str(number)},
                          "02_raw_generated_text", answer))
        for kind, details, name, text in steps:
            events.append(_event(
                sequence := sequence + 1, kind, details, exact={
                    "01_structured_messages": {"value": [
                        {"role": "user", "content": prompt}]},
                    name: {"value": text}}))
            events[-1].metadata["span_id"] = span
    return TimelineOperation("ask", 1, sequence, "completed", {},
                             tuple(events))


class TestModelCalls(unittest.TestCase):

    def _pairs(self, original, replayed):
        rows = _call_comparison(
            _command(*original), _command(*replayed), _IDENTITIES)
        return rows, [(row["stage"], row["occurrence"],
                       row["original"] is not None,
                       row["replayed"] is not None) for row in rows]

    def test_same_stage_and_order_belong_together(self):
        original = [("answer", "Why?", "Because."), ("route", "Which?", "A"),
                    ("route", "And then?", "B")]
        rows, pairs = self._pairs(original, original)
        self.assertEqual(pairs, [("answer.started", 1, True, True),
                                 ("route.started", 1, True, True),
                                 ("route.started", 2, True, True)])
        for row in rows:
            text = row["text"]
            self.assertTrue(text["prompt"]["exact_equal"])
            self.assertTrue(text["answer"]["exact_equal"])
            self.assertTrue(text["structured_raw_equal"])
            self.assertEqual(row["original"], row["replayed"])
        # The report has a hash of each text, and not the text.
        self.assertEqual(
            rows[0]["original"]["answer_sha256"],
            sha256(b"Because.").hexdigest())
        self.assertNotIn("Because.", str(rows))
        self.assertNotIn("Why?", str(rows))

    def test_changed_prompt_and_answer(self):
        rows, _ = self._pairs([("answer", "Why?", "Because")],
                              [("answer", "How?", "Because so")])
        text = rows[0]["text"]
        self.assertFalse(text["prompt"]["exact_equal"])
        self.assertFalse(text["structured_raw_equal"])
        self.assertFalse(text["answer"]["exact_equal"])
        self.assertAlmostEqual(text["answer"]["token_f1"], 2 / 3)

    def test_call_of_one_side_has_no_partner(self):
        rows, pairs = self._pairs(
            [("route", "Which?", "A"), ("answer", "Why?", None)],
            [("route", "Which?", "A"), ("route", "Again?", "B"),
             ("title", "Name?", "C")])
        self.assertEqual(pairs, [("answer.started", 1, True, False),
                                 ("route.started", 1, True, True),
                                 ("route.started", 2, False, True),
                                 ("title.started", 1, False, True)])
        for row in rows:
            if row["original"] is None or row["replayed"] is None:
                self.assertEqual(row["text"], {
                    "structured_raw_equal": None,
                    "structured_normalized_equal": None,
                    "prompt": None, "answer": None})
        # An answer that never came has no hash.
        self.assertIsNone(rows[0]["original"]["answer_sha256"])

    def test_call_outside_a_stage(self):
        _, pairs = self._pairs([(None, "Why?", "A")], [(None, "Why?", "A")])
        self.assertEqual(pairs, [("unscoped", 1, True, True)])


if __name__ == "__main__":
    unittest.main()
