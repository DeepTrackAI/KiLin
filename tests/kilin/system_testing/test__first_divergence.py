"""Test first-difference diagnostics independently of model execution."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from types import SimpleNamespace
import unittest

from kilin.system_testing._first_divergence import (
    first_divergence, operation_divergence,
)
from kilin.system_testing._plugin_provenance import compare_plugins
from kilin.system_testing.timeline import TimelineOperation
from kilin.system_testing.traces import TraceEvent
from tests.kilin.system_testing._analysis_support import operation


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
                          "normalized_structured_prompt_equal": None,
                          "output_equal": True, "finish_reason_equal": True,
                          "conditional_category": None, **flags}}


def _plugin_event(scope, sequence, digest, name="example"):
    """Build recorded identities at each supported plugin boundary."""

    tool = None if digest is None else {
        "name": name, "origin": "user", "version": "1.0.0",
        "api_version": 1, "sha256": digest,
    }
    project_type = {
        "type_id": "example-type", "origin": "user",
        "version": "0.1.0", "schema_version": 1,
        "sha256": "a" * 64,
    }
    if scope == "open":
        stage = "gui.project.configuration.effective"
        data = {"profile": {"type_id": "example-type"},
                "tools": [{"name": name}], "plugins": {
                    "project_type": project_type, "tools": {name: tool},
                }}
    elif scope == "turn":
        stage = "turn.settings.snapshot"
        data = {"project_type_id": "example-type", "project_type_plugin": {
            **project_type, "sha256": digest,
        }}
    else:
        stage = "tool.run.started"
        data = {"name": name, "plugin": tool}
    return TraceEvent("trace.json", "/", {
        "sequence": sequence, "event_type": stage,
    }, data)


def _plugin_operation(*events):
    """Use the real historical observation decoder and alignment contract."""

    return TimelineOperation("ask", 1, 1000, "completed", {}, events)


class TestFirstDivergence(unittest.TestCase):
    """Check chronological attribution, uncertainty and propagation notes."""

    def test_prompt_precedes_later_output_in_unsorted_calls(self):
        row = operation(1, model_calls=[
            _call("answer", 20, 21, output_equal=False),
            _call("router", 10, 11, rendered_prompt_equal=False,
                  normalized_structured_prompt_equal=True),
        ])
        d = operation_divergence(row, _Operation([]), _Operation([]))
        self.assertEqual(d["first"]["category"], "model_prompt")
        self.assertEqual(d["first"]["original_sequence"], 10)
        self.assertEqual(d["first"]["replayed_sequence"], 110)
        self.assertEqual(d["first"]["detail"],
                         "normalized structured prompts equal")

    def test_context_precedes_model_and_unavailable_is_not_equal(self):
        stage = "history.selection.result"
        row = operation(1, context=[
            {"event_type": stage, "occurrence": 1, "identity_equal": False},
        ], model_calls=[_call("answer", 20, 21, rendered_prompt_equal=None)])
        d = operation_divergence(row, _Operation([(stage, 12)]),
                                 _Operation([(stage, 312)]))
        self.assertEqual(d["first"]["category"], "context")
        self.assertEqual(d["first"]["replayed_sequence"], 312)
        self.assertEqual(d["unavailable_observations"], 1)

    def test_changed_plugin_identity_precedes_later_model_prompt(self):
        for scope, stage, detail in (
            ("open", "gui.project.configuration.effective", "tool: example"),
            ("turn", "turn.settings.snapshot", "project_type: example-type"),
            ("execution", "tool.run.started", "tool: example"),
        ):
            with self.subTest(scope=scope):
                original = _plugin_operation(
                    _plugin_event(scope, 11, "a" * 64))
                replayed = _plugin_operation(
                    _plugin_event(scope, 311, "b" * 64))
                row = operation(
                    1, plugin_provenance=compare_plugins(original, replayed),
                    model_calls=[_call("answer", 20, 21,
                                       rendered_prompt_equal=False)])
                d = operation_divergence(row, original, replayed)
                self.assertEqual(d["first"], {
                    "category": "plugin_identity", "stage": stage,
                    "original_sequence": 11, "replayed_sequence": 311,
                    "detail": detail,
                })
                self.assertEqual(d["unavailable_observations"], 0)
                row["divergence"] = d
                self.assertEqual(first_divergence([row], "complete")[
                    "first"]["category"], "plugin_identity")

    def test_plugin_identity_uses_recorded_occurrence_sequences(self):
        # The comparison groups by name, and a preceding execution of the
        # same tool may be equal. Neither group order nor event ordinal is
        # sufficient to locate a changed identity.
        original = _plugin_operation(
            _plugin_event("execution", 10, "a" * 64, "z_tool"),
            _plugin_event("execution", 20, "a" * 64, "z_tool"),
            _plugin_event("execution", 30, "a" * 64, "a_tool"),
        )
        replayed = _plugin_operation(
            _plugin_event("execution", 100, "a" * 64, "z_tool"),
            _plugin_event("execution", 200, "b" * 64, "z_tool"),
            _plugin_event("execution", 300, "b" * 64, "a_tool"),
        )
        row = operation(
            1, plugin_provenance=compare_plugins(original, replayed))
        d = operation_divergence(row, original, replayed)
        self.assertEqual(d["first"]["detail"], "tool: z_tool")
        self.assertEqual(d["first"]["original_sequence"], 20)
        self.assertEqual(d["first"]["replayed_sequence"], 200)
        self.assertEqual(d["unlocalized"], [])

    def test_plugin_identity_preserves_unknown_and_one_sided_coverage(self):
        known = _plugin_operation(_plugin_event("execution", 11, "a" * 64))
        for status, other in (
            ("equal", _plugin_operation(
                _plugin_event("execution", 311, "a" * 64))),
            ("unknown", _plugin_operation(
                _plugin_event("execution", 311, None))),
            ("invalid", _plugin_operation(
                _plugin_event("execution", 311, "invalid"))),
            ("one_sided", _plugin_operation()),
        ):
            # Missing observations on either side cannot establish an
            # identity change, even if they indicate a different route.
            for original, replayed in ((known, other), (other, known)):
                with self.subTest(status=status, original=original.events):
                    pairs = compare_plugins(original, replayed)
                    self.assertEqual(pairs[0]["status"], status)
                    d = operation_divergence(
                        operation(1, plugin_provenance=pairs),
                        original, replayed)
                    self.assertIsNone(d["first"])
                    self.assertEqual(d["unlocalized"], [])
                    self.assertEqual(d["unavailable_observations"],
                                     int(status != "equal"))
                    summary = first_divergence([{
                        "original_sequence": 1, "divergence": d,
                    }], "complete")
                    self.assertEqual(summary["status"], "not_observed"
                                     if status == "equal" else "unavailable")

    def test_output_categories(self):
        for temperature in ("zero_temperature", "nonzero_temperature", None):
            with self.subTest(temperature=temperature):
                row = operation(1, model_calls=[_call(
                    "answer", 20, 21, output_equal=False,
                    conditional_category=temperature)])
                d = operation_divergence(row, _Operation([]), _Operation([]))
                expected = (f"{temperature}_output" if temperature else
                            "output_with_unverified_or_changed_inputs")
                self.assertEqual(d["first"]["category"], expected)
                self.assertEqual(d["first"]["original_sequence"], 21)

    def test_replay_only_call_is_not_assigned_original_sequence(self):
        call = _call("router", 10, 11)
        call["original"] = None
        d = operation_divergence(operation(1, model_calls=[call]),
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
            d = operation_divergence(operation(1, model_calls=[_call(
                "answer", 10 * i + 1, 10 * i + 2, output_equal=i == 0)]),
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
