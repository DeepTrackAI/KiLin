"""Provide minimal reports, recordings and trace events without files.

Each constructor supplies independent data for metric and diagnostic tests
without reading or modifying recorded experimental results. A report, an
operation and a question have every part that a comparison writes, so a test
names only the parts it is about.

"""

from types import SimpleNamespace

from kilin.system_testing._comparison_diagnostics import tool_comparison
from kilin.system_testing._comparison_metrics import (
    inference_comparison, overlap, performance_summary, text_metrics,
)
from kilin.system_testing._first_divergence import first_divergence
from kilin.system_testing.comparison import (
    COMPARISON_FORMAT_VERSION, _aggregate,
)
from kilin.system_testing.traces import TraceEvent

SIDES = ("original", "replayed")


def report(*operations):
    """Complete report of these operations, with two events on each side."""
    count = len(operations)
    return {
        "format_version": COMPARISON_FORMAT_VERSION,
        **{side: {
            "path": side, "valid": True, "event_count": 2,
            "validation_issues": [], "validation_warnings": [],
            "operations": [], "operation_counts": {}, "environments": [],
            "models": [], "plugin_provenance": [], "source_organization": [],
            "outside_commands": {"event_counts": {}, "generated_titles": []},
            "traced_chat_usage": {}, "event_counts": {"ask": 2},
            "saved_questions": [], "conversations": [], "turn_count": 0,
            "usage": {}, "feedback": {}, "configuration": [],
        } for side in SIDES},
        "alignment": {"status": "complete", "reason": None,
                      "matched_operations": count, "original_unmatched": [],
                      "replayed_unmatched": [], "conversation_ids": {},
                      "turn_uuids": {}},
        "summary": _aggregate(operations), "operations": list(operations),
        "first_divergence": first_divergence(list(operations), "complete"),
        "final_state": {"conversations": [], "feedback": []},
        "embedding_evaluation": {"model_id": None, "status": "disabled",
                                 "backend_preference": "auto",
                                 "requested_revision": None, "error": None},
        "files": {}, "inspection": None,
        "performance": {side: performance_summary(()) for side in SIDES},
        "reference_publication": {"status": "unavailable"},
        "replay_execution": {"status": "unavailable"},
        "expected_event_differences": [], "report_issues": [],
    }


def operation(sequence, **parts):
    """Matched command without a difference, except for these parts."""
    return {
        "kind": "ask", "original_sequence": sequence,
        "replayed_sequence": sequence,
        "duration": {side: {"ms": None} for side in SIDES},
        "settings_differences": [], "plugin_provenance": [],
        "source_organization": [],
        "source_manifests": {side: [] for side in SIDES}, "stages": [],
        "observations": {side: {} for side in SIDES}, "rankings": [],
        "issues": [], "context": [], "model_calls": [],
        "divergence": {"first": None, "unlocalized": [],
                       "unavailable_observations": 0}, **parts,
    }


def stage(kind, original, replayed):
    """Counted events of one kind in a matched command."""
    return {"component": "test", "event_type": kind, **{side: {
        "count": count, "duration_ms": [None] * count,
        "total_duration_ms": None, "statuses": {"ok": count} if count else {},
    } for side, count in zip(SIDES, (original, replayed))}}


def model_call(**inference):
    """Matched model call, with these answers to whether both sides agree."""
    return {"stage": "answer", "occurrence": 1,
            **{side: {"input_sequence": 1, "output_sequence": 2}
               for side in SIDES}, "text": {},
            "inference": {**inference_comparison(None, None, {}),
                          **inference}}


def evidence(*, original_unresolved=(), replayed_unresolved=()):
    """Compared evidence without passages, with these unknown citations."""
    passages = {"original": [], "replayed": [], "overlap": overlap([], [])}
    return {**passages, "citations": {
        **passages, "original_unresolved": list(original_unresolved),
        "replayed_unresolved": list(replayed_unresolved)}}


def question(**parts):
    """Matched question with the same answer, except for these parts."""
    empty = {side: None for side in SIDES}
    data = {
        "question": "A question", "original_turn_uuid": "a",
        "replayed_turn_uuid": "b", "original_trace": "original.json",
        "replayed_trace": "replayed.json",
        "answer": {"original": "Same", "replayed": "Same",
                   **text_metrics("Same", "Same"),
                   "embedding": {"cosine": None, "reason": "disabled"}},
        "evidence": None, "issues": [], "intent": empty,
        "retrieval_mode": empty, "tool": empty, "completion": empty,
        "finish_reason": empty, "seed": empty,
        "remembered": {**empty, "equal": True},
        "usage": {side: {"input_tokens": None, "output_tokens": None}
                  for side in SIDES},
        "interactions": {side: [] for side in SIDES}, **parts,
    }
    data["tool_comparison"] = tool_comparison(
        data["tool"], data["completion"],
        executions={side: int(data["tool"][side] is not None)
                    for side in SIDES},
        finish_reasons=data["finish_reason"])
    return data


def _event(sequence, kind, details, *, exact=None, duration=None):
    """Construct an in-memory trace event with explicit allocation order."""

    metadata = {"event_type": kind, "sequence": sequence, "trace_id": "run",
                "component": "test", "status": "ok"}
    if duration is not None:
        metadata["duration_ms"] = duration
    return TraceEvent("trace.json", str(sequence), metadata, details,
                      exact or {})


def recording(workspace, kinds, *, valid=True):
    """Construct a minimal validated-report double for policy tests."""
    ops, events = [], []
    for i, kind in enumerate(kinds, 1):
        request = {"reason": "resume"} if kind == "open_project" else {}
        ops.append(SimpleNamespace(kind=kind, request=request,
                                   status="completed", start_sequence=i,
                                   end_sequence=i))
        events.append(SimpleNamespace(sequence=i, event_type=kind,
                                      path="project.json", metadata={},
                                      details={}, exact_content=None))

    def check():
        if not valid:
            raise ValueError("Invalid recording")

    return SimpleNamespace(workspace=workspace.resolve(), valid=valid,
                           event_count=len(events), events=events,
                           operations=ops, raise_for_errors=check)
