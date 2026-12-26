"""Provide minimal reports, recordings and trace events without files.

Each constructor supplies independent data for metric and diagnostic tests
without reading or modifying recorded experimental results.

"""

from copy import deepcopy
from types import SimpleNamespace

from kilin.system_testing.traces import TraceEvent


def report():
    """Minimal complete report with independent event-count coverage."""
    side = {"valid": True, "event_count": 2, "event_counts": {"ask": 2},
            "saved_questions": [], "validation_warnings": [],
            "validation_issues": []}
    return {"alignment": {"status": "complete"}, "operations": [],
            "original": deepcopy(side), "replayed": deepcopy(side),
            "report_issues": [], "final_state": {}}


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
