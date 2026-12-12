"""Provide minimal comparison reports and trace events for analysis tests.

Each constructor supplies independent data for metric and diagnostic tests
without reading or modifying recorded experimental results.

"""

from copy import deepcopy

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
