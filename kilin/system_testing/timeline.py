"""Reconstruct explicit user operations from project-wide event order.

Key Features
------------
- Group creation, source batches, and question spans without guessing inputs.
- Keep intermediate diagnostics with the operation that caused them.
- Detect ambiguous or overlapping command boundaries.

Module Structure
----------------
- ``TimelineOperation`` describes one command and its recorded diagnostics.
- ``build_timeline`` groups supported command boundaries in allocation order.
- ``QUESTION_KINDS`` names the operations that save an answer.
- ``one`` finds the only event of a type.

Examples
--------
>>> from kilin.system_testing import Experiment
>>> # Experiment(workspace).timeline() returns ordered command records.

"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from pathlib import PurePath, PurePosixPath, PureWindowsPath

from .traces import PROJECT_TRACE, Recording, TraceEvent

__all__ = ["QUESTION_KINDS", "TimelineOperation", "build_timeline"]

# Both ask a question and save its answer as a new turn.
QUESTION_KINDS = ("ask", "regenerate")

_SPANS = {
    "gui.project.open": "open_project",
    "gui.question.request": "ask",
    "gui.answer.regenerate": "regenerate",
    "gui.conversation.create": "create_conversation",
    "gui.conversation.select": "select_conversation",
    "gui.conversation.rename": "rename_conversation",
    "gui.conversation.delete": "delete_conversation",
    "gui.conversation.reset": "reset_conversation",
    "gui.conversation.feedback": "feedback",
    "gui.conversation.memory_exclusion": "memory_exclusion",
    "gui.conversation.remembered": "remembered",
    "gui.conversation.memory.sync": "sync_memory",
    "project.source_cards.regenerate": "regenerate_source_cards",
}


@dataclass(frozen=True, slots=True)
class TimelineOperation:
    """A recorded command with its request, outcome, and diagnostic context.

    Attributes
    ----------
    kind: str
        Stable operation name, independent of GUI event display labels.
    start_sequence: int
        First event allocated for this operation.
    end_sequence: int
        Last event at the operation's recorded boundary.
    status: str
        Completed, failed, incomplete, or committed_with_error. The last
        status preserves a saved core turn despite a failed outer request.
    request: dict
        Recorded input, including provenance for creation and questions.
    events: tuple[TraceEvent, ...]
        All diagnostic events within the operation's sequence interval.
        Intermediate model and indexing events are not separate commands.

    """

    kind: str
    start_sequence: int
    end_sequence: int
    status: str
    request: dict
    events: tuple[TraceEvent, ...]

    def matching(self, *event_types: str) -> tuple[TraceEvent, ...]:
        """Return recorded events of the requested types in original order.

        Parameters
        ----------
        *event_types: str
            Exact original event types to select.

        Returns
        -------
        tuple[TraceEvent, ...]
            Matching diagnostics, including results and interaction records.

        """
        return tuple(e for e in self.events if e.event_type in event_types)


def one(events: tuple[TraceEvent, ...] | list[TraceEvent],
        *types: str) -> TraceEvent:
    """Require exactly one matching event rather than selecting arbitrarily.

    Parameters
    ----------
    events: tuple[TraceEvent, ...] | list[TraceEvent]
        Candidate events in an operation or recording.
    *types: str
        Alternative exact event types.

    Returns
    -------
    TraceEvent
        The sole matching event.

    Raises
    ------
    ValueError
        If there is none, or more than one.

    """
    found = [event for event in events if event.event_type in types]
    if len(found) != 1:
        raise ValueError(f"Expected one of {types}, found {len(found)}.")
    return found[0]


def _batch_end(recording: Recording, start: TraceEvent,
               ends: dict[str, list[TraceEvent]]) -> TraceEvent | None:
    """Find a terminal source event by its recorded batch ID.

    Parameters
    ----------
    recording: Recording
        Issue collector.
    start: TraceEvent
        Batch start.
    ends: dict[str, list[TraceEvent]]
        Candidate terminal events by event type.

    Returns
    -------
    TraceEvent | None
        Unambiguous matching terminal, if recorded.

    """
    batch = start.details.get("batch_id")
    found = [e for e in ends.get(start.event_type[:-8] + ".completed", [])
             if e.details.get("batch_id") == batch]
    if (not isinstance(batch, str) or not batch or len(found) != 1
            or found[0].sequence <= start.sequence):
        recording.issue("batch.incomplete", "Missing or ambiguous batch end.",
                        start.path, start.sequence)
        return None
    return found[0]


def _historical_directory(value: object) -> PurePath:
    """Interpret a recorded absolute directory without touching the disk.

    Parameters
    ----------
    value: object
        Recorded directory on the original operating system.

    Returns
    -------
    pathlib.PurePath
        Absolute, lexical path in its recorded platform's path syntax.

    Raises
    ------
    ValueError
        If this is no absolute path of a folder.

    """
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("Missing historical project directory.")
    windows = PureWindowsPath(value)
    path = windows if windows.drive else PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError("Invalid historical project directory.")
    return path


def _opening_directory(op: TimelineOperation) -> PurePath:
    """Read the absolute project identity from an opening's configuration.

    Parameters
    ----------
    op: TimelineOperation
        Project creation or reopening command.

    Returns
    -------
    pathlib.PurePath
        Historical directory, independent of the inspection machine.

    Raises
    ------
    ValueError
        If the configuration or its path is missing.

    """
    config = one(op.events, "gui.project.configuration.effective").details
    return _historical_directory(config["behavior"]["project"])


def _relocations(recording: Recording,
                 operations: list[TimelineOperation]) -> None:
    """Normalize proven folder moves into explicit close/open operations.

    Parameters
    ----------
    recording: Recording
        Snapshot receiving any ambiguous relocation issues.
    operations: list[TimelineOperation]
        Sorted candidate operations, updated in place with replay inputs.

    Notes
    -----
    Require a matching request and completion for every internal reopen.
    Corroborate their paths and conversation identity with independent
    opening configurations, trace paths and close/open boundaries.
    Persistent settings and source manifests are checked separately by
    validation. Historical paths are never opened.

    """
    events = recording.events
    markers = [e for e in events if e.event_type in (
        "gui.project.rename.requested", "gui.project.rename.completed")]
    trace_starts = [e for e in events if e.event_type ==
                    "conversation.trace.started"]
    consumed = set()
    identities = set()
    previous_open = None
    for i, op in enumerate(operations):
        if op.kind not in ("create_project", "open_project"):
            continue
        if op.request.get("reason") != "internal_reopen":
            previous_open = op
            continue
        try:
            if (previous_open is None or i < 2 or op.status != "completed"
                    or operations[i - 1].kind != "close_project"):
                raise ValueError("Internal reopen lacks a completed close.")
            close = operations[i - 1]
            active = op.request["conversation_id"]
            if not active or close.request.get("conversation_id") != active:
                raise ValueError("Relocation changed active conversation.")
            source = _opening_directory(previous_open)
            destination = _opening_directory(op)
            if (type(source) is not type(destination) or source == destination
                    or source.parent != destination.parent):
                raise ValueError("Internal reopen is not a sibling rename.")
            gap = [e for e in events if close.end_sequence < e.sequence <
                   op.start_sequence]
            if any(e.event_type not in ("trace.closed", "trace.started",
                                        "conversation.trace.started",
                                        "runtime.output") for e in gap):
                raise ValueError("Unexpected operation during relocation.")
            old_trace = next((e for e in reversed(trace_starts)
                              if e.sequence < close.start_sequence), None)
            new_trace = one(gap, "conversation.trace.started")
            for trace, directory in ((old_trace, source),
                                     (new_trace, destination)):
                if (trace is None or _historical_directory(trace.details.get(
                        "project_directory")) != directory or
                        trace.details["conversation"]["conversation_id"] !=
                        active):
                    raise ValueError("Relocation trace identity differs.")
            starts = [e for e in gap if e.event_type == "trace.started"
                      and e.details.get("scope") == "project"]
            if (len(starts) != 1 or _historical_directory(
                    starts[0].details.get("output_path")) !=
                    destination / PROJECT_TRACE):
                raise ValueError("Relocation project trace path differs.")
            lower = operations[i - 2].end_sequence
            upper = (operations[i + 1].start_sequence
                     if i + 1 < len(operations) else float("inf"))
            # A following consecutive rename may already have requested
            # its move before its close event. Match each marker by both
            # type and its own boundary, not the entire intervening window.
            relevant = [e for e in markers if e.sequence not in consumed
                        and ((e.event_type == "gui.project.rename.requested"
                              and lower < e.sequence < close.start_sequence)
                             or (e.event_type ==
                                 "gui.project.rename.completed"
                                 and op.end_sequence < e.sequence < upper))]
            request = one(relevant, "gui.project.rename.requested")
            result = one(relevant, "gui.project.rename.completed")
            identity = request.details.get("rename_id")
            if (not isinstance(identity, str) or not identity or
                    identity in identities or
                    request.path != PROJECT_TRACE or
                    result.path != PROJECT_TRACE or
                    not lower < request.sequence < close.start_sequence <
                    op.start_sequence <= op.end_sequence <
                    result.sequence < upper or
                    request.details != result.details or
                    request.details.get("conversation_id") != active or
                    _historical_directory(request.details.get(
                        "source_directory")) != source or
                    _historical_directory(request.details.get(
                        "destination_directory")) != destination):
                raise ValueError("Uncorrelated project rename markers.")
            consumed.update((request.sequence, result.sequence))
            identities.add(identity)
            relocation = {"source_directory": str(source),
                          "destination_directory": str(destination),
                          "provenance": "recorded", "rename_id": identity}
            operations[i] = replace(op, request={
                **op.request, "requested_conversation_id": active,
                "relocation": relocation,
            })
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            recording.issue("relocation.history", str(error),
                            sequence=op.start_sequence)
        previous_open = op
    for marker in markers:
        if marker.sequence not in consumed:
            recording.issue("relocation.history", "Unmatched rename marker.",
                            marker.path, marker.sequence)


def build_timeline(recording: Recording) -> tuple[TimelineOperation, ...]:
    """Build supported command intervals from explicit recorded boundaries.

    Parameters
    ----------
    recording: Recording
        Ordered decoded events; receives grouping issues.

    Returns
    -------
    tuple[TimelineOperation, ...]
        Candidate chronological commands. A validator must check the recording
        and these intervals before exposing them for replay.

    Notes
    -----
    Initial import and first open constitute one creation command. Additional
    source imports and sync batches inside an add command belong to that add.
    A standalone synchronization ends after the GUI index refresh. Only
    explicit recorded command boundaries establish replay operations;
    arbitrary diagnostic events or direct core calls do not.

    """
    events = recording.events
    sequences = [event.sequence for event in events]
    by_type: dict[str, list[TraceEvent]] = {}
    terminals: dict[tuple[str, str], list[TraceEvent]] = {}
    for event in events:
        by_type.setdefault(event.event_type, []).append(event)
        if event.span_id:
            terminals.setdefault((event.span_id, event.event_type), []).append(
                event
            )
    operations = []

    def add(kind: str, start: TraceEvent, end: TraceEvent | None,
            request: dict, status: str = "completed") -> None:
        """Retain the sequence interval and all its recorded diagnostics.

        Parameters
        ----------
        kind: str
            Command kind.
        start: TraceEvent
            Opening boundary.
        end: TraceEvent | None
            Closing boundary, if present.
        request: dict
            Original command data.
        status: str, optional
            Recorded outcome. Defaults to ``"completed"``.

        """
        last = end.sequence if end is not None else start.sequence
        subset = tuple(events[bisect_left(sequences, start.sequence):
                              bisect_right(sequences, last)])
        if end is None:
            status = "incomplete"
        elif end.event_type.endswith(".failed"):
            status = "failed"
            if kind in QUESTION_KINDS and any(
                e.event_type == "state.checkpoint.committed" for e in subset
            ):
                status = "committed_with_error"
        operations.append(TimelineOperation(
            kind, start.sequence, last, status, request, subset
        ))
        if status != "completed":
            recording.issue("command." + status,
                            f"{kind}: {status.replace('_', ' ')}.",
                            start.path, start.sequence)

    create_batches = [e for e in by_type.get("workspace.prepare.started", [])
                      if e.details.get("operation") == "create"]
    markers = by_type.get("gui.project.creation.settings", [])
    for prefix, kind in _SPANS.items():
        for start in by_type.get(prefix + ".started", []):
            ends = [e for suffix in (".completed", ".failed")
                    for e in terminals.get(
                        (start.span_id, prefix + suffix), [])
                    if e.path == start.path and e.sequence > start.sequence]
            end = ends[0] if len(ends) == 1 else None
            if (kind in QUESTION_KINDS) == (start.path == PROJECT_TRACE):
                recording.issue("command.scope", "Command in wrong trace.",
                                start.path, start.sequence)
            if kind == "open_project":
                reason = start.details.get("reason")
                if reason == "create":
                    if len(create_batches) != 1 or len(markers) != 1:
                        recording.issue("creation.missing",
                                        "Ambiguous project creation.",
                                        start.path, start.sequence)
                        add("create_project", start, end, start.details)
                        continue
                    batch, marker = create_batches[0], markers[0]
                    completed = _batch_end(recording, batch, by_type)
                    if (completed is None or not batch.sequence <
                            completed.sequence < marker.sequence <
                            start.sequence):
                        recording.issue("creation.order",
                                        "Invalid creation event order.",
                                        start.path, start.sequence)
                    add("create_project", batch, end, {
                        "source_batch": batch.details,
                        "settings": marker.details,
                        "open": start.details,
                    })
                    continue
                if reason not in ("resume", "internal_reopen"):
                    recording.issue("command.unsupported",
                                    "Unknown project opening reason.",
                                    start.path, start.sequence)
            add(kind, start, end, start.details)

    # The add command has explicit request/completion diagnostics but no span.
    pending = None
    add_events = [e for e in events if e.event_type in (
        "gui.sources.add.requested", "gui.sources.add.completed",
        "gui.sources.add.failed")]
    for event in add_events:
        if event.event_type.endswith(".requested"):
            if pending is not None:
                add("add_sources", pending, None, pending.details)
            pending = event
        elif pending is None:
            recording.issue("command.orphan", "Source addition has no "
                            "request.",
                            event.path, event.sequence)
        else:
            add("add_sources", pending, event, pending.details)
            pending = None
    if pending is not None:
        add("add_sources", pending, None, pending.details)

    # Semantic requests and outcomes are correlated by command identity,
    # not by client request IDs (which can be reused by another editor).
    prefix = "gui.source_organization."
    semantic = {}
    for event in events:
        if not event.event_type.startswith(prefix):
            continue
        if event.event_type == prefix + "observed":
            continue
        suffix = event.event_type.removeprefix(prefix).split(".")
        identifier = event.details.get("command_id")
        if (len(suffix) != 2 or suffix[0] not in (
                "inspect", "preview", "apply", "initialize", "reconcile")
                or suffix[1] not in ("requested", "completed", "failed")
                or event.path != PROJECT_TRACE
                or not isinstance(identifier, str) or not identifier):
            recording.issue("command.scope", "Invalid semantic command.",
                            event.path, event.sequence)
            continue
        semantic.setdefault(identifier, []).append(event)
    for group in semantic.values():
        start = group[0]
        if (len(group) != 2 or not start.event_type.endswith(".requested")
                or group[1].event_type.rsplit(".", 1)[0] !=
                start.event_type.rsplit(".", 1)[0]
                or not group[1].event_type.endswith((".completed", ".failed"))
                or start.metadata["trace_id"] != group[1].metadata["trace_id"]
                or not isinstance(start.details.get("request"), dict)):
            recording.issue("command.coverage", "Unpaired semantic command.",
                            start.path, start.sequence)
            continue
        add("source_organization", start, group[1], start.details["request"])

    for start in by_type.get("workspace.sync.started", []):
        end = _batch_end(recording, start, by_type)
        if any(op.kind == "add_sources" and op.start_sequence < start.sequence
               <= op.end_sequence for op in operations):
            continue
        # A subsequent refresh must follow this batch without crossing any
        # other explicit command or source batch. Never borrow a later refresh.
        next_bound = min((op.start_sequence for op in operations
                          if op.start_sequence > start.sequence),
                         default=float("inf"))
        next_bound = min(next_bound, min((e.sequence for e in events
                         if e.sequence > start.sequence and e.event_type in (
                             "workspace.prepare.started",
                             "workspace.sync.started", "gui.project.closed")),
                         default=float("inf")))
        refreshes = [e for e in by_type.get("gui.sources.refreshed", [])
                     if end is not None and end.sequence < e.sequence
                     < next_bound]
        terminal = refreshes[0] if len(refreshes) == 1 else None
        if terminal is not None:
            opened = [e for e in by_type.get(prefix + "observed", [])
                      if terminal.sequence < e.sequence < next_bound
                      and e.details.get("reason") == "opened"]
            if len(opened) == 1:
                terminal = opened[0]
        add("sync_sources", start, terminal, start.details)
    # The core settings writer emits one event only after a changed sparse
    # record has been saved atomically. An unchanged save has no effect and
    # is not a replay operation. Never use its historical absolute path as
    # an input to the replay writer.
    for event in by_type.get("project.llm_settings.changed", []):
        if event.path != PROJECT_TRACE:
            recording.issue("command.scope", "LLM save in wrong trace.",
                            event.path, event.sequence)
        add("save_llm_settings", event, event, {
            key: event.details.get(key) for key in (
                "model_id", "backend", "mode", "before", "after",
            )
        })
    for event in by_type.get("gui.project.closed", []):
        add("close_project", event, event, event.details)

    operations.sort(key=lambda op: op.start_sequence)
    _relocations(recording, operations)
    previous = None
    for op in operations:
        if previous is not None and op.start_sequence <= previous.end_sequence:
            recording.issue("command.overlap", "Overlapping user commands.",
                            sequence=op.start_sequence)
        if previous is None or op.end_sequence > previous.end_sequence:
            previous = op
    # Known producer events must belong to reconstructed commands.
    boundaries = {
        "workspace.prepare.started": ("create_project", "add_sources"),
        "workspace.prepare.completed": ("create_project", "add_sources"),
        "workspace.source.copied": ("create_project", "add_sources"),
        "workspace.sync.started": ("add_sources", "sync_sources"),
        "workspace.sync.completed": ("add_sources", "sync_sources"),
        "workspace.sync.file": ("add_sources", "sync_sources"),
        "workspace.sync.detached": ("add_sources", "sync_sources"),
        "gui.sources.refreshed": ("add_sources", "sync_sources"),
        "gui.project.creation.settings": ("create_project",),
        "gui.project.open.started": ("create_project", "open_project"),
        "gui.conversation.catalog.opened": ("create_project", "open_project"),
        "turn.started": QUESTION_KINDS,
        "state.checkpoint.committed": QUESTION_KINDS,
        "gui.question.saved": QUESTION_KINDS,
        "project.llm_settings.changed": ("save_llm_settings",),
        "generation.incomplete": QUESTION_KINDS,
        "turn.regeneration.started": ("regenerate",),
        "turn.regeneration.completed": ("regenerate",),
    }
    # Some GUI failures precede the core span, or occur during notification
    # after it. They still make the reference unsuitable for exact replay.
    failures = {
        "gui.question.failed", "gui.answer.cancelled",
        "turn.regeneration.refused", "turn.regeneration.marks_failed",
        "gui.project.prepare.failed", "gui.project.resume.failed",
        "gui.project.rename.failed", "gui.indexing.change.failed",
        "gui.sources.sync.failed", "gui.source_cards.regenerate.failed",
        "gui.conversation_create.failed", "gui.conversation_select.failed",
        "gui.conversation_rename.failed", "gui.conversation_delete.failed",
        "gui.conversation_reset.failed", "gui.command.failed",
    }
    cursor = 0
    for event in events:
        while (cursor < len(operations) and operations[cursor].end_sequence
               < event.sequence):
            cursor += 1
        op = (operations[cursor] if cursor < len(operations) and
              operations[cursor].start_sequence <= event.sequence else None)
        allowed = boundaries.get(event.event_type)
        if allowed is not None and (op is None or op.kind not in allowed):
            recording.issue("command.orphan", f"Orphan {event.event_type}.",
                            event.path, event.sequence)
        if event.event_type.startswith(("tool.choice.", "tool.plan.",
                                        "routing.choice.")) and (
                op is None or op.kind not in QUESTION_KINDS):
            recording.issue("command.orphan", "Interaction outside question.",
                            event.path, event.sequence)
        if event.event_type in failures:
            recording.issue("command.failed", f"{event.event_type}.",
                            event.path, event.sequence)
    return tuple(operations)
