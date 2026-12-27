"""Record structured execution events and resumable conversation state.

``TraceLogger`` collects events and writes a grouped JSON representation using
replacement of a temporary file. Span contexts link start, completion, and
failure events. ``NullTraceLogger`` accepts the same calling pattern without
writing, while ``TraceTextStream`` converts diagnostic output into events.

Enabled tracing records diagnostic content and token identifiers whenever
they are available. Embedding-vector capture has a separate opt-in flag.
This is not a sanitization boundary: conversation resume state, exceptions,
and diagnostic text can contain questions, answers, source excerpts, paths,
and other sensitive information.
Artifacts returned by this implementation are inline JSON records rather than
separately stored artifact files.

Event writes are serialized within one logger. Conversation traces retain
an exclusive companion-file lock. Project traces and the shared numbering
counter take short write leases instead. Project diagnostics accumulate
without dropping events between publication checkpoints, and conversation
events do while a question is answered. These locks are not a multi-file
transaction or protection against nonparticipating programs.
I/O failure handling applies to event writes according to the configuration.
Direct conversation-state updates propagate write failures and restore their
previous in-memory state, preventing later events from committing an aborted
checkpoint.

Reopening an exact output path preserves previously saved readable turns and
conversation-level operations. New records start above the highest saved
number, also if the saved numbers have gaps. Numbering is fixed for the
lifetime of each logger, so rewriting its accumulated events does not append
duplicate records. Turn identifiers group events within a logger run; reusing
an identifier in a later run creates a separate readable turn rather than
modifying a saved one. Event sequence numbers are shared across managed project
traces and remain local to a run for standalone loggers.

Key Features
------------

- **Canonical trace vocabulary**

    Provide canonical identifiers for failure policies and shared event types
    interpreted across KíLín components.

- **Structured spans**

    Associate events, timings, parent spans, and conversation-turn identifiers.

- **Grouped JSON output**

    Present lifecycle, preparation, conversation, and progress operations using
    the shared internal conversation-format contract.

- **Sequential trace reuse**

    Retain saved turns and conversation operations when reopening a file, with
    stable numbering for subsequent writes by the new logger.

- **Optional artifacts**

    Carry inline content and vectors when callers request them.

- **Ownership control**

    Distinguish caller-supplied sinks from loggers created by the factory and
    release the file lease only when the owning logger is closed.

Module Structure
----------------

- ``FAILURE_POLICY_*`` constants and ``FailurePolicy``

    Canonical identifiers controlling trace-write failure handling.

- ``TRACE_EVENT_*`` constants

    Canonical event identifiers interpreted across KíLín components.

- ``TRACE_FORMAT_VERSION``

    Generation of the trace format, declared in ``kilin._trace_project``.

- ``NullTraceLogger``

    No-op trace used when structured tracing is disabled.

- ``TraceConfig``

    Settings for one KíLín execution trace.

- ``TraceLogger``

    Collect ordered events and write grouped conversation or project traces.

- ``TraceSink``

    Type alias for a concrete or null trace logger.

- ``TraceTextStream``

    Turn ordinary backend text output into timestamped trace events.

- ``create_trace_logger``

    Return a trace and whether the caller owns its lifetime.

- ``trace_text_preview``

    Return three opening and three closing words for trace inspection.

Examples
--------
>>> import kilin
>>> logger = kilin.TraceLogger(
...     kilin.TraceConfig(enabled=True),
...     default_directory="/path/to/local/traces",
... )
>>> try:
...     with logger.span("example.operation", component="example"):
...         logger.emit("example.ready", component="example")
... finally:
...     logger.close()

Protect trace directories as potentially sensitive project data.

"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import re
import sys
from threading import RLock
from time import perf_counter
import traceback
from typing import Final, Literal, TypeAlias
from uuid import uuid4
import warnings

from kilin.atomic_writes import atomic_write_text
from kilin._trace_json import JSONText, trace_json_dumps
from kilin._trace_configuration import CONFIGURATION_EVENT
from kilin._trace_snapshots import (
    SEMANTIC_SNAPSHOT_WRITERS, SOURCE_SNAPSHOT_FIELDS,
)
from kilin._trace_project import (
    TRACE_FORMAT_VERSION,
    ProjectTracePublisher,
    ProjectTraceSequence,
    compact_project_configuration,
    compact_project_semantic_snapshot,
    compact_project_source_snapshot,
    project_trace_directory,
    project_trace_publication,
    write_project_trace,
)
from kilin.conversation_ownership import ConversationFileLock
from kilin.conversation_format import (
    CONVERSATION_RESUME_STATE_KEY,
    CONVERSATION_SESSION_CATEGORY,
    CONVERSATION_SESSION_KEY,
    CONVERSATION_SESSION_TITLE,
    conversation_state,
    new_conversation_session,
    read_conversation_json,
    validate_conversation_state,
)

__all__ = [
    "FAILURE_POLICY_CHOICES",
    "FAILURE_POLICY_RAISE",
    "FAILURE_POLICY_WARN",
    "FailurePolicy",
    "TRACE_FORMAT_VERSION",
    "TRACE_EVENT_ANSWER_ACTIVITY",
    "TRACE_EVENT_EMBEDDING_TOKENS_PREPARED",
    "TRACE_EVENT_LLM_CALL_INPUT",
    "TRACE_EVENT_LLM_CALL_OUTPUT",
    "TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS",
    "TRACE_EVENT_PROGRESS_UPDATED",
    "NullTraceLogger",
    "TraceConfig",
    "TraceLogger",
    "TraceSink",
    "TraceTextStream",
    "create_trace_logger",
    "trace_text_preview",
]

FailurePolicy: TypeAlias = Literal["warn", "raise"]

FAILURE_POLICY_WARN: Final[FailurePolicy] = "warn"
FAILURE_POLICY_RAISE: Final[FailurePolicy] = "raise"
FAILURE_POLICY_CHOICES: Final[tuple[FailurePolicy, ...]] = (
    FAILURE_POLICY_WARN,
    FAILURE_POLICY_RAISE,
)

TRACE_EVENT_ANSWER_ACTIVITY: Final[str] = "answer.activity"
TRACE_EVENT_EMBEDDING_TOKENS_PREPARED: Final[str] = (
    "embedding.tokens.prepared"
)
TRACE_EVENT_LLM_CALL_INPUT: Final[str] = "llm.call.input"
TRACE_EVENT_LLM_CALL_OUTPUT: Final[str] = "llm.call.output"
TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS: Final[str] = "llm.call.output.tokens"
TRACE_EVENT_PROGRESS_UPDATED: Final[str] = "progress.updated"

# Seconds between rewrites of progress and answer-activity events, outside of
# a question.
_READABLE_INTERVAL: Final[float] = 0.5
# Rewriting a conversation takes longer the longer it is, and a question
# records about fifty events. While one is answered, ordinary events therefore
# wait up to this many seconds. Its first event, these checkpoints, failures,
# and saved state are written at once: if the process ends in a model, the file
# has the question and what the model was given.
_QUESTION_REWRITE_INTERVAL: Final[float] = 2.0
_QUESTION_CHECKPOINTS: Final[frozenset[str]] = frozenset({
    "llm.call.started",
    "model.chat.load.started",
    "model.embedding.load.started",
    "trace.closed",
})
# Rewriting the shared project trace takes longer as its history grows.
# Ordinary events trigger publication only when the interval since the last
# successful publication has elapsed. Checkpoints, failures, GUI events and
# explicit flushes bypass this interval; there is no timer.
_PROJECT_REWRITE_INTERVAL: Final[float] = 2.0
_PROJECT_CHECKPOINTS: Final[frozenset[str]] = frozenset({
    "trace.started",
    "trace.closed",
    "session.ready",
    "session.closed",
    "indexing.completed",
    "workspace.prepare.completed",
    "workspace.sync.completed",
    "project.source_cards.regenerate.completed",
    "project.llm_settings.changed",
})

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_EXACT_CONTENT_SECTIONS = {
    "chunks_artifact": (
        "01_retrieved_chunks",
        "Retrieved chunk previews supplied as evidence",
    ),
    "messages_artifact": (
        "01_structured_messages",
        "Structured messages before the tokenizer applies its chat template",
    ),
    "rendered_prompt_artifact": (
        "02_rendered_prompt",
        "Model-specific prompt produced by the tokenizer chat template",
    ),
    "input_token_ids_artifact": (
        "03_input_token_ids",
        "Integer token IDs passed directly to the generation model",
    ),
    "answer_artifact": (
        "01_generated_answer",
        "Normalized decoded reply (surrounding whitespace removed)",
    ),
    "raw_text_artifact": (
        "02_raw_generated_text",
        "Exact available decoded model text before normalization",
    ),
    "output_token_ids_artifact": (
        "01_output_token_ids",
        "Observed generated token IDs in order (null if unavailable)",
    ),
}


@dataclass(frozen=True, slots=True)
class TraceConfig:
    """Settings for one KíLín execution trace.

    Attributes
    ----------
    enabled: bool
        Whether events should be written. Defaults to ``False``.
    output_path: str | pathlib.Path | None
        Exact conversation ``.json`` file or folder for the trace. ``None``,
        the default, uses the caller's project-specific folder.
    include_embedding_vectors: bool
        Whether callers are allowed to attach complete embedding vectors, the
        only optional part of a trace. Defaults to ``False``.
    failure_policy: FailurePolicy
        Event-write I/O handling: warn disables later event writes and emits a
        warning, while raise converts the failure to RuntimeError. Direct
        conversation-state writes do not use this policy. Defaults to
        ``"warn"``.

    Raises
    ------
    ValueError
        If Boolean fields, failure policy, or output-path type fail
        validation.

    Notes
    -----
    Configuration validates values before a logger is created; it does not
    create directories or prove that an output path is writable. The trace is
    not encrypted or automatically redacted.

    """

    enabled: bool = False
    output_path: str | Path | None = None
    include_embedding_vectors: bool = False
    failure_policy: FailurePolicy = FAILURE_POLICY_WARN

    def __post_init__(self) -> None:
        """Reject invalid trace settings before any file is opened.

        Raises
        ------
        ValueError
            If enabled/vector flags are not exact booleans, policy is
            unsupported, or output_path has an invalid type.

        """

        if type(self.enabled) is not bool:
            raise ValueError("trace enabled must be True or False.")
        if type(self.include_embedding_vectors) is not bool:
            raise ValueError(
                "include_embedding_vectors must be True or False."
            )
        if self.failure_policy not in FAILURE_POLICY_CHOICES:
            raise ValueError("trace failure_policy must be warn or raise.")
        if self.output_path is not None and not isinstance(
            self.output_path, (str, Path)
        ):
            raise ValueError("trace output_path must be a path or None.")


class TraceLogger:
    """Collect ordered events and write grouped diagnostic traces.

    Construction resolves the output path, creates its parent directory,
    optionally loads prior grouped state, and emits the initial event. Event
    mutation is guarded by this instance's lock. Conversation writers retain
    exclusive ownership; shared project writers take short write leases.

    Parameters
    ----------
    config: TraceConfig
        Enabled TraceConfig controlling output location, optional embedding
        vectors, and event-write I/O policy.
    default_directory: str | pathlib.Path
        Fallback output directory when the configuration does not name an exact
        JSON file.
    project_directory: str | pathlib.Path | None, optional
        Workspace root, or None to infer it from the trace path.
    scope: {"conversation", "project"}, optional
        Conversation checkpoint or shared project diagnostics. Defaults to
        "conversation".

    Attributes
    ----------
    config: TraceConfig
        Configuration used to create this logger.
    output_path: pathlib.Path
        Resolved JSON output path, potentially an explicitly reused
        conversation file.
    trace_id: str
        Random correlation identifier for the current logger instance.
    scope: str
        Conversation or project trace role.
    sequence_scope: str
        Project-wide or standalone logger sequence namespace.
    enabled: bool
        True for this concrete sink; it does not reflect the private
        closed/failed flags.
    include_content: bool
        Always True for a concrete logger. NullTraceLogger uses False so
        callers can avoid preparing artifacts while tracing is disabled.
    include_token_ids: bool
        Always True for a concrete logger. NullTraceLogger uses False so
        callers can avoid preparing token arrays while tracing is disabled.
    include_embedding_vectors: bool
        Configured embedding-vector flag, independent of tracing detail.

    Methods
    -------
    new_id(prefix)
        Return a short, readable correlation identifier.
    emit(...)
        Record one event and refresh the readable output when required.
    exception(...)
        Record one failure with its complete Python traceback.
    settings_changed(...)
        Record only settings whose effective values changed.
    span(...)
        Record operation start, completion, failure, and duration.
    question()
        Rewrite the conversation less often while a question is answered.
    artifact(name, value, *, text=False)
        Keep an exact payload inline so the conversation stays portable.
    update_conversation(data)
        Merge resumable conversation state into this same JSON document.
    reset_conversation_state(*, archived=False)
        Clear retained conversation state and readable conversation records.
    flush()
        Publish pending diagnostic events without rewriting a clean trace.
    close(*, emit_event=True)
        Finish the logger and release exclusive file ownership.

    Raises
    ------
    ValueError
        If configuration is disabled or an existing conversation-trace file
        cannot be read as expected.
    OSError
        If the output directory cannot be created. Event-write errors follow
        the configured policy.

    Notes
    -----
    Enabled tracing captures available detailed diagnostics, potentially
    including sensitive data. Artifacts are inline dictionaries.
    There is no append-only log or multi-file transaction. Opening a second
    conversation writer for the same path raises ConversationLockedError.
    Saved readable turns and conversation operations are retained;
    new records use numbers above the highest saved keys. Turn identifiers and
    span identifiers group events only within one logger run. Managed
    workspaces share persistent event numbering across runs. Standalone
    loggers use local numbering. Top-level counts describe the current run.

    """

    _turn_offset: int
    _conversation_operation_offset: int

    enabled = True

    def __init__(
        self,
        config: TraceConfig,
        *,
        default_directory: str | Path,
        project_directory: str | Path | None = None,
        scope: Literal["conversation", "project"] = "conversation",
    ) -> None:
        """Create one trace file and record its first event.

        Parameters
        ----------
        config: TraceConfig
            Enabled TraceConfig controlling output location, optional vector
            recording, and event-write I/O policy.
        default_directory: str | pathlib.Path
            Fallback output directory when the configuration does not name an
            exact JSON file.
        project_directory: str | pathlib.Path | None, optional
            Explicit project root; otherwise infer it from the trace path.
            Defaults to ``None``.
        scope: {"conversation", "project"}, optional
            Conversation checkpoint or shared project diagnostic trace.
            Defaults to "conversation".

        Raises
        ------
        ValueError
            If config.enabled is false or an existing conversation-trace
            document is invalid.
        OSError
            If the output directory cannot be created.

        Notes
        -----
        The first event is written during construction. Exact JSON paths can be
        reused; output is not guaranteed to be a new file. Saved sessions
        provide a fixed numbering baseline before that first event is emitted.
        Conversation traces retain exclusive ownership for their lifetime.
        Project traces instead take short write leases for each publication.
        Resumable state is copied separately so updates cannot modify the
        saved snapshot.

        """

        if not config.enabled:
            raise ValueError("TraceLogger requires an enabled TraceConfig.")

        if scope not in ("conversation", "project"):
            raise ValueError("trace scope must be conversation or project.")
        self.scope = scope
        self.config = config
        self.trace_id = self.new_id("trace")
        self._started_at = perf_counter()
        self._sequence = 0
        # Close emits its terminal event while holding the same lock as
        # ordinary writers, so no event can be appended after that boundary.
        self._lock = RLock()
        self._closed = False
        self._failed = False
        self._events: list[dict[str, object]] = []
        self._conversation: dict[str, object] = {}
        self._previous_sessions: dict[str, object] = {}
        # What does not change is formatted once, however often the file is
        # written: finished operations, by the number of their first event,
        # and the saved conversation state, with the state of the text.
        self._operation_texts: dict[int, JSONText] = {}
        self._state_text: tuple[object, JSONText | None] = (None, None)
        self._previous_incomplete = False
        self._last_readable_write = 0.0
        self._pending_events = False
        self._open_questions = 0
        self._active_span_id: ContextVar[str | None] = ContextVar(
            f"kilin_active_span_{id(self)}",
            default=None,
        )
        self.output_path = _trace_path(
            config.output_path,
            Path(default_directory),
        )
        directory = project_trace_directory(
            self.output_path, project_directory
        )
        if scope == "project":
            if (
                directory is None
                or self.output_path.resolve() != directory / "project.json"
            ):
                raise ValueError(
                    "Project trace must use logs/traces/project.json."
                )
        elif (
            directory is not None
            and self.output_path.resolve() == directory / "project.json"
        ):
            raise ValueError("Project trace requires project scope.")
        self._project_sequence = (
            ProjectTraceSequence(directory) if directory is not None else None
        )
        self.sequence_scope = (
            "project" if self._project_sequence is not None else "logger"
        )
        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
            mode=0o700,
        )
        self._file_lock = ConversationFileLock(self.output_path)
        if scope == "conversation":
            self._file_lock.acquire()
        try:
            if scope == "conversation" and self.output_path.exists():
                if not self.output_path.is_file():
                    raise ValueError(
                        "The conversation trace is invalid: "
                        "expected a regular file."
                    )
                try:
                    existing = read_conversation_json(
                        self.output_path.read_text(encoding="utf-8")
                    )
                    # Validate before the constructor writes its first event.
                    # Never replace invalid records with empty state.
                    self._conversation = conversation_state(existing)
                    self._previous_sessions = existing["sessions"]
                    self._previous_incomplete = bool(
                        existing.get("trace_incomplete", False)
                        or (
                            self.sequence_scope == "project"
                            and "event_count" in existing
                            and existing.get("sequence_scope") != "project"
                        )
                    )
                except (
                    OSError, ValueError, TypeError, KeyError
                ) as error:
                    raise ValueError(
                        f"The conversation trace is invalid: {error}"
                    ) from error
            previous_conversation = self._previous_sessions.get(
                CONVERSATION_SESSION_KEY, {}
            )
            # Each write puts the current state here. The earlier runs keep
            # only its place, so that no write copies the old state.
            previous_conversation[CONVERSATION_RESUME_STATE_KEY] = None
            self._turn_offset = _numbered_record_offset(
                previous_conversation.get("turns", {}),
                r"turn_([0-9]+)",
            )
            self._conversation_operation_offset = _numbered_record_offset(
                previous_conversation.get("operations", {}),
                r"([0-9]+)_.+",
            )
            _format_saved_records(self._previous_sessions)
            if scope == "conversation":
                _restrict_permissions(self.output_path, 0o600)
            self.emit(
                "trace.started",
                component="trace",
                data={
                    "scope": self.scope,
                    "output_path": str(self.output_path),
                    "include_embedding_vectors": (
                        config.include_embedding_vectors
                    ),
                    "environment": {
                        "python": sys.version,
                        "python_executable": sys.executable,
                        "platform": platform.platform(),
                        "process_id": os.getpid(),
                        "packages": _package_versions(),
                    },
                },
            )

        except BaseException:
            self._file_lock.release()
            raise

    @property
    def failed(self) -> bool:
        """Report whether a trace event write failed.

        Returns
        -------
        bool
            True if the logger disabled further event writes following an
            I/O failure. Strict callers can distinguish persistence failure
            from an ordinary model or application error.

        """

        return self._failed

    @property
    def include_content(self) -> bool:
        """Return True because enabled tracing always retains exact content.

        Returns
        -------
        bool
            True for a concrete active trace logger.

        """

        return True

    @property
    def include_token_ids(self) -> bool:
        """Return True because enabled tracing retains available token IDs.

        Returns
        -------
        bool
            True for a concrete active trace logger.

        """

        return True

    @property
    def include_embedding_vectors(self) -> bool:
        """Return whether full embedding vectors may be stored.

        Returns
        -------
        bool
            Whether full embedding vectors may be stored.

        """

        return self.config.include_embedding_vectors

    def new_id(self, prefix: str) -> str:
        """Return a short, readable correlation identifier.

        Parameters
        ----------
        prefix: str
            Human-readable prefix sanitized before appending a random
            correlation identifier.

        Returns
        -------
        str
            A short, readable correlation identifier.

        """

        clean = _safe_name(prefix) or "item"
        return f"{clean}_{uuid4().hex[:12]}"

    def emit(
        self,
        event_type: str,
        *,
        component: str,
        data: Mapping[str, object] | None = None,
        status: str = "completed",
        turn_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        started_elapsed_ms: float | None = None,
        duration_ms: float | None = None,
    ) -> None:
        """Record one event and refresh the readable output when required.

        Parameters
        ----------
        event_type: str
            Nonblank machine-readable operation/event name, conventionally
            dot-separated.
        component: str
            Nonblank emitting subsystem name recorded on the event.
        data: Mapping[str, object] | None, optional
            Optional event or conversation-state mapping. Values are converted
            through the implemented JSON conversion helper. Defaults to
            ``None``.
        status: str, optional
            Event status label; the logger does not restrict it to a fixed
            enumeration. Defaults to ``'completed'``.
        turn_id: str | None, optional
            Optional identifier connecting this event to a conversation turn.
            Defaults to ``None``.
        span_id: str | None, optional
            Optional identifier for the operation span associated with the
            event. Defaults to ``None``.
        parent_span_id: str | None, optional
            Optional parent operation identifier. Span contexts infer it from
            the current context when omitted. Defaults to ``None``.
        started_elapsed_ms: float | None, optional
            Optional operation-start offset from logger creation, in
            milliseconds. Defaults to ``None``.
        duration_ms: float | None, optional
            Optional operation duration, in milliseconds. Defaults to ``None``.

        Raises
        ------
        ValueError
            If event_type or component is blank or non-string.
        RuntimeError
            If an event write encounters OSError and failure_policy is raise.

        Notes
        -----
        Closed or failed loggers return before validation. Enabled tracing
        retains all supplied event types, including token diagnostics. Event
        sequencing is serialized within this logger. Conversation progress
        and activity updates may defer publication, and so may the other
        events of a question, see ``question``. Ordinary project events
        accumulate until a publication checkpoint, an eligible later event,
        or an explicit flush. Effective project configuration and source
        observations may reference unchanged persisted snapshot fields and
        publish immediately under the project lease. Arbitrary payload
        content is not automatically redacted.

        """

        if self._closed or self._failed:
            return
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be non-empty text.")
        if not isinstance(component, str) or not component.strip():
            raise ValueError("component must be non-empty text.")
        normalized_event_type = event_type.strip()
        with self._lock:
            # A queued writer must not write after close releases the lease.
            if self._closed or self._failed:
                return
            if span_id is None:
                span_id = self._active_span_id.get()
            # Snapshot references must follow publication order as well as
            # project-wide allocation order.
            publication = (
                project_trace_publication(self.output_path)
                if self.scope == "project"
                and (normalized_event_type == CONFIGURATION_EVENT
                     or normalized_event_type in SOURCE_SNAPSHOT_FIELDS
                     or normalized_event_type in SEMANTIC_SNAPSHOT_WRITERS)
                and turn_id is None
                else nullcontext(({}, None))
            )
            try:
                with publication as (previous, publish):
                    if self._project_sequence is None:
                        self._sequence += 1
                    else:
                        self._sequence = self._project_sequence.next()
                    event: dict[str, object] = {
                        "sequence": self._sequence,
                        "timestamp_utc": _utc_timestamp(),
                        "elapsed_ms": _milliseconds(
                            perf_counter() - self._started_at
                        ),
                        "trace_id": self.trace_id,
                        "event_id": self.new_id("event"),
                        "event_type": normalized_event_type,
                        "component": component.strip(),
                        "status": status,
                    }
                    if turn_id is not None:
                        event["turn_id"] = turn_id
                    if span_id is not None:
                        event["span_id"] = span_id
                    if parent_span_id is not None:
                        event["parent_span_id"] = parent_span_id
                    if started_elapsed_ms is not None:
                        event["started_elapsed_ms"] = round(
                            float(started_elapsed_ms),
                            3,
                        )
                    if duration_ms is not None:
                        event["duration_ms"] = round(float(duration_ms), 3)
                    event["data"] = _json_value(dict(data or {}))
                    if publish is not None and status == "completed":
                        if normalized_event_type == CONFIGURATION_EVENT:
                            event["data"] = compact_project_configuration(
                                previous, event["data"], self._sequence
                            )
                        elif started_elapsed_ms is None:
                            compact = (
                                compact_project_semantic_snapshot
                                if normalized_event_type in
                                SEMANTIC_SNAPSHOT_WRITERS else
                                compact_project_source_snapshot
                            )
                            event["data"] = compact(
                                previous, normalized_event_type,
                                event["data"], self._sequence,
                            )
                    self._write_event(event, publish_project=publish)
            except OSError as error:
                # Release the publication lease before marking the recording
                # incomplete or propagating the configured write failure.
                self._handle_io_failure(error)

    def exception(
        self,
        event_type: str,
        error: BaseException,
        *,
        component: str,
        data: Mapping[str, object] | None = None,
        turn_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        started_elapsed_ms: float | None = None,
        duration_ms: float | None = None,
    ) -> None:
        """Record one failure with its complete Python traceback.

        Parameters
        ----------
        event_type: str
            Nonblank machine-readable operation/event name, conventionally
            dot-separated.
        error: BaseException
            Exception whose type, message, and formatted traceback are recorded
            or handled.
        component: str
            Nonblank emitting subsystem name recorded on the event.
        data: Mapping[str, object] | None, optional
            Optional event or conversation-state mapping. Values are converted
            through the implemented JSON conversion helper. Defaults to
            ``None``.
        turn_id: str | None, optional
            Optional identifier connecting this event to a conversation turn.
            Defaults to ``None``.
        span_id: str | None, optional
            Optional identifier for the operation span associated with the
            event. Defaults to ``None``.
        parent_span_id: str | None, optional
            Optional parent operation identifier. Span contexts infer it from
            the current context when omitted. Defaults to ``None``.
        started_elapsed_ms: float | None, optional
            Optional operation-start offset from logger creation, in
            milliseconds. Defaults to ``None``.
        duration_ms: float | None, optional
            Optional operation duration, in milliseconds. Defaults to ``None``.

        Notes
        -----
        Formats the complete traceback and merges error data into the event.
        Tracebacks can reveal paths or user data. The
        exception is recorded, not re-raised by this method; span handles
        propagation separately.

        """

        details = dict(data or {})
        details["error_type"] = type(error).__name__
        details["message"] = str(error)
        details["traceback"] = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
        self.emit(
            event_type,
            component=component,
            data=details,
            status="failed",
            turn_id=turn_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            started_elapsed_ms=started_elapsed_ms,
            duration_ms=duration_ms,
        )

    def settings_changed(
        self,
        event_type: str,
        *,
        component: str,
        before: Mapping[str, object],
        after: Mapping[str, object],
        data: Mapping[str, object] | None = None,
        turn_id: str | None = None,
    ) -> bool:
        """Record only settings whose effective values changed.

        The compact ``changes`` object keeps configuration history easy to
        inspect while the surrounding snapshot events retain complete state.
        Each entry names the earlier and effective value explicitly.

        Parameters
        ----------
        event_type: str
            Nonblank machine-readable operation/event name, conventionally
            dot-separated.
        component: str
            Nonblank emitting subsystem name recorded on the event.
        before: Mapping[str, object]
            Effective settings before the requested change.
        after: Mapping[str, object]
            Effective settings after the requested change.
        data: Mapping[str, object] | None, optional
            Optional event or conversation-state mapping. Values are converted
            through the implemented JSON conversion helper. Defaults to
            ``None``.
        turn_id: str | None, optional
            Optional identifier connecting this event to a conversation turn.
            Defaults to ``None``.

        Returns
        -------
        bool
            True if normalized effective values differ, otherwise False.

        Notes
        -----
        A True result means a difference was found, not proof that a file write
        occurred: the sink may be closed/failed or event output may be disabled
        by its policy. Added and removed setting keys participate in
        comparison.

        """

        changes = {
            key: {
                "before": _json_value(before.get(key)),
                "after": _json_value(after.get(key)),
            }
            for key in sorted(before.keys() | after.keys())
            if _json_value(before.get(key)) != _json_value(after.get(key))
        }
        if not changes:
            return False
        details = dict(data or {})
        details["changes"] = changes
        self.emit(
            event_type,
            component=component,
            data=details,
            turn_id=turn_id,
        )
        return True

    @contextmanager
    def span(
        self,
        event_type: str,
        *,
        component: str,
        data: Mapping[str, object] | None = None,
        turn_id: str | None = None,
        parent_span_id: str | None = None,
    ) -> Iterator[str]:
        """Record operation start, completion, failure, and duration.

        Parameters
        ----------
        event_type: str
            Nonblank machine-readable operation/event name, conventionally
            dot-separated.
        component: str
            Nonblank emitting subsystem name recorded on the event.
        data: Mapping[str, object] | None, optional
            Optional event or conversation-state mapping. Values are converted
            through the implemented JSON conversion helper. Defaults to
            ``None``.
        turn_id: str | None, optional
            Optional identifier connecting this event to a conversation turn.
            Defaults to ``None``.
        parent_span_id: str | None, optional
            Optional parent operation identifier. Span contexts infer it from
            the current context when omitted. Defaults to ``None``.

        Yields
        ------
        str
            Generated span identifier used by the start/completion/failure
            events.

        Notes
        -----
        Use as a context manager. Parent span identity is taken from a
        ContextVar when not supplied. BaseException from the managed body is
        recorded and re-raised; the prior active span is restored in a finally
        block. Trace errors can themselves propagate according to the sink
        behavior.

        """

        span_id = self.new_id("span")
        if parent_span_id is None:
            parent_span_id = self._active_span_id.get()
        started_at = perf_counter()
        started_elapsed_ms = _milliseconds(started_at - self._started_at)
        token = self._active_span_id.set(span_id)
        try:
            self.emit(
                f"{event_type}.started",
                component=component,
                data=data,
                status="started",
                turn_id=turn_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                started_elapsed_ms=started_elapsed_ms,
            )
            try:
                yield span_id
            except BaseException as error:
                self.exception(
                    f"{event_type}.failed",
                    error,
                    component=component,
                    turn_id=turn_id,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    started_elapsed_ms=started_elapsed_ms,
                    duration_ms=(perf_counter() - started_at) * 1000,
                )
                raise
            else:
                self.emit(
                    f"{event_type}.completed",
                    component=component,
                    status="completed",
                    turn_id=turn_id,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    started_elapsed_ms=started_elapsed_ms,
                    duration_ms=(perf_counter() - started_at) * 1000,
                )
        finally:
            self._active_span_id.reset(token)

    @contextmanager
    def question(self) -> Iterator[None]:
        """Rewrite the conversation less often while a question is answered.

        Every event is recorded as always; only the time of its writing
        changes. The file is written with the first event, before each call
        of a language model, before a model is loaded, at a failure, with
        saved conversation state, and otherwise at most every two seconds.
        What is still waiting is written when the question ends, also if it
        failed or was stopped.

        Yields
        ------
        None
            Control while the question is answered.

        Raises
        ------
        RuntimeError
            If the events that still wait cannot be written and
            failure_policy is raise.

        Notes
        -----
        Questions can be nested: the outermost one decides, so that the app
        can include its own events. A project trace has its own rule and is
        not affected. If the question itself fails, an error of this last
        write becomes a note of that failure and does not replace it. If the
        process ends during a question, but not in a model, its last events
        are missing, at most those of two seconds.

        """

        if self.scope != "conversation":
            yield
            return
        with self._lock:
            if not self._open_questions:
                # The first event is due, however recent the last write is.
                self._last_readable_write = float("-inf")
            self._open_questions += 1
        try:
            yield
        except BaseException as error:
            try:
                self._end_question()
            except BaseException as trace_error:
                error.add_note(f"Trace write failed: {trace_error!r}")
            raise
        self._end_question()

    def _end_question(self) -> None:
        """Leave a question, and write what still waits after the outermost.

        Raises
        ------
        RuntimeError
            If the write fails and failure_policy is raise.

        """

        with self._lock:
            self._open_questions -= 1
            if not self._open_questions:
                self.flush()

    def artifact(
        self,
        name: str,
        value: object,
        *,
        text: bool = False,
    ) -> dict[str, object] | None:
        """Keep an exact payload inline so the conversation stays portable.

        Parameters
        ----------
        name: str
            Human-readable artifact or operation label normalized for the
            stored key.
        value: object
            Python value to convert or package as trace content.
        text: bool, optional
            Whether to store str(value) as a text artifact instead of using the
            JSON conversion helper. Defaults to ``False``.

        Returns
        -------
        dict[str, object] | None
            Inline dictionary containing name, format, and inline_content, or
            None after close/failure.

        Raises
        ------
        ValueError
            If sanitizing the artifact name leaves no safe character.

        Notes
        -----
        This method returns a payload; it does not write a separate artifact
        file or emit an event. It does not enforce include_content itself.
        Callers should avoid preparing artifacts when tracing is disabled
        and protect output as potentially sensitive data.

        """

        if self._closed or self._failed:
            return None
        safe_name = _safe_name(name)
        if not safe_name:
            raise ValueError("artifact name must contain a safe character.")
        content = str(value) if text else _json_value(value)
        return {
            "name": safe_name,
            "format": "text" if text else "json",
            "inline_content": content,
        }

    def update_conversation(self, data: Mapping[str, object]) -> None:
        """Merge resumable conversation state into this same JSON document.

        Parameters
        ----------
        data: Mapping[str, object]
            Fields of the conversation state to change. Omitted fields are
            retained; the complete merged state must satisfy its schema.

        Raises
        ------
        ValueError
            If the merged state violates its schema, or this is a project
            trace.
        OSError
            If the direct state rewrite fails.
        RuntimeError
            If the logger is closed.

        Notes
        -----
        Copies fields without scalar coercion into a candidate under the lock
        and writes it atomically. If serialization or writing fails, the
        previous in-memory state is restored so subsequent events cannot
        accidentally commit the failed checkpoint. Omitted fields are kept.
        Checkpoint writes bypass the optional event-write failure policy.

        """

        if self.scope != "conversation":
            raise ValueError(
                "Project traces cannot store conversation state."
            )
        if not isinstance(data, Mapping):
            raise ValueError("Conversation state updates must be mappings.")
        changes = dict(data)
        with self._lock:
            if self._closed:
                raise RuntimeError("This trace logger is closed.")
            previous = self._conversation
            candidate = deepcopy({**previous, **changes})
            validate_conversation_state(candidate)
            self._conversation = candidate
            try:
                self._write_readable_trace()
                self._last_readable_write = perf_counter()
            except BaseException:
                self._conversation = previous
                raise

    def reset_conversation_state(self, *, archived: bool = False) -> None:
        """Clear retained state for an archived conversation.

        Parameters
        ----------
        archived: bool, optional
            Whether the complete current trace was moved to an archive.
            Defaults to False.

        Raises
        ------
        RuntimeError
            If the trace logger has already been closed.
        ValueError
            If this is a project trace.

        Notes
        -----
        Removes resumable conversation state, saved readable turns and
        conversation-level operations, and conversation events accumulated by
        the current logger run. Non-conversation sessions and events remain so
        a standalone reset can continue using the same loaded models and
        project context. For project-numbered archives, all previously
        recorded events remain in the archive rather than being duplicated.

        This method changes only in-memory logger state. It does not write,
        archive, delete, or recreate the output file. A subsequent event or
        conversation-state update writes the new projection. Turn and
        conversation-operation numbering restart from one after the reset.

        """

        with self._lock:
            if self._closed:
                raise RuntimeError("This trace logger is closed.")
            if self.scope != "conversation":
                raise ValueError(
                    "Project traces cannot reset conversations."
                )
            self._conversation = {}
            if archived and self._project_sequence is not None:
                # The archive already owns these numbered events.
                self._previous_sessions = {}
                self._events = []
                self._pending_events = False
                self._previous_incomplete = False
            else:
                self._previous_sessions.pop(CONVERSATION_SESSION_KEY, None)
                self._events = [
                    event
                    for event in self._events
                    if not _is_conversation_event(event)
                ]
            self._operation_texts = {}
            self._turn_offset = 0
            self._conversation_operation_offset = 0

    def flush(self) -> None:
        """Publish pending diagnostics at an explicit operation boundary.

        Already published traces are left byte-for-byte unchanged. Closed
        and failed sinks are not retried. Optional diagnostic failures follow
        the configured policy. Publication does not force stable storage.

        """

        with self._lock:
            if self._closed or self._failed or not self._pending_events:
                return
            try:
                self._write_readable_trace()
                self._last_readable_write = perf_counter()
            except OSError as error:
                self._handle_io_failure(error)

    def close(self, *, emit_event: bool = True) -> None:
        """Finish the logger and release exclusive conversation ownership.

        Parameters
        ----------
        emit_event: bool, optional
            Whether to write the final ``trace.closed`` event and publish
            pending diagnostics. Set False only when detaching an already
            persisted conversation or abandoning a failed operation without
            further writes. Defaults to True.

        Notes
        -----
        Releases the OS and process-local locks even when strict event-write
        handling raises. Serializes the terminal event and closed flag with
        ordinary emitters. Repeated calls do not write or release again.
        Caller-owned sinks must be closed by their owner, not by RAGSession.

        """

        with self._lock:
            if self._closed:
                return
            try:
                if emit_event:
                    self.emit("trace.closed", component="trace")
            finally:
                self._closed = True
                self._file_lock.release()

    def _write_event(
        self, event: dict[str, object], *,
        publish_project: ProjectTracePublisher | None = None,
    ) -> None:
        """Append an event in memory and conditionally refresh the output file.

        Parameters
        ----------
        event: dict[str, object]
            Structured event dictionary used for storage or readable
            projection.
        publish_project: ProjectTracePublisher | None, optional
            Publisher for a snapshot observation under an already held project
            lease. Defaults to ``None``, the ordinary write path.

        Notes
        -----
        Outside of a question, conversation progress and answer-activity
        events share a rewrite interval; other conversation events rewrite
        immediately. While a question is answered, its first event,
        ``_QUESTION_CHECKPOINTS`` and failures rewrite immediately, and any
        other event at least ``_QUESTION_REWRITE_INTERVAL`` seconds after the
        last write. Ordinary project events publish when an event arrives at
        least ``_PROJECT_REWRITE_INTERVAL`` seconds after the last successful
        publication. Checkpoints, ``gui.*`` events, failures, explicit
        flushes, and snapshot publications bypass this interval. Every
        publication includes the complete accumulated history of this run.
        No timer runs during inactivity. OSError propagates to emit, which
        applies the configured failure policy. The event remains in memory
        when writing fails.

        """

        self._events.append(event)
        self._pending_events = True
        event_type = str(event["event_type"])
        failed = (event.get("status") == "failed"
                  or event_type.endswith((".failed", ".error")))
        elapsed = perf_counter() - self._last_readable_write
        if publish_project is not None:
            due = True
        elif self.scope == "project":
            due = (
                event_type in _PROJECT_CHECKPOINTS
                or event_type.startswith("gui.")
                or failed
                or elapsed >= _PROJECT_REWRITE_INTERVAL
            )
        elif self._open_questions:
            due = (
                event_type in _QUESTION_CHECKPOINTS
                or failed
                or elapsed >= _QUESTION_REWRITE_INTERVAL
            )
        else:
            due = (
                event_type not in (
                    TRACE_EVENT_PROGRESS_UPDATED,
                    TRACE_EVENT_ANSWER_ACTIVITY,
                )
                or elapsed >= _READABLE_INTERVAL
            )
        if due:
            if publish_project is None:
                self._write_readable_trace()
            else:
                self._write_readable_trace(publish_project=publish_project)
            # A slow write must not use up the next interval.
            self._last_readable_write = perf_counter()

    def _write_readable_trace(
        self, *, publish_project: ProjectTracePublisher | None = None,
    ) -> None:
        """Write a compact, named hierarchy for human inspection.

        Parameters
        ----------
        publish_project: ProjectTracePublisher | None, optional
            Publisher for a snapshot observation whose project lease is already
            held. Defaults to ``None``: ordinary project writes acquire their
            own lease.

        Notes
        -----
        Projects current events using the fixed numbering offsets captured
        when the file was opened. Merging into a deep copy preserves the loaded
        baseline and prevents nested turn, operation, or resume-state mappings
        from being changed by a write. Repeated writes replace this run's
        projection without duplicating it or overwriting earlier runs. In a
        conversation, only what changed since the last write is formatted:
        finished operations, earlier runs and the saved state keep their text.

        A uniquely created temporary JSON file replaces the target while
        the exclusive companion-file lock is held. This is not an
        immutable snapshot history or multi-file transaction. Conversation
        writers retain ownership; project writers publish under short leases.

        """

        progress_checkpoints: list[dict[str, object]] = []
        execution_trace: list[dict[str, object]] = []
        for event in self._events:
            if event["event_type"] == TRACE_EVENT_PROGRESS_UPDATED:
                progress_checkpoints.append(_progress_checkpoint(event))
            else:
                execution_trace.append(self._readable_event(event))
        current_sessions = _readable_sessions(
            execution_trace,
            progress_checkpoints,
            turn_offset=self._turn_offset,
            conversation_operation_offset=self._conversation_operation_offset,
        )
        metadata = {
            "trace_format_version": TRACE_FORMAT_VERSION,
            "trace_scope": self.scope,
            "sequence_scope": self.sequence_scope,
            "trace_incomplete": self._previous_incomplete or self._failed,
            "trace_id": self.trace_id,
            "updated_at_utc": _utc_timestamp(),
            "event_count": len(self._events),
            "execution_event_count": len(execution_trace),
            "progress_checkpoint_count": len(progress_checkpoints),
        }
        if self.scope == "project":
            if publish_project is None:
                write_project_trace(
                    self.output_path, self.trace_id, current_sessions,
                    metadata,
                )
            else:
                publish_project(self.trace_id, current_sessions, metadata)
            self._pending_events = False
            return
        self._format_operations(current_sessions)
        sessions = deepcopy(self._previous_sessions)
        for key, value in current_sessions.items():
            if key == CONVERSATION_SESSION_KEY and key in sessions:
                for field in ("turns", "operations"):
                    sessions[key][field].update(value.get(field, {}))
                continue
            candidate = key
            number = 2
            while candidate in sessions:
                candidate = f"{key}_{number}"
                number += 1
            sessions[candidate] = value
        conversation_session = sessions.setdefault(
            CONVERSATION_SESSION_KEY,
            new_conversation_session(),
        )
        # A trace may contain only turn events or only conversation-level
        # operations. Persist both groups so every saved record is canonical.
        conversation_session.setdefault("turns", {})
        conversation_session.setdefault("operations", {})
        if self._state_text[0] is not self._conversation:
            self._state_text = (
                self._conversation, JSONText(self._conversation, 3)
            )
        conversation_session[CONVERSATION_RESUME_STATE_KEY] = (
            self._state_text[1]
        )
        sessions = dict(
            sorted(
                sessions.items(),
                key=lambda item: (
                    _SESSION_ORDER.get(
                        (
                            str(item[1].get("category"))
                            if isinstance(item[1], dict)
                            else "runtime"
                        ),
                        99,
                    ),
                    item[0],
                ),
            )
        )
        payload = {**metadata, "sessions": sessions}
        content = trace_json_dumps(payload) + "\n"
        atomic_write_text(self.output_path, content)
        self._pending_events = False

    def _format_operations(self, sessions: dict[str, object]) -> None:
        """Put the text of each finished operation in its place.

        Parameters
        ----------
        sessions: dict[str, object]
            Sessions of this run, as from ``_readable_sessions``. Their
            operations are replaced.

        Notes
        -----
        An operation that still runs changes with its last event, so it is
        formatted with every write until then.

        """

        for session in sessions.values():
            groups = [(session.get("operations", {}), 4)]
            for turn in session.get("turns", {}).values():
                groups.extend((stage["operations"], 8)
                              for stage in turn["stages"].values())
            for operations, depth in groups:
                for key, operation in operations.items():
                    event = operation["event"]
                    if event["status"] == "running":
                        continue
                    text = self._operation_texts.get(event["sequence"])
                    if text is None:
                        text = JSONText(operation, depth)
                        self._operation_texts[event["sequence"]] = text
                    operations[key] = text

    def _readable_event(
        self,
        event: dict[str, object],
    ) -> dict[str, object]:
        """Return one event, resolving only its essential exact artifacts.

        Parameters
        ----------
        event: dict[str, object]
            Structured event dictionary used for storage or readable
            projection.

        Returns
        -------
        dict[str, object]
            One event, resolving only its essential exact artifacts.

        """

        readable = dict(event)
        data = event["data"]
        artifact_fields = {
            "retrieval.context.expanded": ("chunks_artifact",),
            TRACE_EVENT_LLM_CALL_INPUT: (
                "messages_artifact",
                "rendered_prompt_artifact",
                "input_token_ids_artifact",
            ),
            TRACE_EVENT_LLM_CALL_OUTPUT: (
                "answer_artifact", "raw_text_artifact",
            ),
            TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS: (
                "output_token_ids_artifact",
            ),
        }.get(event["event_type"], ())
        readable_data = dict(data)
        resolved: dict[str, object] = {}
        for field in artifact_fields:
            reference = data.get(field)
            content = (
                reference.get("inline_content")
                if isinstance(reference, Mapping) else None
            )
            if content is not None:
                key, title = _EXACT_CONTENT_SECTIONS[field]
                section: dict[str, object] = {
                    "title": title,
                    "value": content,
                }
                if field.endswith("_token_ids_artifact") and isinstance(
                    content, list
                ):
                    section["token_count"] = len(content)
                resolved[key] = section
                readable_data.pop(field, None)
        readable["data"] = readable_data
        if resolved:
            readable["artifact_content"] = resolved
        return readable

    def _handle_io_failure(self, error: OSError) -> None:
        """Apply the configured policy after trace storage fails.

        Parameters
        ----------
        error: OSError
            Write failure.

        Raises
        ------
        RuntimeError
            If failure_policy is raise.

        Notes
        -----
        Marks the logger failed first. Warn policy emits a RuntimeWarning and
        returns; later emit calls become no-ops. Direct update_conversation
        calls do not pass through this handler.

        """

        self._failed = True
        if self._project_sequence is not None:
            try:
                self._project_sequence.mark_incomplete()
            except OSError:
                # Preserve the original failure and never repair a corrupt
                # or inaccessible counter silently.
                pass
        if self.config.failure_policy == FAILURE_POLICY_RAISE:
            raise RuntimeError(
                f"Could not write KíLín trace: {error}"
            ) from error
        warnings.warn(
            f"KíLín trace disabled after a write failure: {error}",
            RuntimeWarning,
            stacklevel=3,
        )


class NullTraceLogger:
    """No-op trace used when structured tracing is disabled.

    Methods
    -------
    new_id(prefix)
        Return a usable correlation ID without storing it.
    emit(*args, **kwargs)
        Accept an event without writing it.
    exception(*args, **kwargs)
        Accept an exception without writing it.
    settings_changed(*args, **kwargs)
        Accept a settings comparison without writing it.
    span(*args, **kwargs)
        Preserve the span interface without writing events.
    question()
        Accept a question without changing anything.
    artifact(*args, **kwargs)
        Return no artifact while tracing is disabled.
    update_conversation(data)
        Accept resumable state without writing it.
    reset_conversation_state()
        Keep resetting conversation state harmless while disabled.
    flush()
        Accept a publication boundary without writing.
    close()
        Keep closing a disabled trace harmless.

    Notes
    -----
    Content, token, vector, and enabled flags are false. Calls accept
    trace-shaped arguments without performing validation or file I/O.
    Correlation IDs and a span
    context are still available so callers need not branch on tracing state.

    """

    enabled = False
    include_content = False
    include_token_ids = False
    include_embedding_vectors = False
    output_path = None
    trace_id = "trace_disabled"

    def new_id(self, prefix: str) -> str:
        """Return a usable correlation ID without storing it.

        Parameters
        ----------
        prefix: str
            Human-readable prefix sanitized before appending a random
            correlation identifier.

        Returns
        -------
        str
            A usable correlation ID without storing it.

        """

        return f"{_safe_name(prefix) or 'item'}_{uuid4().hex[:12]}"

    def emit(self, *args: object, **kwargs: object) -> None:
        """Accept an event without writing it.

        Parameters
        ----------
        *args: object
            Positional arguments accepted for compatibility with the active
            trace interface; ignored by the null sink.
        **kwargs: object
            Keyword arguments accepted for compatibility with the active trace
            interface; ignored by the null sink.

        """

    def exception(self, *args: object, **kwargs: object) -> None:
        """Accept an exception without writing it.

        Parameters
        ----------
        *args: object
            Positional arguments accepted for compatibility with the active
            trace interface; ignored by the null sink.
        **kwargs: object
            Keyword arguments accepted for compatibility with the active trace
            interface; ignored by the null sink.

        """

    def settings_changed(self, *args: object, **kwargs: object) -> bool:
        """Accept a settings comparison without writing it.

        Parameters
        ----------
        *args: object
            Positional arguments accepted for compatibility with the active
            trace interface; ignored by the null sink.
        **kwargs: object
            Keyword arguments accepted for compatibility with the active trace
            interface; ignored by the null sink.

        Returns
        -------
        bool
            False unconditionally; settings are not compared by the null
            implementation.

        """

        return False

    @contextmanager
    def span(self, *args: object, **kwargs: object) -> Iterator[str]:
        """Preserve the span interface without writing events.

        Parameters
        ----------
        *args: object
            Positional arguments accepted for compatibility with the active
            trace interface; ignored by the null sink.
        **kwargs: object
            Keyword arguments accepted for compatibility with the active trace
            interface; ignored by the null sink.

        Yields
        ------
        str
            Generated correlation identifier without any trace events.

        Notes
        -----
        Use as a context manager. Exceptions from the caller's body propagate
        normally; no trace is recorded.

        """

        yield self.new_id("span")

    @contextmanager
    def question(self) -> Iterator[None]:
        """Accept a question without changing anything.

        Yields
        ------
        None
            Control while the question is answered.

        """

        yield

    def artifact(
        self, *args: object, **kwargs: object
    ) -> dict[str, object] | None:
        """Return no artifact while tracing is disabled.

        Parameters
        ----------
        *args: object
            Positional arguments accepted for compatibility with the active
            trace interface; ignored by the null sink.
        **kwargs: object
            Keyword arguments accepted for compatibility with the active trace
            interface; ignored by the null sink.

        Returns
        -------
        dict[str, object] | None
            None unconditionally; the supplied value is not serialized.

        """

        return None

    def update_conversation(self, data: Mapping[str, object]) -> None:
        """Accept resumable state without writing it.

        Parameters
        ----------
        data: Mapping[str, object]
            Supplied resumable-state fields. This sink does not inspect or
            retain them; the caller owns persistence when tracing is disabled.

        """

    def reset_conversation_state(self) -> None:
        """Keep resetting conversation state harmless while disabled.

        Notes
        -----
        A null sink retains neither resumable conversation state nor readable
        trace records, so there is nothing to clear.

        """

    def flush(self) -> None:
        """Accept a publication boundary without writing diagnostics."""

    def close(self) -> None:
        """Keep closing a disabled trace harmless."""


TraceSink: TypeAlias = TraceLogger | NullTraceLogger


class TraceTextStream:
    """Turn ordinary backend text output into timestamped trace events.

    Parameters
    ----------
    trace: TraceSink | Callable[[], TraceSink]
        Fixed sink or zero-argument callable returning the currently active
        sink.
    stream_name: str
        Diagnostic stream label included in backend.output events, such as
        stdout or stderr.

    Methods
    -------
    write(text)
        Record complete non-empty lines and retain any final fragment.
    flush()
        Record the remaining text fragment.

    Notes
    -----
    This is the small write/flush adapter used for redirected backend
    diagnostics, not a complete TextIOBase implementation. Lines are buffered
    until newline or flush; blank lines are ignored. Output can contain
    sensitive backend text.

    """

    def __init__(
        self,
        trace: TraceSink | Callable[[], TraceSink],
        *,
        stream_name: str,
    ) -> None:
        """Keep incomplete lines until a newline or explicit flush.

        A provider lets a long-running GUI switch output from its startup trace
        to the currently open project's trace.

        Parameters
        ----------
        trace: TraceSink | Callable[[], TraceSink]
            Fixed sink or zero-argument callable returning the currently active
            sink.
        stream_name: str
            Diagnostic stream label included in backend.output events, such as
            stdout or stderr.

        """

        self._trace_provider = trace if callable(trace) else lambda: trace
        self.stream_name = stream_name
        self._buffer = ""

    def write(self, text: str) -> int:
        """Record complete non-empty lines and retain any final fragment.

        Parameters
        ----------
        text: str
            Output of the backend, which may end within a line.

        Returns
        -------
        int
            Number of characters accepted from text, including any buffered
            fragment.

        Notes
        -----
        Complete nonblank lines are emitted immediately; a trailing partial
        line remains buffered. Sink errors propagate to the caller.

        """

        self._buffer += str(text)
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._emit(line)
        return len(text)

    def flush(self) -> None:
        """Record the remaining text fragment."""

        if self._buffer:
            self._emit(self._buffer)
            self._buffer = ""

    def _emit(self, line: str) -> None:
        """Ignore blank output and trace one complete line.

        Parameters
        ----------
        line: str
            One diagnostic output line or final buffered fragment.

        Notes
        -----
        Obtains the current sink when a provider callable was supplied, then
        emits a backend.output event. Blank text is ignored.

        """

        if line.strip():
            self._trace_provider().emit(
                "runtime.output",
                component="runtime",
                data={"stream": self.stream_name, "message": line},
            )


def create_trace_logger(
    trace: TraceConfig | TraceSink | None,
    *,
    default_directory: str | Path,
) -> tuple[TraceSink, bool]:
    """Return a trace and whether the caller owns its lifetime.

    Parameters
    ----------
    trace: TraceConfig | TraceSink | None
        Trace configuration or existing sink. None produces a NullTraceLogger
        in the factory.
    default_directory: str | pathlib.Path
        Fallback output directory when the configuration does not name an exact
        JSON file.

    Returns
    -------
    tuple[TraceSink, bool]
        Pair (sink, owns_sink). Ownership is True only for a new enabled logger
        constructed from TraceConfig; existing and null sinks are not owned.

    Raises
    ------
    ValueError
        If trace is not None, TraceConfig, TraceLogger, or NullTraceLogger.

    Notes
    -----
    None selects a null sink at this factory layer. RAGSession changes its own
    None default to an enabled configuration with full diagnostic recording
    before calling this factory. Logger-construction errors propagate.

    """

    if trace is None:
        return NullTraceLogger(), False
    if isinstance(trace, (TraceLogger, NullTraceLogger)):
        return trace, False
    if not isinstance(trace, TraceConfig):
        raise ValueError(
            "trace must be TraceConfig, TraceLogger, NullTraceLogger, or None."
        )
    if not trace.enabled:
        return NullTraceLogger(), False
    return (
        TraceLogger(trace, default_directory=default_directory),
        True,
    )


def _project_trace_logger(
    config: TraceConfig, root: Path
) -> TraceLogger | NullTraceLogger:
    """Create the project diagnostic sink at its canonical workspace path.

    Parameters
    ----------
    config: TraceConfig
        Recording settings. An explicit path must be the project trace.
    root: pathlib.Path
        Opened or exclusively reserved workspace directory.

    Returns
    -------
    TraceLogger | NullTraceLogger
        Caller-owned sink; disabled configurations perform no I/O.

    Raises
    ------
    ValueError
        If the configuration names another output path.

    """

    if not config.enabled:
        return NullTraceLogger()
    path = root / "logs" / "traces" / "project.json"
    if config.output_path is not None and (
        Path(config.output_path).expanduser().resolve() != path.resolve()
    ):
        raise ValueError("Project tracing requires logs/traces/project.json.")
    return TraceLogger(
        TraceConfig(
            enabled=True, output_path=path,
            include_embedding_vectors=config.include_embedding_vectors,
            failure_policy=config.failure_policy,
        ),
        default_directory=path.parent,
        project_directory=root,
        scope="project",
    )


def _trace_path(
    configured: str | Path | None,
    default_directory: Path,
) -> Path:
    """Resolve a configured trace path or choose a timestamped JSON filename.

    Parameters
    ----------
    configured: str | pathlib.Path | None
        Configured exact JSON output file, output directory, or None.
    default_directory: pathlib.Path
        Fallback output directory when the configuration does not name an exact
        JSON file.

    Returns
    -------
    pathlib.Path
        Output path after home-directory expansion. Relative paths remain
        relative to the working directory.

    Notes
    -----
    Directory-based names use a UTC timestamp with microseconds. The helper
    neither checks for collisions nor reserves the file. An exact .json path
    may already exist.

    """

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%fZ")
    name = f"conversation_{timestamp}.json"
    if configured is None:
        return default_directory.expanduser() / name
    path = Path(configured).expanduser()
    if path.suffix.lower() == ".json":
        return path
    return path / name


def _safe_name(value: str) -> str:
    """Return a portable single path component.

    Parameters
    ----------
    value: str
        Name to sanitize.

    Returns
    -------
    str
        A portable single path component.

    Notes
    -----
    Sanitizes to the configured safe character set and strips leading/trailing
    punctuation. The result can be empty; callers decide whether to reject it
    or use a fallback.

    """

    return _SAFE_NAME.sub("-", value).strip("-._")


def _utc_timestamp() -> str:
    """Return one readable UTC timestamp with millisecond precision.

    Returns
    -------
    str
        One readable UTC timestamp with millisecond precision.

    """

    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _milliseconds(seconds: float) -> float:
    """Round a duration without converting it to text.

    Parameters
    ----------
    seconds: float
        Duration in seconds to round for the stored millisecond value.

    Returns
    -------
    float
        Seconds multiplied by 1000 and rounded to three decimal places.

    """

    return round(seconds * 1000, 3)


def trace_text_preview(text: str) -> str:
    """Return three opening and three closing words for trace inspection.

    Parameters
    ----------
    text: str
        Text to shorten.

    Returns
    -------
    str
        Three opening and three closing words for trace inspection.

    Notes
    -----
    Whitespace is normalized. Text with at most six words is returned in full;
    longer text keeps the first three and last three words separated by an
    ellipsis. This is a display preview, not the exact source text.

    """

    words = text.split()
    if len(words) <= 6:
        return " ".join(words)
    return " ".join([*words[:3], "…", *words[-3:]])


def _progress_checkpoint(event: Mapping[str, object]) -> dict[str, object]:
    """Flatten one sampled progress event for compact inspection.

    Parameters
    ----------
    event: Mapping[str, object]
        Structured event dictionary used for storage or readable projection.

    Returns
    -------
    dict[str, object]
        Compact checkpoint with selected event and progress fields for readable
        output.

    """

    return {**event["data"], **_event_metadata(event)}


_SESSION_TITLES = {
    "trace": "Trace setup and lifecycle",
    "project": "Project and workspace setup",
    "sources": "Reading, extracting, and chunking sources",
    "indexing": "Loading models, embedding, and saving indexes",
    CONVERSATION_SESSION_CATEGORY: CONVERSATION_SESSION_TITLE,
    "runtime": "Runtime output and errors",
}

_SESSION_ORDER = {
    "trace": 1,
    "project": 2,
    "sources": 3,
    "indexing": 4,
    CONVERSATION_SESSION_CATEGORY: 5,
    "runtime": 6,
}

_TURN_STAGE_TITLES = {
    "question": "Question and effective settings",
    "embedding": "Embedding the question",
    "retrieval": "Retrieving and ranking evidence",
    "llm_input": "Exact input for one LLM call",
    "generation": "One LLM call, exact output, and saved checkpoint",
}


def _numbered_record_offset(
    records: Mapping[str, object], pattern: str
) -> int:
    """Find the highest saved number in a readable record mapping.

    Parameters
    ----------
    records: Mapping[str, object]
        Saved turns or operations of a conversation.
    pattern: str
        Internal regular expression matching an entire record key. Its first
        capture group must contain the decimal number, for example
        ``r"turn_([0-9]+)"`` for readable turns.

    Returns
    -------
    int
        Highest matching number, or ``0`` when no numbered keys are present.
        Other keys are ignored.

    Notes
    -----
    Use the highest matching number rather than the number of records:
    numbering can contain gaps, and keys can exceed the usual numeric
    padding. The result is captured once per logger so repeated writes use
    a fixed offset.

    """

    numbers = (
        int(match.group(1)) for key in records
        if (match := re.fullmatch(pattern, key)) is not None
    )
    return max(numbers, default=0)


def _format_saved_records(sessions: dict[str, object]) -> None:
    """Replace the records of earlier runs by their text.

    Parameters
    ----------
    sessions: dict[str, object]
        Saved sessions of a conversation. Their turns, operations and
        progress checkpoints never change, whatever they contain.

    """

    for session in sessions.values():
        if not isinstance(session, dict):
            continue
        for name in ("turns", "operations", "progress_checkpoints"):
            records = session.get(name)
            if isinstance(records, dict):
                for key, record in records.items():
                    records[key] = JSONText(record, 4)


def _is_conversation_event(event: Mapping[str, object]) -> bool:
    """Return whether an event belongs to the active conversation.

    Parameters
    ----------
    event: Mapping[str, object]
        Structured trace event to classify.

    Returns
    -------
    bool
        ``True`` for turn-associated events and conversation-level events.

    Notes
    -----
    A string ``turn_id`` is authoritative because turn events can use event
    names routed to several readable stages. Events without a turn identifier
    are conversation-specific only when their event-name prefix routes to the
    conversation session.

    """

    if isinstance(event.get("turn_id"), str):
        return True
    return _event_session(event["event_type"]) == (
        CONVERSATION_SESSION_CATEGORY
    )


def _readable_sessions(
    events: list[dict[str, object]],
    progress: list[dict[str, object]],
    *,
    turn_offset: int = 0,
    conversation_operation_offset: int = 0,
) -> dict[str, object]:
    """Group compact events under names that remain useful when folded.

    Parameters
    ----------
    events: list[dict[str, object]]
        Ordered non-progress trace events for the current logger run.
    progress: list[dict[str, object]]
        Sampled progress-checkpoint dictionaries to place beside their
        operations.
    turn_offset: int, optional
        Highest saved readable-turn number. New turns start at the next number.
        Defaults to ``0`` for a fresh trace.
    conversation_operation_offset: int, optional
        Highest saved conversation-level operation number. Applies only to
        conversation events without a turn identifier, not to operations inside
        a turn or another session category. Defaults to ``0``.

    Returns
    -------
    dict[str, object]
        Ordered mapping of readable session categories, operations, numbered
        turns/stages, and progress checkpoints.

    Notes
    -----
    Offsets are supplied from a fixed saved-session baseline. The helper
    builds only this run's projection; its caller merges that projection with
    saved sessions. Turn identifiers are grouped in first-seen order within
    this run. Repeated or interleaved events use their own assigned number
    when naming the turn, even after another turn begins.

    """

    sessions: dict[str, dict[str, object]] = {}
    span_nodes: dict[str, dict[str, object]] = {}
    turn_numbers: dict[str, int] = {}
    turn_count = turn_offset
    for event in events:
        operation_offset = 0
        event_type = event["event_type"]
        turn_id = event.get("turn_id")
        if isinstance(turn_id, str):
            session = _session_bucket(sessions, CONVERSATION_SESSION_CATEGORY)
            turns = session.setdefault("turns", {})
            if turn_id not in turn_numbers:
                turn_count += 1
                turn_numbers[turn_id] = turn_count
            turn_number = turn_numbers[turn_id]
            turn_key = f"turn_{turn_number:04d}"
            turn = turns.setdefault(
                turn_key,
                {
                    "title": _turn_title(event, turn_number),
                    "turn_id": turn_id,
                    "stages": {},
                },
            )
            if event_type == "turn.started":
                turn["title"] = _turn_title(event, turn_number)
            stage_name = _turn_stage(event_type)
            stage_key = _numbered_key(
                list(_TURN_STAGE_TITLES).index(stage_name) + 1,
                stage_name,
            )
            stage = turn["stages"].setdefault(
                stage_key,
                {
                    "title": _TURN_STAGE_TITLES[stage_name],
                    "operations": {},
                },
            )
            operations = stage["operations"]
        else:
            category = _event_session(event_type)
            session = _session_bucket(sessions, category)
            operations = session.setdefault("operations", {})
            if category == CONVERSATION_SESSION_CATEGORY:
                operation_offset = conversation_operation_offset
        _append_readable_operation(
            operations, event, span_nodes, offset=operation_offset,
        )

    for session in sessions.values():
        for turn in session.get("turns", {}).values():
            turn["stages"] = dict(sorted(turn["stages"].items()))

    for checkpoint in progress:
        category = _progress_session(str(checkpoint.get("stage", "")))
        session = _session_bucket(sessions, category)
        checkpoints = session.setdefault("progress_checkpoints", {})
        number = len(checkpoints) + 1
        percent = checkpoint.get("percent")
        label = (
            f"{percent:g}_percent" if isinstance(percent, float) else "update"
        )
        checkpoints[_numbered_key(number, label)] = checkpoint

    return dict(
        sorted(
            sessions.items(),
            key=lambda item: _SESSION_ORDER[item[1]["category"]],
        )
    )


def _session_bucket(
    sessions: dict[str, dict[str, object]],
    category: str,
) -> dict[str, object]:
    """Return one consistently named top-level session.

    Parameters
    ----------
    sessions: dict[str, dict[str, object]]
        Mutable readable-session mapping indexed by ordered category names.
    category: str
        Recognized top-level trace category used by the session-order and title
        tables.

    Returns
    -------
    dict[str, object]
        One consistently named top-level session.

    Notes
    -----
    Mutates sessions by creating the category bucket when absent. Category must
    exist in the configured title/order tables.

    """

    key = _numbered_key(_SESSION_ORDER[category], category)
    return sessions.setdefault(
        key,
        {
            "title": _SESSION_TITLES[category],
            "category": category,
        },
    )


def _append_readable_operation(
    operations: dict[str, object],
    event: dict[str, object],
    span_nodes: dict[str, dict[str, object]],
    *,
    offset: int = 0,
) -> None:
    """Add one compact event, merging span start and finish records.

    Parameters
    ----------
    operations: dict[str, object]
        Readable operation mapping whose keys already identify stored entries.
    event: dict[str, object]
        Structured event dictionary used for storage or readable projection.
    span_nodes: dict[str, dict[str, object]]
        Mutable mapping from span identifiers to readable operations, used to
        merge lifecycle events within the current logger run.
    offset: int, optional
        Number of the last operation reserved by an earlier logger run in this
        group. Defaults to ``0``. The supplied operations contain only records
        from the current run.

    Notes
    -----
    Mutates operations and span_nodes. A recognized span start creates a node;
    completion/failure updates the existing node rather than appending a full
    duplicate lifecycle record.

    """

    event_type = event["event_type"]
    span_id = event.get("span_id")
    lifecycle = event_type.rsplit(".", 1)[-1]
    if (
        isinstance(span_id, str)
        and "started_elapsed_ms" in event
        and lifecycle in {"started", "completed", "failed"}
    ):
        base = event_type.rsplit(".", 1)[0]
        node = span_nodes.get(span_id)
        if lifecycle == "started" and node is None:
            node = _compact_event(event)
            key = _unique_operation_key(operations, base, offset=offset)
            operations[key] = node
            span_nodes[span_id] = node
            summary = node["event"]
            summary["started_status"] = summary["status"]
            summary["status"] = "running"
            return
        if (
            lifecycle != "started"
            and node is not None
            and node["event"]["event_type"] == f"{base}.started"
            and "completion" not in node
        ):
            summary = node["event"]
            summary["finished_at_utc"] = event["timestamp_utc"]
            summary["status"] = lifecycle
            node["completion"] = _event_metadata(event)
            if "duration_ms" in event:
                timing = node.setdefault("timing", {})
                timing["operation_duration_ms"] = event["duration_ms"]
            if event["data"]:
                node["result"] = event["data"]
            return

    key = _unique_operation_key(operations, event_type, offset=offset)
    operations[key] = _compact_event(event)


def _event_metadata(event: Mapping[str, object]) -> dict[str, object]:
    """Retain the ordering, identity, and correlation fields of an event.

    Parameters
    ----------
    event: Mapping[str, object]
        Structured trace event.

    Returns
    -------
    dict[str, object]
        Metadata sufficient to identify and order the original event.

    """

    fields = (
        "sequence", "timestamp_utc", "elapsed_ms", "trace_id", "event_id",
        "event_type", "component", "status", "turn_id", "span_id",
        "parent_span_id", "started_elapsed_ms", "duration_ms",
    )
    return {field: event[field] for field in fields if field in event}


def _compact_event(event: Mapping[str, object]) -> dict[str, object]:
    """Retain event metadata within the readable hierarchy.

    Parameters
    ----------
    event: Mapping[str, object]
        Structured event dictionary used for storage or readable projection.

    Returns
    -------
    dict[str, object]
        Readable dictionary of event status/identity, timing, nonredundant
        details, and resolved artifact content.

    """

    compact: dict[str, object] = {"event": _event_metadata(event)}
    duration = event.get("duration_ms")
    if duration is not None:
        compact["timing"] = {"operation_duration_ms": duration}
    details = {
        field: value for field, value in event["data"].items()
        # The duration of the operation itself is under "timing" already.
        if not (
            duration is not None
            and field.endswith("_duration_ms")
            and isinstance(value, (int, float))
            and round(float(value), 3) == duration
        )
    }
    if details:
        compact["details"] = details
    if "artifact_content" in event:
        compact["exact_content"] = event["artifact_content"]
    return compact


def _unique_operation_key(
    operations: Mapping[str, object],
    event_type: str,
    *,
    offset: int = 0,
) -> str:
    """Return a numbered operation name that is readable when collapsed.

    Parameters
    ----------
    operations: Mapping[str, object]
        Sequentially generated operation records for the current logger run.
        Previously saved records are not included in this mapping.
    event_type: str
        Nonblank machine-readable operation/event name, conventionally
        dot-separated.
    offset: int, optional
        Highest operation number reserved by a previously saved group.
        Defaults to ``0``.

    Returns
    -------
    str
        Next operation key after the reserved offset and current-run records.

    """

    number = offset + len(operations) + 1
    return _numbered_key(number, event_type.replace(".", "_"))


def _numbered_key(number: int, name: str) -> str:
    """Create a stable JSON key with a visible order and title.

    Parameters
    ----------
    number: int
        One-based display order or turn number supplied by the grouping code.
    name: str
        Human-readable artifact or operation label normalized for the stored
        key.

    Returns
    -------
    str
        Two-digit-minimum order prefix followed by a lowercase sanitized title,
        using item when no title characters remain.

    """

    clean = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return f"{number:02d}_{clean or 'item'}"


def _turn_title(event: Mapping[str, object], number: int) -> str:
    """Name a conversation turn from its exact question when available.

    Parameters
    ----------
    event: Mapping[str, object]
        Structured event dictionary used for storage or readable projection.
    number: int
        One-based display order or turn number supplied by the grouping code.

    Returns
    -------
    str
        Human-readable title derived from event question text when present,
        otherwise a numbered turn label.

    """

    question = event["data"].get("question")
    if isinstance(question, str) and question.strip():
        clean = " ".join(question.split())
        return f"Turn {number}: {clean[:100]}"
    return f"Turn {number}"


def _event_session(event_type: str) -> str:
    """Choose the human session containing one non-turn event.

    Parameters
    ----------
    event_type: str
        Nonblank machine-readable operation/event name, conventionally
        dot-separated.

    Returns
    -------
    str
        Recognized category name selected from the event-type prefixes and
        fallback policy.

    """

    if event_type.startswith((
        "project.", "workspace.", "gui.project", "gui.conversation."
    )):
        return "project"
    if event_type.startswith(("source.", "document.")):
        return "sources"
    if event_type.startswith(("index.", "embedding.", "model.")):
        return "indexing"
    if event_type.startswith("conversation."):
        return CONVERSATION_SESSION_CATEGORY
    if event_type.startswith(("trace.", "gui.trace")):
        return "trace"
    return "runtime"


def _turn_stage(event_type: str) -> str:
    """Choose a nested conversation phase for one turn event.

    Parameters
    ----------
    event_type: str
        Nonblank machine-readable operation/event name, conventionally
        dot-separated.

    Returns
    -------
    str
        Recognized conversation-stage name selected from the event-type routing
        rules.

    """

    if event_type.startswith(("embedding.", "query.")):
        return "embedding"
    if event_type.startswith(
        ("retrieval.", "ranking.", "search.", "evidence.")
    ):
        return "retrieval"
    if event_type == TRACE_EVENT_LLM_CALL_INPUT:
        return "llm_input"
    if event_type.startswith("llm.call") or event_type == (
        "state.checkpoint.committed"
    ):
        return "generation"
    return "question"


def _progress_session(stage: str) -> str:
    """Place sampled progress beside the operation it describes.

    Parameters
    ----------
    stage: str
        Preparation stage label mapped to a readable session category.

    Returns
    -------
    str
        Top-level category associated with the supplied preparation stage.

    """

    if any(word in stage for word in ("read", "extract", "chunk", "source")):
        return "sources"
    if any(word in stage for word in ("embed", "index", "saving")):
        return "indexing"
    return "project"


def _json_value(value: object) -> object:
    """Convert supported Python objects into trace-serializable values.

    Parameters
    ----------
    value: object
        Python value to convert or package as trace content.

    Returns
    -------
    object
        Converted scalar, mapping, list, or string representation accepted by
        the logger's JSON-writing path.

    Notes
    -----
    Dataclasses and paths are converted, sequences become lists, sets are
    ordered by string representation, and other objects fall back to str.
    Non-finite floats are not rejected; arbitrary object string representations
    need not be deterministic. This conversion is not redaction or strict
    portable JSON validation.

    """

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_value(item) for item in value), key=str)
    return str(value)


def _restrict_permissions(path: Path, mode: int) -> None:
    """Apply private local permissions where the platform supports them.

    Parameters
    ----------
    path: pathlib.Path
        Filesystem path whose permissions should be restricted.
    mode: int
        POSIX-style permission mask passed to chmod, for example 0o600.

    Notes
    -----
    OSError from chmod is ignored, allowing tracing to proceed on platforms
    that cannot apply the requested permission mode. Private permissions are
    therefore best-effort, not a guaranteed protection boundary.

    """

    try:
        path.chmod(mode)
    except OSError:
        pass


def _package_versions() -> dict[str, str | None]:
    """Return versions of packages that can affect a KíLín trace.

    Returns
    -------
    dict[str, str | None]
        Versions of packages that can affect a KíLín trace.

    """

    # The executing checkout may differ from installed distribution metadata.
    import kilin

    names = (
        "huggingface-hub",
        "numpy",
        "pypdf",
        "mlx-lm",
        "mlx-embeddings",
        "torch",
        "transformers",
        "PySide6",
    )
    resolved: dict[str, str | None] = {"kilin": kilin.__version__}
    for name in names:
        try:
            resolved[name] = version(name)
        except PackageNotFoundError:
            resolved[name] = None
    return resolved
