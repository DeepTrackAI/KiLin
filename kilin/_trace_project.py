"""Coordinate project-wide numbering and shared project-trace persistence.

Conversation traces retain their exclusive, long-lived write leases. The
project trace and its small sequence counter instead use short-lived leases:
no process owns the entire workspace for the duration of a conversation.
The counter contains only allocation and recording-health metadata, not a
second copy of any diagnostic event.

Key Features
------------
- **Project-wide sequence allocation**

  Allocate positive, monotonically increasing numbers across logger runs
  and processes, including archived conversations.
- **Shared project trace**

  Publish one logger run's hierarchical sessions without overwriting the
  sessions of another writer.

Module Structure
----------------
- ``TRACE_FORMAT_VERSION`` and ``OPERATION_RECORDING_VERSION``

  Structural trace version and full command-recording contract version.
- ``ProjectTraceSequence``

  Allocate and persist project-wide event numbers.
- ``project_trace_directory``

  Resolve the managed trace directory for a workspace trace.
- ``write_project_trace``

  Update the shared project trace under short-lived ownership.
- ``ProjectTracePublisher``

    Type of the function that publishes the sessions of one run.

- ``project_trace_publication``

  Coordinate a snapshot observation with a single publication lease.
- ``compact_project_configuration`` and ``compact_project_source_snapshot``

  Compare new observations with the latest persisted full snapshots.
- ``compact_project_semantic_snapshot``

  Share exact semantic manifests across supported operation types.

Examples
--------
>>> from pathlib import Path
>>> from tempfile import TemporaryDirectory
>>> from kilin._trace_project import ProjectTraceSequence
>>> with TemporaryDirectory() as directory:
...     counter = ProjectTraceSequence(Path(directory) / "logs" / "traces")
...     assert counter.next() == 1
...     assert counter.next() == 2

"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
import json
from pathlib import Path
from time import monotonic, sleep
from typing import Final, TypeAlias

from kilin.atomic_writes import atomic_write_text
from kilin._paths import is_linked, linked_folder_message
from kilin._trace_json import trace_json_dumps
from kilin._trace_configuration import (
    CONFIGURATION_CONTENT_REFERENCE,
    CONFIGURATION_EVENT,
    configuration_content_bytes,
    configuration_content_reference,
)
from kilin._trace_snapshots import (
    SEMANTIC_SNAPSHOT_EVENTS, SEMANTIC_SNAPSHOT_REFERENCE,
    SEMANTIC_SNAPSHOT_WRITERS,
    SOURCE_SNAPSHOT_REFERENCE, snapshot_bytes, snapshot_reference,
    semantic_snapshot, source_snapshot,
)
from kilin.conversation_ownership import (
    ConversationFileLock,
    ConversationLockedError,
)

__all__ = [
    "TRACE_FORMAT_VERSION",
    "OPERATION_RECORDING_VERSION",
    "ProjectTraceSequence",
    "project_trace_directory",
    "ProjectTracePublisher",
    "compact_project_configuration",
    "compact_project_source_snapshot",
    "compact_project_semantic_snapshot",
    "project_trace_publication",
    "write_project_trace",
]

TRACE_FORMAT_VERSION: Final[int] = 1
# Mark fresh projects recorded with complete engine command provenance.
# Do not stamp existing projects as complete when they are reopened.
OPERATION_RECORDING_VERSION: Final[int] = 1
_SEQUENCE_NAME: Final[str] = ".sequence.json"
_LOCK_TIMEOUT: Final[float] = 5.0
_LOCK_POLL: Final[float] = 0.01

ProjectTracePublisher: TypeAlias = Callable[
    [str, Mapping[str, object], Mapping[str, object]], None
]


def project_trace_directory(
    output_path: Path, project_directory: str | Path | None = None
) -> Path | None:
    """Find the common trace directory for a workspace-owned trace.

    Parameters
    ----------
    output_path: pathlib.Path
        Path of the trace to be written.
    project_directory: str | pathlib.Path | None, optional
        Explicit workspace root, including a reserved project that does not yet
        have its profile. Defaults to ``None``: infer the workspace from its
        logs directory and profile.

    Returns
    -------
    pathlib.Path | None
        Common ``logs/traces`` directory, or None for a standalone logger.

    Raises
    ------
    ValueError
        If an explicit workspace does not own the trace, a managed folder is
        a link or a junction, or the trace is a link.

    """

    path = output_path.expanduser().absolute()
    if project_directory is None:
        root = next(
            (
                parent.parent
                for parent in path.parents
                if parent.name == "logs"
                and (parent.parent / "profile.ini").is_file()
            ),
            None,
        )
        if root is None:
            return None
    else:
        root = Path(project_directory).expanduser().resolve()
    logs = root / "logs"
    directory = logs / "traces"
    for folder in (logs, directory):
        if is_linked(folder):
            raise ValueError(linked_folder_message(folder))
    if path.is_symlink():
        raise ValueError(f"A project trace must not be a link: {path}")
    if not path.resolve().is_relative_to(logs.resolve()):
        raise ValueError("A project trace must stay inside project logs.")
    return directory.resolve()


@contextmanager
def _short_ownership(path: Path) -> Iterator[None]:
    """Acquire a short write lease without changing conversation ownership.

    Parameters
    ----------
    path: pathlib.Path
        Shared project metadata or project trace file.

    Yields
    ------
    None
        The caller may read and atomically replace the protected file.

    Raises
    ------
    OSError
        If ownership cannot be obtained within the bounded wait, or the
        target or its folder is linked.

    Notes
    -----
    Ordinary publication and sequence allocation take separate leases.
    Compactable observations may reserve a sequence while holding the
    project publication lease; no path holds the sequence lease while
    acquiring the project lease. The lock companion is never removed.

    """

    if is_linked(path.parent):
        raise OSError(linked_folder_message(path.parent))
    if path.is_symlink():
        raise OSError(f"Shared trace path cannot be a link: {path}")
    owner = ConversationFileLock(path)
    deadline = monotonic() + _LOCK_TIMEOUT
    while True:
        try:
            owner.acquire()
        except ConversationLockedError as error:
            if monotonic() >= deadline:
                raise OSError(
                    f"Timed out locking trace file: {path}"
                ) from error
            sleep(_LOCK_POLL)
        else:
            break
    try:
        if path.is_symlink():
            raise OSError(f"Shared trace path cannot be a link: {path}")
        yield
    finally:
        owner.release()


def _read_object(path: Path) -> dict[str, object]:
    """Read a JSON object without silently replacing malformed data.

    Parameters
    ----------
    path: pathlib.Path
        Existing regular JSON file.

    Returns
    -------
    dict[str, object]
        Decoded object.

    Raises
    ------
    OSError
        If the file is not readable or its JSON is not an object.

    """

    if path.is_symlink() or not path.is_file():
        raise OSError(f"Invalid project trace file: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as error:
        raise OSError(f"Invalid project trace JSON: {path}") from error
    if not isinstance(value, dict):
        raise OSError(f"Invalid project trace JSON: {path}")
    return value


def _raise_scan_error(error: OSError) -> None:
    """Abort history discovery when a directory cannot be inspected.

    Parameters
    ----------
    error: OSError
        Directory traversal failure reported by ``Path.walk``.

    Raises
    ------
    OSError
        The original failure; inaccessible history is not absent history.

    """

    raise error


class ProjectTraceSequence:
    """Allocate a shared event number for a workspace trace.

    Parameters
    ----------
    directory: pathlib.Path
        Managed ``logs/traces`` directory of a single workspace.

    Methods
    -------
    next()
        Persist and return the next event number.
    mark_incomplete()
        Persist a recording-health flag after an optional trace failure.

    Notes
    -----
    The high-water mark is allocated before the event is published. Gaps
    may therefore identify failed or unflushed writes; allocated numbers
    are never reused. Counter corruption is not repaired automatically.
    The counter is small and does not contain event payloads.

    """

    def __init__(self, directory: Path) -> None:
        """Remember the shared metadata path without writing it.

        Parameters
        ----------
        directory: pathlib.Path
            Managed trace directory of a single workspace.

        """

        self.path = directory / _SEQUENCE_NAME

    def _read(self) -> dict[str, object]:
        """Read the counter under ownership, or initialize a new one.

        Returns
        -------
        dict[str, object]
            Validated counter and recording-health metadata.

        Raises
        ------
        OSError
            If the counter is malformed or missing for a versioned project.

        Notes
        -----
        Missing-counter discovery recognizes project-numbered records under
        any supported JSON filename. Canonical trace names remain strict;
        malformed unrelated JSON is ignored. Unreadable or linked candidates
        and history directories cannot establish that history is absent, so
        they block initialization. The history is not scanned if there is a
        counter.

        """

        if not self.path.exists():
            # Never use numbers again if the counter disappeared. Only a trace
            # with project-wide numbers shows that there was one.
            logs = self.path.parent.parent
            if is_linked(logs):
                raise OSError(linked_folder_message(logs))
            for folder, directories, files in logs.walk(
                on_error=_raise_scan_error, follow_symlinks=False
            ):
                for name in directories + files:
                    candidate = folder / name
                    linked = is_linked(candidate)
                    if linked and candidate.is_dir():
                        raise OSError(linked_folder_message(candidate))
                    if candidate.suffix.lower() != ".json":
                        continue
                    if linked:
                        raise OSError(f"Linked trace file: {candidate}")
                    if candidate.name == "project.json" or (
                        candidate.name.startswith("conversation_")
                    ):
                        payload = _read_object(candidate)
                    else:
                        if not candidate.is_file():
                            continue
                        try:
                            payload = json.loads(
                                candidate.read_text(encoding="utf-8")
                            )
                        except (ValueError, UnicodeError):
                            # Unrelated logs need not be trace objects.
                            continue
                        if not isinstance(payload, dict):
                            continue
                    if payload.get("sequence_scope") == "project":
                        raise OSError(
                            "Project trace sequence counter is missing."
                        )
            return {
                "format_version": TRACE_FORMAT_VERSION,
                "last_sequence": 0,
                "incomplete": False,
            }
        state = _read_object(self.path)
        if (
            set(state) != {"format_version", "last_sequence", "incomplete"}
            or type(state["format_version"]) is not int
            or state["format_version"] != TRACE_FORMAT_VERSION
            or type(state["last_sequence"]) is not int
            or state["last_sequence"] < 0
            or type(state["incomplete"]) is not bool
        ):
            raise OSError("Invalid project trace sequence counter.")
        return state

    def next(self) -> int:
        """Reserve the next project-wide event number durably.

        Returns
        -------
        int
            Newly reserved positive sequence number.

        """

        with _short_ownership(self.path):
            state = self._read()
            number = int(state["last_sequence"]) + 1
            state["last_sequence"] = number
            atomic_write_text(self.path, json.dumps(state) + "\n")
            return number

    def mark_incomplete(self) -> None:
        """Record that at least one optional diagnostic write failed."""

        with _short_ownership(self.path):
            state = self._read()
            state["incomplete"] = True
            atomic_write_text(self.path, json.dumps(state) + "\n")


def compact_project_configuration(
    previous: Mapping[str, object], configuration: dict, sequence: int,
) -> dict:
    """Compare a configuration with the latest published complete snapshot.

    Parameters
    ----------
    previous: Mapping[str, object]
        Shared project trace read under the current publication lease.
    configuration: dict
        Complete JSON-ready effective configuration for the new event.
    sequence: int
        Newly reserved sequence number of the current observation.

    Returns
    -------
    dict
        Original full configuration or a direct reference to the latest
        configuration with identical path-independent content. Keep the
        exact current path inline whether or not it has changed. Ineligible
        or ambiguous history is not used for compaction.

    Notes
    -----
    Inspect only project-level operation nodes, not arbitrary event payloads.
    Session names are not chronological across logger runs, so compare
    sequence numbers. No disk reads or writes are performed here.

    """

    latest = _latest_full_record(
        previous, frozenset({CONFIGURATION_EVENT}), sequence,
        (CONFIGURATION_CONTENT_REFERENCE,),
    )
    if latest is None:
        return configuration
    try:
        content = configuration_content_bytes(configuration)
        if content != configuration_content_bytes(latest[2]):
            return configuration
        compact = configuration_content_reference(
            latest[0], content, configuration["behavior"]["project"]
        )
        if len(snapshot_bytes(compact)) >= len(snapshot_bytes(configuration)):
            return configuration
    except (ValueError, TypeError, RecursionError):
        # Keep full evidence rather than guessing when a configuration
        # cannot be compared. Inspection still validates the history.
        return configuration
    return compact


def _latest_full_record(
    previous: Mapping[str, object], event_types: frozenset[str],
    sequence: int, reference_fields: tuple[str, ...],
) -> tuple[int, str, dict] | None:
    """Find the latest full snapshot without traversing arbitrary payloads.

    Parameters
    ----------
    previous: Mapping[str, object]
        Project trace read under the current publication lease.
    event_types: frozenset[str]
        Event types sharing this snapshot's namespace.
    sequence: int
        New allocation under the project publication lease.
    reference_fields: tuple[str, ...]
        Reserved reference markers. Compact nodes never become targets.

    Returns
    -------
    tuple[int, str, dict] | None
        Number, event type and details of the latest full record. None if
        there is none, if that one was not completed, or if the numbers of
        such records are not usable.

    Notes
    -----
    The latest full record counts even if its operation failed or its
    details are invalid. An earlier one is never used instead: the new
    record is then stored in full.

    """

    latest = None
    seen = set()
    sessions = previous.get("sessions", {})
    if not isinstance(sessions, dict):
        return None
    for session in sessions.values():
        if not isinstance(session, dict):
            return None
        operations = session.get("operations", {})
        if not isinstance(operations, dict):
            return None
        for node in operations.values():
            if not isinstance(node, dict):
                continue
            event = node.get("event")
            if (not isinstance(event, dict)
                    or event.get("event_type") not in event_types):
                continue
            number = event.get("sequence")
            payload = node.get("details", {})
            if (type(number) is not int or not 0 < number < sequence
                    or number in seen or not isinstance(payload, dict)
                    or "turn_id" in event):
                return None
            seen.add(number)
            if any(key in payload for key in reference_fields):
                continue
            if latest is None or number > latest[0]:
                latest = (number, event, payload)
    if latest is None or latest[1].get("status") != "completed":
        return None
    return latest[0], latest[1]["event_type"], latest[2]


def _with_reference(
    event_type: str, details: dict, latest: tuple[int, str, dict] | None,
    key: str, snapshot_of: Callable[[str, Mapping[str, object]], dict],
) -> dict:
    """Replace a snapshot by a reference if the latest full record has it too.

    Parameters
    ----------
    event_type: str
        Type of the new event.
    details: dict
        Full details of the new event.
    latest: tuple[int, str, dict] | None
        Result of ``_latest_full_record``.
    key: str
        Name of the reference in the details.
    snapshot_of: Callable[[str, Mapping[str, object]], dict]
        Returns the fields of the snapshot from an event type and details,
        and raises ``ValueError`` if they are not complete.

    Returns
    -------
    dict
        The details as they are, or with the reference instead of the
        snapshot if this is shorter.

    """

    if latest is None:
        return details
    number, latest_type, latest_details = latest
    try:
        snapshot = snapshot_of(event_type, details)
        encoded = snapshot_bytes(snapshot)
        if encoded != snapshot_bytes(snapshot_of(latest_type, latest_details)):
            return details
        reference = snapshot_reference(key, number, encoded)
        if len(snapshot_bytes(reference)) >= len(encoded):
            return details
    except (ValueError, TypeError, RecursionError):
        return details
    return {**{field: value for field, value in details.items()
               if field not in snapshot}, **reference}


def compact_project_source_snapshot(
    previous: Mapping[str, object], event_type: str, details: dict,
    sequence: int,
) -> dict:
    """Replace unchanged source snapshot fields with a direct reference.

    Parameters
    ----------
    previous: Mapping[str, object]
        Project trace read under the current publication lease.
    event_type: str
        Source observation type. References never cross event types.
    details: dict
        New complete JSON-ready observation.
    sequence: int
        Newly allocated sequence under the publication lease.

    Returns
    -------
    dict
        Full observation or smaller compact observation with all independent
        fields intact. Invalid full observations reset the candidate.

    """

    latest = _latest_full_record(
        previous, frozenset({event_type}), sequence,
        (SOURCE_SNAPSHOT_REFERENCE,),
    )
    return _with_reference(
        event_type, details, latest, SOURCE_SNAPSHOT_REFERENCE,
        source_snapshot,
    )


def compact_project_semantic_snapshot(
    previous: Mapping[str, object], event_type: str, details: dict,
    sequence: int,
) -> dict:
    """Share a semantic manifest without eliding an operation or its result.

    Parameters
    ----------
    previous: Mapping[str, object]
        Project trace read under the current publication lease.
    event_type: str
        Supported semantic commit, reconciliation or application event.
    details: dict
        Full JSON-ready event details, including its operation context.
    sequence: int
        Newly allocated sequence number under the same publication lease.

    Returns
    -------
    dict
        Original details or a smaller representation referencing the latest
        raw full semantic manifest. No historical event is rewritten.

    """

    if event_type not in SEMANTIC_SNAPSHOT_WRITERS:
        return details
    latest = _latest_full_record(
        previous, SEMANTIC_SNAPSHOT_EVENTS, sequence,
        (SOURCE_SNAPSHOT_REFERENCE, SEMANTIC_SNAPSHOT_REFERENCE),
    )
    return _with_reference(
        event_type, details, latest, SEMANTIC_SNAPSHOT_REFERENCE,
        semantic_snapshot,
    )


@contextmanager
def project_trace_publication(
    path: Path,
) -> Iterator[tuple[dict, ProjectTracePublisher]]:
    """Read and publish a shared project trace under one ownership lease.

    Parameters
    ----------
    path: pathlib.Path
        Shared ``project.json`` trace path.

    Yields
    ------
    tuple[dict, ProjectTracePublisher]
        Persisted trace (empty on first publication) and a publisher for one
        logger run. The publisher is used only within this context.

    Raises
    ------
    OSError
        If the lease cannot be obtained, or the saved trace is not a project
        trace of this format.

    Notes
    -----
    Compactable observations reserve their sequence and choose their payload
    inside this context. This prevents another snapshot writer from
    publishing an intervening full snapshot. Other operations continue to
    allocate numbers before separately acquiring the publication lease.

    """

    with _short_ownership(path):
        previous = {}
        if path.exists():
            previous = _read_object(path)
            if (
                type(previous.get("trace_format_version")) is not int
                or previous["trace_format_version"] != TRACE_FORMAT_VERSION
                or previous.get("trace_scope") != "project"
                or previous.get("sequence_scope") != "project"
                or not isinstance(previous.get("sessions"), dict)
            ):
                raise OSError("Invalid shared project trace format.")

        def publish(
            trace_id: str,
            sessions: Mapping[str, object],
            metadata: Mapping[str, object],
        ) -> None:
            """Merge this run and atomically replace the owned project trace.

            Parameters
            ----------
            trace_id: str
                Unique identifier of the publishing logger run.
            sessions: Mapping[str, object]
                Current hierarchical sessions of that run.
            metadata: Mapping[str, object]
                Trace header and current run's event counts.

            Raises
            ------
            ValueError
                If the trace header has another format version.

            """

            if (type(metadata.get("trace_format_version")) is not int
                    or metadata["trace_format_version"]
                    != TRACE_FORMAT_VERSION):
                raise ValueError("Unsupported project trace format version.")
            saved = dict(previous.get("sessions", {}))
            # Preserve other runs, including their full snapshots.
            for key, value in sessions.items():
                saved[f"{key}_{trace_id}"] = value
            payload = {
                **metadata,
                "trace_incomplete": bool(
                    metadata.get("trace_incomplete")
                    or previous.get("trace_incomplete")
                ),
                "sessions": dict(sorted(saved.items())),
            }
            atomic_write_text(
                path, trace_json_dumps(payload) + "\n"
            )

        yield previous, publish


def write_project_trace(
    path: Path,
    trace_id: str,
    sessions: Mapping[str, object],
    metadata: Mapping[str, object],
) -> None:
    """Publish one run's hierarchical project-trace projection.

    Parameters
    ----------
    path: pathlib.Path
        Shared ``project.json`` trace path.
    trace_id: str
        Unique identifier of this logger run.
    sessions: Mapping[str, object]
        Hierarchical sessions projected from this run's events.
    metadata: Mapping[str, object]
        Trace header including the current run's event counts.

    Notes
    -----
    Stable run-specific session keys allow each writer to replace its own
    projection while preserving other writers' sessions. Read, validation,
    merge and atomic publication use one short lease. The project trace
    never contains a resumable conversation checkpoint.

    """

    with project_trace_publication(path) as (_, publish):
        publish(trace_id, sessions, metadata)
