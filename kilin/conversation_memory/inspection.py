"""Inspect active conversation messages without embedding or indexing.

The settings interface needs to show excluded messages even after they have
been removed from the derived memory index. This read-only core service
therefore inspects active conversation checkpoints and authoritative feedback,
applying the same policy as indexing without changing any saved file.

Key Features
------------

- **Complete, paged inventory**

    Inspect eligible and excluded questions and answers, including branches.

- **Explicit policy status**

    Distinguish user exclusion, Dislike, and effective indexing eligibility.

Module Structure
----------------

- ``MemoryMessagePage``

    One page of messages with their status.

- ``inspect_memory_messages``

    Read and page project-owned messages for a headless API or GUI.

- ``read_memory_summaries``

    Fetch current full answer summaries from registered conversation traces.

Examples
--------
>>> from kilin.conversation_memory.inspection import inspect_memory_messages

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY,
    conversation_state,
    read_conversation_json,
)
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.index import (
    _eligible, _manifest, _saved_messages,
)
from kilin.conversation_memory.models import require_turn_uuid
from kilin.conversations import ConversationStore
from kilin.project_type import ProjectType

__all__ = [
    "MemoryMessagePage", "inspect_memory_messages", "read_memory_summaries",
]


@dataclass(frozen=True, slots=True)
class MemoryMessagePage:
    """An authoritative read-only page of saved message metadata.

    Attributes
    ----------
    revision: str
        Optimistic revision for feedback changes.
    total: int
        Total distinct active question and answer messages.
    messages: tuple[dict[str, object], ...]
        Current page, latest message first. Each one has ``turn_uuid``,
        ``role``, ``timestamp``, ``conversation_id``, ``conversation_name``,
        ``turn_number``, the ratings ``saved``, ``reaction`` and
        ``excluded``, a ``preview`` of at most 180 characters on one line,
        and a ``status``: ``excluded`` or ``disliked`` by the user,
        ``eligible``, or ``policy`` if the project settings leave it out.

    """

    revision: str
    total: int
    messages: tuple[dict[str, object], ...]


def inspect_memory_messages(
    project_directory: str | Path,
    config: ProjectType,
    *,
    offset: int = 0,
    limit: int = 100,
) -> MemoryMessagePage:
    """Inspect recent active messages, including those explicitly excluded.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Owning workspace, not its source folder.
    config: ProjectType
        Effective validated project/intent memory policy.
    offset: int, optional
        Number of records to skip, default 0.
    limit: int, optional
        Page size from 1 to 200, default 100.

    Returns
    -------
    MemoryMessagePage
        Feedback revision and a page of messages.

    Raises
    ------
    ValueError
        If pagination, the feedback or an active checkpoint is malformed.
    OSError
        If a file cannot be read.

    Notes
    -----
    The inventory does not tell the model about excluded content. An
    ``eligible`` status means the next synchronization would index it;
    this inspection never requests embeddings or rebuilds indexes. A turn
    that was replaced by a regenerated answer is not listed: there is nothing
    to include or exclude.

    """

    if (type(offset) is not int or offset < 0
            or type(limit) is not int or not 1 <= limit <= 200):
        raise ValueError("Memory pagination values are invalid.")
    root = Path(project_directory).resolve()
    feedback = FeedbackStore(root).load()
    seen: dict[tuple[str, str], dict[str, object]] = {}
    originals: dict[tuple[str, str], tuple[str, str]] = {}
    for message in _saved_messages(root, _manifest(root)):
        key = (message.turn_uuid, message.role)
        content = (message.text, message.timestamp)
        if originals.setdefault(key, content) != content:
            raise ValueError("Branches disagree on an inherited memory turn.")
        if key in seen:
            continue
        rating = feedback.get(*key)
        eligible, _ = _eligible(message, config, feedback)
        state = (
            "excluded" if rating.excluded else
            "disliked" if rating.reaction == "disliked" else
            "eligible" if config.conversation_memory.enabled
            and eligible else "policy"
        )
        seen[key] = {
            "turn_uuid": message.turn_uuid,
            "role": message.role,
            "preview": " ".join(message.text.split())[:180],
            "timestamp": message.timestamp,
            "conversation_id": message.conversation_id,
            "conversation_name": message.conversation_name,
            "turn_number": message.turn_number,
            "status": state,
            "saved": rating.saved,
            "reaction": rating.reaction,
            "excluded": rating.excluded,
        }
    ordered = sorted(
        seen.values(),
        key=lambda item: (
            item["timestamp"], item["turn_uuid"], item["role"]
        ),
        reverse=True,
    )
    return MemoryMessagePage(
        feedback.revision, len(ordered),
        tuple(ordered[offset:offset + limit]),
    )


def _trace_operations(
    trace_turn: object, stage: str,
) -> dict[str, object]:
    """Read a diagnostic stage's operations without requiring completeness.

    Parameters
    ----------
    trace_turn: object
        One grouped diagnostic turn, potentially incomplete.
    stage: str
        Canonical readable stage key.

    Returns
    -------
    dict[str, object]
        Operations in the stage, or an empty mapping if unavailable.

    """

    stages = (
        trace_turn.get("stages") if isinstance(trace_turn, dict) else None
    )
    group = stages.get(stage) if isinstance(stages, dict) else None
    operations = group.get("operations") if isinstance(group, dict) else None
    return operations if isinstance(operations, dict) else {}


def _trace_answer_summaries(
    payload: dict[str, object],
) -> dict[str, str]:
    """Associate full diagnostic summaries with committed turn identities.

    Parameters
    ----------
    payload: dict[str, object]
        Entire conversation trace, including grouped diagnostic operations.
        ``conversation_state`` has accepted its conversation session.

    Returns
    -------
    dict[str, str]
        Summaries keyed by unambiguously committed conversation turn UUID,
        including deliberately emptied summaries. Missing or ambiguous
        associations are omitted so the caller can use saved representations.

    Notes
    -----
    Diagnostic turn numbers also count failed attempts and need not match
    saved turn positions, especially in branches or after reopening a file.
    Only a completed checkpoint event establishes a diagnostic association.

    """

    summaries: dict[str, str] = {}
    seen: set[str] = set()
    session = payload["sessions"][CONVERSATION_SESSION_KEY]
    for trace_turn in session["turns"].values():
        identifiers: list[str] = []
        generation = _trace_operations(trace_turn, "05_generation")
        for operation in generation.values():
            if not isinstance(operation, dict):
                continue
            event = operation.get("event")
            details = operation.get("details")
            if (not isinstance(event, dict)
                    or event.get("event_type") != (
                        "state.checkpoint.committed"
                    )
                    or event.get("status") != "completed"
                    or not isinstance(details, dict)
                    or details.get("immutable_state_saved") is not True):
                continue
            identifier = details.get("conversation_turn_uuid")
            if isinstance(identifier, str):
                identifiers.append(identifier)
        # A diagnostic turn must identify exactly one committed answer.
        # Conflicting or repeated associations must not choose a summary.
        for identifier in identifiers:
            if identifier in seen or len(identifiers) != 1:
                summaries.pop(identifier, None)
            else:
                operations = _trace_operations(trace_turn, "01_question")
                for key, operation in reversed(list(operations.items())):
                    if not key.endswith("_conversation_turn_representation"):
                        continue
                    details = operation.get("details", {}) if isinstance(
                        operation, dict
                    ) else {}
                    if isinstance(details, dict) and isinstance(
                        details.get("summary"), str
                    ):
                        summaries[identifier] = details["summary"]
                        break
            seen.add(identifier)
    return summaries


def read_memory_summaries(
    store: ConversationStore, references: object,
) -> list[dict[str, str]]:
    """Read current memory labels directly from active conversation traces.

    Parameters
    ----------
    store: ConversationStore
        Store whose already registered conversations constrain trace access.
    references: object
        At most 100 dictionaries with ``turn_uuid``, ``role`` and at most 20
        ``origins``, each with a ``conversation_id`` and the one-based
        ``turn_number``. An origin that does not have this turn is skipped.

    Returns
    -------
    list[dict[str, str]]
        One entry per accessible message, with ``turn_uuid``, ``role`` and
        untruncated ``text``. Question text comes from the checkpoint;
        answer summaries prefer the representation associated with the
        committed turn UUID in the trace.

    Raises
    ------
    ValueError
        If the request has an unsupported structure or message identity, or
        a conversation file is invalid.
    OSError
        If a conversation file cannot be read.

    Notes
    -----
    A trace is read on every invocation, without embedding or model calls.
    Diagnostic associations are resolved once per trace during the request.
    Inherited branch checkpoints and incomplete recordings can lack an
    unambiguous association; the saved compact representation then supplies
    the available summary. No summary is persisted in another cache.

    """

    if not isinstance(references, list) or len(references) > 100:
        raise ValueError("Invalid memory summary request.")
    available = {item.conversation_id for item in store.conversations()}
    snapshots: dict[str, dict[str, object] | None] = {}
    trace_summaries: dict[str, dict[str, str]] = {}
    results: list[dict[str, str]] = []
    for reference in references:
        if not isinstance(reference, dict) or set(reference) != {
            "turn_uuid", "role", "origins",
        }:
            raise ValueError("Invalid memory summary reference.")
        identifier = require_turn_uuid(reference["turn_uuid"])
        role = reference["role"]
        origins = reference["origins"]
        if (role not in ("user", "assistant")
                or not isinstance(origins, list) or len(origins) > 20):
            raise ValueError("Invalid memory summary reference.")
        fallback = ""
        current: str | None = None
        for origin in origins:
            if not isinstance(origin, dict) or set(origin) != {
                "conversation_id", "turn_number",
            }:
                raise ValueError("Invalid memory summary origin.")
            name = origin["conversation_id"]
            number = origin["turn_number"]
            if (not isinstance(name, str) or not name
                    or type(number) is not int or number < 1):
                raise ValueError("Invalid memory summary origin.")
            if name not in available:
                continue
            if name not in snapshots:
                path = store.state_path(name)
                if path.is_symlink() or not path.is_file():
                    snapshots[name] = None
                else:
                    snapshots[name] = read_conversation_json(
                        path.read_text(encoding="utf-8")
                    )
            payload = snapshots[name]
            if payload is None:
                continue
            turns = conversation_state(payload).get("turns", [])
            if (number > len(turns) or identifier
                    != turns[number - 1]["conversation_turn_uuid"]):
                continue
            turn = turns[number - 1]
            if role == "user":
                current = turn["question"]
                break
            else:
                if name not in trace_summaries:
                    trace_summaries[name] = _trace_answer_summaries(payload)
                current = trace_summaries[name].get(identifier)
                if current is not None:
                    break
                params = turn["parameters"]
                representation = params.get("representation", {})
                if isinstance(representation, dict):
                    value = representation.get("summary")
                    if isinstance(value, str) and value:
                        fallback = value
        text = fallback if current is None else current
        if text:
            results.append({
                "turn_uuid": identifier, "role": role, "text": text,
            })
    return results
