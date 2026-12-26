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

from kilin.answering import strip_thinking
from kilin.conversation_format import (
    CONVERSATION_SESSION_KEY,
    conversation_state,
    read_conversation_json,
)
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.index import _eligible, _manifest
from kilin.conversation_memory.models import (
    require_saved_turn_ids,
    require_turn_uuid,
)
from kilin.conversations import ConversationStore
from kilin.project_type import ProjectType
from kilin.regeneration import replaced_turns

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
        Current page in descending historical timestamp order.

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
        Page size, default 100; bounded between 1 and 200.

    Returns
    -------
    MemoryMessagePage
        Feedback revision and a page of unmodified message previews.

    Raises
    ------
    ValueError
        If pagination or an active checkpoint is malformed.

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
    for name, _, _ in _manifest(root):
        path = root / "logs" / "traces" / name
        record = conversation_state(read_conversation_json(
            path.read_text(encoding="utf-8")
        ))
        conversation_id = record.get("conversation_id", path.stem)
        display_name = record.get("name", conversation_id)
        if (not isinstance(conversation_id, str) or not conversation_id
                or not isinstance(display_name, str)):
            raise ValueError("The saved conversation identity is invalid.")
        turns = record.get("turns", [])
        identities = require_saved_turn_ids(turns)
        replaced = replaced_turns(turn["parameters"] for turn in turns)
        for number, (turn, identifier) in enumerate(
            zip(turns, identities), start=1
        ):
            if number in replaced:
                continue
            params = turn["parameters"]
            timestamp = turn["timestamp"]
            for role, field in (("user", "question"),
                                ("assistant", "answer")):
                if role == "assistant" and params.get("completion"):
                    continue
                text = turn[field]
                text = (
                    strip_thinking(text) if role == "assistant" else text
                ).strip()
                if not text:
                    continue
                key = (identifier, role)
                if key in seen:
                    if originals[key] != (text, timestamp):
                        raise ValueError(
                            "Branches disagree on an inherited memory turn."
                        )
                    continue
                originals[key] = (text, timestamp)
                rating = feedback.get(identifier, role)
                eligible, _ = _eligible(
                    role, params.get("intent"), config, feedback,
                    identifier,
                )
                state = (
                    "excluded" if rating.excluded else
                    "disliked" if rating.reaction == "disliked" else
                    "eligible" if config.conversation_memory.enabled
                    and eligible else "policy"
                )
                seen[key] = {
                    "turn_uuid": identifier,
                    "role": role,
                    "preview": " ".join(text.split())[:180],
                    "timestamp": timestamp,
                    "conversation_id": conversation_id,
                    "conversation_name": display_name,
                    "turn_number": number,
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

    sessions = payload.get("sessions", {})
    if not isinstance(sessions, dict):
        return {}
    session = sessions.get(CONVERSATION_SESSION_KEY, {})
    if not isinstance(session, dict):
        return {}
    turns = session.get("turns", {})
    if not isinstance(turns, dict):
        return {}

    summaries: dict[str, str] = {}
    seen: set[str] = set()
    for trace_turn in turns.values():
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
        Bounded list of turn UUIDs, message roles, and active origin IDs with
        one-based turn numbers. Origins are checked against saved UUIDs.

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
        If the request has an unsupported structure or message identity.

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
            if not isinstance(payload, dict):
                continue
            state = conversation_state(payload)
            turns = state.get("turns", [])
            ids = require_saved_turn_ids(turns)
            if number > len(ids) or ids[number - 1] != identifier:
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
