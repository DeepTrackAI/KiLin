"""Define the canonical persisted conversation-record structure in KíLín.

Conversation storage, RAG persistence, and structured tracing share one JSON
format. Resumable state belongs exclusively to the ``resume_state`` mapping
under ``sessions["05_conversations"]``. Other trace sessions may coexist,
but cannot claim the conversation category.

The module is dependency-light. It does not manage models, projects, tracing
behavior, or GUI state. Callers use the shared contract to avoid interpreting
the same stored record differently.

Key Features
------------

- **One conversation session**

    Identify resumable state by its reserved grouped-session key.

- **Strict persisted structure**

    Reject obsolete fields, conflicting sessions, and malformed state without
    modifying the input document.

- **Explicit creation**

    Create the complete grouped session only when it is absent and creation
    has been requested.

Module Structure
----------------

- ``CONVERSATION_*`` constants

    Canonical identifiers shared by conversation JSON readers and writers.

- ``conversation_state``

    Locate or create the mutable resumable-state mapping in a document.

- ``new_conversation_session``

    Construct a complete grouped conversation-session record.

- ``validate_conversation_*``

    Validate complete persisted candidates without coercion or mutation.

- ``decode_conversation_json`` and ``read_conversation_json``

    Reject duplicate keys before interpreting records. Diagnostic numbers
    retain their existing representation; resumable values must be finite.

The names are internal to persistence and are not exported by ``kilin``.

Examples
--------
>>> from kilin.conversation_format import new_conversation_session
>>> record = new_conversation_session()
>>> record["category"]
'conversations'

"""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
import math
import re
from typing import Final

from kilin._trace_project import TRACE_FORMAT_VERSION
from kilin.answer_timeline import _timeline_from_data
from kilin.sources._extraction import _passage_extraction
from kilin.conversation_memory.models import (
    require_saved_turn_ids,
    require_turn_uuid,
)
from kilin.regeneration import check_replacements

__all__ = [
    "CONVERSATION_SESSION_KEY",
    "CONVERSATION_SESSION_TITLE",
    "CONVERSATION_SESSION_CATEGORY",
    "CONVERSATION_RESUME_STATE_KEY",
    "new_conversation_session",
    "conversation_state",
    "validate_conversation_state",
    "validate_conversation_payload",
    "validate_conversation_metadata",
    "validate_conversation_turn",
    "decode_conversation_json",
    "read_conversation_json",
]

CONVERSATION_SESSION_KEY: Final[str] = "05_conversations"
CONVERSATION_SESSION_TITLE: Final[str] = "Conversation turns"
CONVERSATION_SESSION_CATEGORY: Final[str] = "conversations"
CONVERSATION_RESUME_STATE_KEY: Final[str] = "resume_state"


_METADATA_FIELDS: Final[frozenset[str]] = frozenset((
    "conversation_id", "name", "parent_conversation_id",
    "origin_checkpoint_id", "origin_turn_count", "created_at_utc",
    "updated_at_utc",
))
# A chat that was saved before chats were numbered has no number.
_NUMBER_FIELD: Final[str] = "number"
_RESUME_FIELDS: Final[frozenset[str]] = frozenset(("system_prompt", "turns"))
_CHECKPOINT_FIELDS: Final[frozenset[str]] = frozenset((
    "checkpoint_id", "parent_checkpoint_id", "conversation_sha256",
    "index_fingerprint", "turn_count",
))
_STATE_FIELDS: Final[frozenset[str]] = (
    _METADATA_FIELDS | _RESUME_FIELDS
    | {_NUMBER_FIELD, "checkpoint_id", "checkpoint"}
)
_TURN_FIELDS: Final[frozenset[str]] = frozenset((
    "conversation_turn_uuid", "timestamp", "question", "answer", "evidence",
    "parameters", "timeline",
))
_EVIDENCE_FIELDS: Final[frozenset[str]] = frozenset((
    "citation", "path", "start_line", "end_line", "symbol", "text", "cell",
    "context_role",
))
_ID_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_-]*"
)
_UTC_TIMESTAMP_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
    r"(?:\.\d{1,6})?(?:Z|\+00:00)"
)
_SHA256_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")


def new_conversation_session(
    resume_state: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a complete grouped conversation-session record.

    Parameters
    ----------
    resume_state: dict[str, object] | None, optional
        Initial resumable state. ``None`` creates an empty state. A supplied
        mapping is stored by reference.

    Returns
    -------
    dict[str, object]
        New session with independent empty turn and operation groups.

    """

    state = {} if resume_state is None else resume_state
    return {
        "title": CONVERSATION_SESSION_TITLE,
        "category": CONVERSATION_SESSION_CATEGORY,
        "turns": {},
        "operations": {},
        CONVERSATION_RESUME_STATE_KEY: state,
    }


def conversation_state(
    payload: dict[str, object], *, create: bool = False
) -> dict[str, object]:
    """Locate resumable state in the canonical grouped conversation session.

    Parameters
    ----------
    payload: dict[str, object]
        Decoded conversation or trace JSON document.
    create: bool, optional
        Create a complete canonical session if absent. Defaults to ``False``.

    Returns
    -------
    dict[str, object]
        The stored mutable ``resume_state`` mapping, without copying it.

    Raises
    ------
    ValueError
        If the payload is malformed, declares an unsupported trace version,
        contains obsolete conversation fields, reserves the session key for
        another purpose, or has an ambiguous conversation category. Reading
        never modifies the supplied payload.

    Notes
    -----
    Creation does not migrate obsolete records. Both modes reject invalid
    envelopes before making any change. Unrelated trace sessions and top-level
    metadata are retained. This construction helper does not validate complete
    resumable state; persisted readers use ``validate_conversation_payload``
    or ``read_conversation_json`` before interpreting it.

    """

    invalid = "The saved conversation is invalid."
    if not isinstance(payload, dict) or "conversation" in payload:
        raise ValueError(invalid)
    # State-only conversation files may not yet have a trace header. A
    # declared trace version must be understood before any reader or writer
    # interprets the stored sessions.
    if "trace_format_version" in payload and (
        type(payload["trace_format_version"]) is not int
        or payload["trace_format_version"] != TRACE_FORMAT_VERSION
    ):
        raise ValueError(f"{invalid} Unsupported trace format version.")
    trace = payload.get("trace")
    if isinstance(trace, dict) and "sessions" in trace:
        raise ValueError(invalid)

    sessions = payload.get("sessions")
    if sessions is None and "sessions" not in payload:
        if not create:
            raise ValueError(invalid)
        sessions = {}
    if not isinstance(sessions, dict):
        raise ValueError(invalid)

    # A category-only search is ambiguous. The reserved key is the sole
    # supported location even when another trace session claims this category.
    for key, session in sessions.items():
        if (
            key != CONVERSATION_SESSION_KEY
            and isinstance(session, dict)
            and session.get("category") == CONVERSATION_SESSION_CATEGORY
        ):
            raise ValueError(
                f"{invalid} Conflicting conversation session {key!r}."
            )

    if CONVERSATION_SESSION_KEY not in sessions:
        if not create:
            raise ValueError(invalid)
        session = new_conversation_session()
        state = session.get(CONVERSATION_RESUME_STATE_KEY)
        if not isinstance(state, dict):
            raise ValueError(invalid)
        # Do not mutate the payload until construction has succeeded.
        if "sessions" not in payload:
            payload["sessions"] = sessions
        sessions[CONVERSATION_SESSION_KEY] = session
        return state

    session = sessions[CONVERSATION_SESSION_KEY]
    if (
        not isinstance(session, dict)
        or session.get("category") != CONVERSATION_SESSION_CATEGORY
        or not isinstance(session.get("title"), str)
        or not isinstance(session.get("turns"), dict)
        or not isinstance(session.get("operations"), dict)
        or "conversation" in session
    ):
        raise ValueError(
            f"{invalid} Invalid reserved session "
            f"{CONVERSATION_SESSION_KEY!r}."
        )

    state = session.get(CONVERSATION_RESUME_STATE_KEY)
    if not isinstance(state, dict) or "chat_messages" in state:
        raise ValueError(invalid)
    return state


def _require_fields(
    value: object, fields: frozenset[str], label: str,
) -> dict[str, object]:
    """Require exactly the declared keys of one fixed persisted record.

    Parameters
    ----------
    value: object
        Candidate JSON mapping.
    fields: frozenset[str]
        Complete required key set.
    label: str
        Record description used in the error message.

    Returns
    -------
    dict[str, object]
        Original mapping, without copying or mutation.

    Raises
    ------
    ValueError
        If the candidate is not a mapping with exactly these fields.

    """

    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"The saved conversation {label} fields are invalid.")
    return value


def _parse_utc_timestamp(value: object) -> datetime:
    """Validate and parse a persisted UTC conversation timestamp.

    Parameters
    ----------
    value: object
        Candidate ISO 8601 timestamp from saved metadata.

    Returns
    -------
    datetime.datetime
        Timezone-aware UTC datetime; the saved string is not modified.

    Raises
    ------
    ValueError
        If the timestamp is not a valid UTC date and time.

    Notes
    -----
    Both ``Z`` and ``+00:00`` are accepted. New metadata uses ``Z``.
    Validation and chronological ordering share this parser.

    """

    if (
        not isinstance(value, str)
        or _UTC_TIMESTAMP_PATTERN.fullmatch(value) is None
    ):
        raise ValueError("The saved conversation timestamp is invalid.")

    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            "The saved conversation timestamp is invalid."
        ) from error


def validate_conversation_metadata(
    state: dict[str, object],
) -> dict[str, object]:
    """Require the complete current registration metadata group.

    Parameters
    ----------
    state: dict[str, object]
        Resumable state containing the registration fields. All but
        ``number`` are required. Additional resumable fields are validated by
        ``validate_conversation_state``.

    Returns
    -------
    dict[str, object]
        A new mapping containing the validated registration fields only.

    Raises
    ------
    ValueError
        If metadata is missing or a field has an unsupported value.

    Notes
    -----
    The whole registration group may be absent from a core-only record.
    Calling this helper explicitly requires it, as the named store does.
    Opaque safe identifiers and both UTC timestamp spellings remain valid.
    ``number`` is absent or null in a conversation from before conversations
    were numbered.

    """

    if not isinstance(state, dict) or not _METADATA_FIELDS <= state.keys():
        raise ValueError("The saved conversation metadata is incomplete.")
    metadata = {field: state[field] for field in sorted(_METADATA_FIELDS)}
    for field in ("conversation_id", "parent_conversation_id"):
        value = metadata[field]
        if value is None and field == "parent_conversation_id":
            continue
        if not isinstance(value, str) or _ID_PATTERN.fullmatch(value) is None:
            raise ValueError(f"The saved conversation {field} is invalid.")
    name = metadata["name"]
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ValueError("The saved conversation name is invalid.")
    origin = metadata["origin_checkpoint_id"]
    if origin is not None and (not isinstance(origin, str) or not origin):
        raise ValueError(
            "The saved conversation origin checkpoint is invalid."
        )
    count = metadata["origin_turn_count"]
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("The saved conversation branch point is invalid.")
    if _NUMBER_FIELD in state:
        number = metadata[_NUMBER_FIELD] = state[_NUMBER_FIELD]
        if number is not None and (type(number) is not int or number < 1):
            raise ValueError("The saved conversation number is invalid.")
    for field in ("created_at_utc", "updated_at_utc"):
        _parse_utc_timestamp(metadata[field])
    return metadata


def _validate_json_value(value: object, active: set[int]) -> None:
    """Reject coercible objects, cycles, and nonfinite parameter values.

    Parameters
    ----------
    value: object
        A candidate JSON value within the extensible parameter mapping.
    active: set[int]
        Identities of containers in the current recursion chain.

    Raises
    ------
    ValueError
        If a value cannot be represented as JSON without coercion.

    """

    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) not in (dict, list) or id(value) in active:
        raise ValueError("The saved conversation parameters are invalid.")
    active.add(id(value))
    try:
        if isinstance(value, dict):
            for key, child in value.items():
                if not isinstance(key, str):
                    raise ValueError(
                        "The saved conversation parameter key is invalid."
                    )
                _validate_json_value(child, active)
        else:
            for child in value:
                _validate_json_value(child, active)
    finally:
        active.remove(id(value))


def _validate_evidence(value: object) -> None:
    """Validate one saved evidence record without opening its source.

    Parameters
    ----------
    value: object
        Candidate evidence mapping with the required fields and optional
        page, source-unit kind and section. Earlier records remain valid.

    Raises
    ------
    ValueError
        If a required field is missing, unknown, or has an invalid value.

    Notes
    -----
    Historical source paths are descriptive references, not permission to
    access the filesystem. Validation does not require sources to still exist.

    """

    fields = _EVIDENCE_FIELDS
    if isinstance(value, dict):
        fields = fields | (
            {"page", "kind", "section", "pdf_extraction"} & value.keys()
        )
    item = _require_fields(value, fields, "evidence")
    for field in ("citation", "start_line", "end_line"):
        number = item[field]
        if type(number) is not int or number <= 0:
            raise ValueError(f"The saved evidence {field} is invalid.")
    if item["end_line"] < item["start_line"]:
        raise ValueError("The saved evidence line range is invalid.")
    path = item["path"]
    if not isinstance(path, str) or not path or "\x00" in path:
        raise ValueError("The saved evidence path is invalid.")
    if not isinstance(item["text"], str):
        raise ValueError("The saved evidence text is invalid.")
    symbol = item["symbol"]
    if symbol is not None and not isinstance(symbol, str):
        raise ValueError("The saved evidence symbol is invalid.")
    cell = item["cell"]
    if cell is not None and (type(cell) is not int or cell <= 0):
        raise ValueError("The saved evidence cell is invalid.")
    page = item.get("page")
    if page is not None and (
        type(page) is not int or page <= 0 or cell is not None
        or not path.lower().endswith(".pdf")
    ):
        raise ValueError("The saved evidence page is invalid.")
    for field in ("kind", "section"):
        metadata = item.get(field)
        if metadata is not None and not isinstance(metadata, str):
            raise ValueError(f"The saved evidence {field} is invalid.")
    section = item.get("section")
    if (page is not None and isinstance(section, str)
            and re.fullmatch(r"Page [1-9][0-9]*", section)
            and section != f"Page {page}"):
        raise ValueError("The saved evidence page and section disagree.")
    _passage_extraction(item)
    role = item["context_role"]
    if role is not None and (
        not isinstance(role, str)
        or role not in ("direct", "related", "alternative")
    ):
        raise ValueError("The saved evidence context_role is invalid.")


def validate_conversation_turn(value: object) -> dict[str, object]:
    """Validate a complete saved turn before reconstructing typed objects.

    Parameters
    ----------
    value: object
        Candidate turn mapping containing the seven required current fields.

    Returns
    -------
    dict[str, object]
        The original validated mapping.

    Raises
    ------
    ValueError
        If identity, text, evidence, parameters, or timing is invalid.

    Notes
    -----
    Explicit null timing is valid. Missing timing is not an untimed turn.
    Parameter keys vary by execution path, so only JSON structure is fixed.

    """

    if not isinstance(value, dict):
        raise ValueError("The saved conversation turn is invalid.")
    require_turn_uuid(value.get("conversation_turn_uuid"))
    turn = _require_fields(value, _TURN_FIELDS, "turn")
    for field in ("timestamp", "question", "answer"):
        if not isinstance(turn[field], str):
            raise ValueError(f"The saved conversation {field} is invalid.")
    evidence = turn["evidence"]
    if not isinstance(evidence, list):
        raise ValueError("Saved evidence must be a list.")
    for item in evidence:
        _validate_evidence(item)
    parameters = turn["parameters"]
    if not isinstance(parameters, dict):
        raise ValueError("Saved parameters must be a mapping.")
    _validate_json_value(parameters, set())
    timeline = turn["timeline"]
    if timeline is not None:
        _require_fields(timeline, frozenset(("elapsed_ms", "steps")),
                        "timeline")
        if isinstance(timeline["steps"], list):
            for step in timeline["steps"]:
                _require_fields(step, frozenset(("phase", "label", "ms")),
                                "timeline step")
    _timeline_from_data(timeline)
    return turn


def _validate_checkpoint(state: dict[str, object]) -> None:
    """Verify saved checkpoint identity, count, and conversation content.

    Parameters
    ----------
    state: dict[str, object]
        Validated resumable fields with both checkpoint fields present.

    Raises
    ------
    ValueError
        If the checkpoint has invalid structure or describes different turns.

    Notes
    -----
    The checkpoint identifier also depends on original runtime data that is
    not persisted here. Only the saved conversation content hash can be
    recomputed, using precisely the existing writer's serialization.

    """

    checkpoint = _require_fields(state["checkpoint"], _CHECKPOINT_FIELDS,
                                 "checkpoint")
    identifier = state["checkpoint_id"]
    if not isinstance(identifier, str) or not identifier or (
        checkpoint["checkpoint_id"] != identifier
    ):
        raise ValueError("The saved conversation checkpoint ID is invalid.")
    parent = checkpoint["parent_checkpoint_id"]
    if parent is not None and (not isinstance(parent, str) or not parent):
        raise ValueError(
            "The saved conversation parent checkpoint is invalid."
        )
    if not isinstance(checkpoint["index_fingerprint"], str):
        raise ValueError("The saved checkpoint index fingerprint is invalid.")
    count = checkpoint["turn_count"]
    if type(count) is not int or count != len(state["turns"]):
        raise ValueError("The saved conversation checkpoint count is invalid.")
    digest = checkpoint["conversation_sha256"]
    if (
        not isinstance(digest, str)
        or _SHA256_PATTERN.fullmatch(digest) is None
    ):
        raise ValueError("The saved conversation checkpoint hash is invalid.")
    saved = {"system_prompt": state["system_prompt"], "turns": state["turns"]}
    actual = sha256(json.dumps(
        saved, sort_keys=True, ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")).hexdigest()
    if digest != actual:
        raise ValueError("The saved conversation checkpoint hash is invalid.")


def validate_conversation_state(value: object) -> dict[str, object]:
    """Require one complete current lifecycle state without altering it.

    Parameters
    ----------
    value: object
        Candidate resumable-state mapping. Registration and resumable history
        are independent optional groups; each present group must be complete.

    Returns
    -------
    dict[str, object]
        The original validated state mapping.

    Raises
    ------
    ValueError
        If a group is partial, a field is invalid, or a checkpoint disagrees
        with its saved conversation content.

    Notes
    -----
    Empty, metadata-only, and core-only states are valid. A state with saved
    history may omit checkpoint fields, as a truncated branch does. Present
    checkpoint fields must form a complete consistent pair. Diagnostics are
    independent and cannot supply missing persisted fields. A turn that
    replaces another one names the turn before it, which has the same
    question.

    """

    if not isinstance(value, dict) or not value.keys() <= _STATE_FIELDS:
        raise ValueError("The saved conversation state fields are invalid.")
    if value.keys() & (_METADATA_FIELDS | {_NUMBER_FIELD}):
        validate_conversation_metadata(value)
    has_resume = bool(value.keys() & _RESUME_FIELDS)
    if has_resume:
        if not _RESUME_FIELDS <= value.keys():
            raise ValueError(
                "The saved conversation resume fields are invalid."
            )
        if not isinstance(value["system_prompt"], str):
            raise ValueError(
                "The saved conversation system prompt is invalid."
            )
        require_saved_turn_ids(value["turns"])
        for turn in value["turns"]:
            validate_conversation_turn(turn)
        check_replacements(value["turns"])
    checkpoints = {"checkpoint", "checkpoint_id"} & value.keys()
    if checkpoints:
        if not has_resume or len(checkpoints) != 2:
            raise ValueError("The saved conversation checkpoint is invalid.")
        _validate_checkpoint(value)
    return value


def validate_conversation_payload(
    payload: dict[str, object],
) -> dict[str, object]:
    """Locate and validate persisted state in its canonical envelope.

    Parameters
    ----------
    payload: dict[str, object]
        Decoded complete conversation document.

    Returns
    -------
    dict[str, object]
        Validated state by reference, without modifying the document.

    Raises
    ------
    ValueError
        If either the envelope or resumable state is invalid.

    """

    return validate_conversation_state(conversation_state(payload))


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject repeated JSON object keys before a parser can discard values.

    Parameters
    ----------
    pairs: list[tuple[str, object]]
        Ordered pairs supplied by the JSON decoder.

    Returns
    -------
    dict[str, object]
        Mapping with every supplied key represented once.

    Raises
    ------
    ValueError
        If any key occurs more than once.

    """

    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("The saved conversation has duplicate JSON keys.")
        result[key] = value
    return result


def decode_conversation_json(text: str) -> dict[str, object]:
    """Decode a JSON object without discarding duplicate key values.

    Parameters
    ----------
    text: str
        Complete UTF-8-decoded document text.

    Returns
    -------
    dict[str, object]
        Parsed document. Its lifecycle schema is not interpreted here.
        Diagnostic nonfinite numbers retain the current trace representation.

    Raises
    ------
    ValueError
        If JSON is invalid, has duplicate keys, or is not an object.

    """

    try:
        payload = json.loads(
            text, object_pairs_hook=_unique_json_object,
        )
    except json.JSONDecodeError as error:
        raise ValueError("The saved conversation JSON is invalid.") from error
    if not isinstance(payload, dict):
        raise ValueError("The saved conversation is invalid.")
    return payload


def read_conversation_json(text: str) -> dict[str, object]:
    """Decode and validate a complete current conversation document.

    Parameters
    ----------
    text: str
        Complete UTF-8-decoded document text.

    Returns
    -------
    dict[str, object]
        Newly decoded document with validated resumable state. Numeric
        diagnostics are independent; nonfinite resumable values are rejected.

    Raises
    ------
    ValueError
        If JSON, the grouped envelope, or persisted state is invalid.

    """

    payload = decode_conversation_json(text)
    validate_conversation_payload(payload)
    return payload
