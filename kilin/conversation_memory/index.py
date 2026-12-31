"""Synchronize independently indexed project conversation messages.

Saved conversations and user feedback are authoritative. The memory index is
rebuildable, project-local derived state. One record identifies a turn UUID
and message role; several active branches can be origins of the same record.
Distinct turns with identical text retain separate feedback but share the
same fingerprint and embedding vector.

No language-model summarization, source extraction, or source reindexing is
performed. The caller supplies an already loaded embedding model.

Key Features
------------

- **Intent-aware selection**

    Respect automatic, explicit, and hard-never policies independently for
    questions and answers, including user Dislike/Like/Save.

- **Incremental embeddings**

    Reuse vectors for unchanged normalized texts under the same model identity.

- **Active-origin reconciliation**

    Remove archived, deleted, replaced, or ineligible occurrences on
    synchronization.

Module Structure
----------------

- ``MemoryRecord``, ``MemoryOrigin`` and ``MemoryIndex``

    Immutable retrieval records, the chats that contain them, and the
    corresponding vectors.

- ``SavedMessages``

    The messages of saved chats, kept until their files change.

- ``memory_fingerprint``

    Identity of a text for the reuse of its vector.

- ``synchronize_memory``

    Refresh derived memory without modifying conversations or feedback.

Examples
--------
>>> from kilin.conversation_memory.index import memory_fingerprint
>>> (memory_fingerprint('user', 'Example') ==
...      memory_fingerprint('user', ' Example '))
True

"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import batched
import json
from math import isfinite
from pathlib import Path
import re
from typing import Final

from kilin._conversation_values import ConversationValues
from kilin._paths import is_linked, linked_folder_message
from kilin.answering import strip_thinking
from kilin.conversation_memory.feedback import FeedbackSnapshot, FeedbackStore
from kilin.conversation_memory.persistence import (
    memory_index_path,
    read_memory_index,
    write_memory_index,
)
from kilin.project_type import ProjectType
from kilin.regeneration import replaced_turns
from kilin.statements import intent_of

__all__ = [
    "MemoryIndex",
    "MemoryRecord",
    "MemoryOrigin",
    "SavedMessages",
    "memory_fingerprint",
    "synchronize_memory",
]

_MAX_CONVERSATION_BYTES: Final[int] = 128 * 1024 * 1024
_MAX_MESSAGE_CHARS: Final[int] = 12_000
_BATCH_SIZE: Final[int] = 24
_WORDS: Final[re.Pattern[str]] = re.compile(r"\s+")
# Validate each newly observed conversation snapshot in this process, even
# when it matches a persisted index. Cache only that verified observation,
# never records or source text. Diagnostic edits can then reuse vectors
# without rewriting an otherwise current index.
_OBSERVED_MANIFESTS: dict[tuple[str, str], tuple[object, ...]] = {}


@dataclass(frozen=True, slots=True)
class MemoryOrigin:
    """One active conversation containing a committed message.

    Attributes
    ----------
    conversation_id: str
        Saved conversation identifier, or filename stem for a core session.
    turn_number: int
        One-based position in the saved conversation.

    """

    conversation_id: str
    turn_number: int


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    """One eligible original question or assistant response.

    Attributes
    ----------
    turn_uuid: str
        Stable identity, shared by inherited branch copies.
    role: str
        User question or assistant answer.
    text: str
        Searchable text: at most the first 12,000 characters, without the
        hidden thinking of answers.
    timestamp: str
        Timestamp of the completed turn.
    fingerprint: str
        Content-derived embedding identity, independent of turn UUID.
    priority: int
        0 for automatic, 1 for saved, 2 for liked selections.
    origins: tuple[MemoryOrigin, ...]
        Active project conversations containing this exact turn.

    """

    turn_uuid: str
    role: str
    text: str
    timestamp: str
    fingerprint: str
    priority: int
    origins: tuple[MemoryOrigin, ...]


@dataclass(frozen=True, slots=True)
class MemoryIndex:
    """Derived records and embeddings for one project and model identity.

    Attributes
    ----------
    model_identity: str
        Identity of the embedding model that calculated the vectors.
    records: tuple[MemoryRecord, ...]
        Indexed message occurrences with independent feedback.
    vectors: Mapping[str, tuple[float, ...]]
        Normalized embeddings keyed by text fingerprints.
    changed: bool
        Whether this synchronization replaced the saved derived index.
    embedded_count: int
        Number of new unique content vectors computed in this call.

    """

    model_identity: str
    records: tuple[MemoryRecord, ...]
    vectors: Mapping[str, tuple[float, ...]]
    changed: bool = False
    embedded_count: int = 0


def memory_fingerprint(role: str, text: str) -> str:
    """Compute a role-separated fingerprint for normalized message text.

    Parameters
    ----------
    role: str
        ``user`` or ``assistant``.
    text: str
        Searchable message content.

    Returns
    -------
    str
        SHA-256 hex digest shared by duplicate text of the same role.

    """

    normalized = _WORDS.sub(" ", text.strip())
    return sha256(f"{role}\0{normalized}".encode("utf-8")).hexdigest()


def _manifest(root: Path) -> tuple[tuple[str, int, int], ...]:
    """Describe active, non-symlink conversation files without reading them.

    Parameters
    ----------
    root: pathlib.Path
        Owning project directory.

    Returns
    -------
    tuple[tuple[str, int, int], ...]
        Filename, size, and nanosecond modification timestamp.

    Raises
    ------
    ValueError
        If the conversation folder or a file is linked, the folder is not a
        directory, or a file is too large.

    """

    folder = root / "logs" / "traces"
    if is_linked(folder):
        raise ValueError(linked_folder_message(folder))
    if not folder.exists():
        return ()
    if not folder.is_dir():
        raise ValueError("The conversation folder is invalid.")
    result: list[tuple[str, int, int]] = []
    for path in sorted(folder.glob("conversation_*.json")):
        if path.is_symlink():
            raise ValueError("Conversation memory cannot read linked files.")
        if not path.is_file():
            continue
        stat = path.stat()
        if stat.st_size > _MAX_CONVERSATION_BYTES:
            raise ValueError("The conversation file exceeds the memory limit.")
        result.append((path.name, stat.st_size, stat.st_mtime_ns))
    return tuple(result)


def _policy_digest(config: ProjectType) -> str:
    """Identify settings which determine memory index membership.

    Parameters
    ----------
    config: ProjectType
        Validated effective project behavior.

    Returns
    -------
    str
        Hash of content and intent policies, excluding search budgets.

    """

    settings = config.conversation_memory
    content = {
        "questions": settings.questions,
        "answers": settings.answers,
        "intents": {
            key: value.memory_indexing
            for key, value in sorted(config.intents.items())
        },
    }
    encoded = json.dumps(content, sort_keys=True).encode("utf-8")
    return sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class _SavedMessage:
    """A question or an answer of a saved conversation.

    Attributes
    ----------
    turn_uuid: str
        Identity of the turn, the same in every branch.
    role: str
        ``user`` for a question, ``assistant`` for an answer.
    text: str
        Complete text without hidden thinking.
    timestamp: str
        When the turn was completed.
    intent: object
        Saved intent of the turn, or None. The project need not define it.
    conversation_id: str
        Conversation that has the turn.
    conversation_name: str
        Name of that conversation.
    turn_number: int
        One-based position in it.

    """

    turn_uuid: str
    role: str
    text: str
    timestamp: str
    intent: object
    conversation_id: str
    conversation_name: str
    turn_number: int


class SavedMessages(ConversationValues[tuple[_SavedMessage, ...]]):
    """The messages of saved conversations, kept until their files change.

    A session keeps one, so that a question reads only the conversations that
    changed since the question before it. The files of a project can have a
    hundred megabytes, because they also have the diagnostics.

    """

    def __init__(self) -> None:
        """Begin without any message."""

        super().__init__(_messages)


def _messages(
    path: Path, state: dict[str, object],
) -> tuple[_SavedMessage, ...]:
    """Take the messages of a conversation that are in use.

    Left out are turns that a regenerated answer replaced, answers that were
    not completed, and empty messages.

    Parameters
    ----------
    path: pathlib.Path
        File of the conversation.
    state: dict[str, object]
        Its validated saved state.

    Returns
    -------
    tuple[_SavedMessage, ...]
        Questions and answers, in their order.

    """

    messages = []
    conversation_id = state.get("conversation_id", path.stem)
    conversation_name = state.get("name", conversation_id)
    turns = state.get("turns", [])
    replaced = replaced_turns(turn["parameters"] for turn in turns)
    for number, turn in enumerate(turns, 1):
        if number in replaced:
            # In a branch, the same turn can still be in use.
            continue
        parameters = turn["parameters"]
        texts = {"user": turn["question"].strip()}
        if not parameters.get("completion"):
            texts["assistant"] = strip_thinking(turn["answer"]).strip()
        for role, text in texts.items():
            if text:
                messages.append(_SavedMessage(
                    turn["conversation_turn_uuid"], role, text,
                    turn["timestamp"], parameters.get("intent"),
                    conversation_id, conversation_name, number,
                ))
    return tuple(messages)


def _saved_messages(
    root: Path, manifest: tuple[tuple[str, int, int], ...],
    kept: SavedMessages | None = None,
) -> Iterator[_SavedMessage]:
    """Read the messages of the active conversations that are in use.

    Parameters
    ----------
    root: pathlib.Path
        Project workspace root.
    manifest: tuple[tuple[str, int, int], ...]
        Conversation files, as from ``_manifest``.
    kept: SavedMessages | None, optional
        Messages from earlier calls. Defaults to ``None``, which reads every
        file.

    Yields
    ------
    _SavedMessage
        Every message, once for each conversation that has it.

    Raises
    ------
    ValueError
        If a conversation file is malformed.

    """

    if kept is None:
        kept = SavedMessages()
    paths = [root / "logs" / "traces" / name for name, _, _ in manifest]
    kept.keep(paths)
    for path in paths:
        yield from kept.read(path)


def _eligible(
    message: _SavedMessage, config: ProjectType, feedback: FeedbackSnapshot,
) -> tuple[bool, int]:
    """Apply explicit and automatic policy to one saved message.

    Parameters
    ----------
    message: _SavedMessage
        Message to judge. Without an intent that the project defines, it is
        not eligible, unless it only tells something.
    config: ProjectType
        Effective project content and intent settings.
    feedback: FeedbackSnapshot
        Authoritative project feedback.

    Returns
    -------
    tuple[bool, int]
        Eligibility, and the priority: 2 for a liked message, 1 for a saved
        one, otherwise 0.

    """

    intent, role = message.intent, message.role
    policy = intent_of(config, intent)
    if policy is None or policy.memory_indexing == "never":
        return False, 0
    rating = feedback.get(message.turn_uuid, role)
    if rating.reaction == "disliked" or rating.excluded:
        return False, 0
    selected = rating.selected
    if policy.memory_indexing == "explicit" and not selected:
        return False, 0
    settings = config.conversation_memory
    if role == "assistant" and settings.answers == "none":
        return False, 0
    content = settings.questions if role == "user" else settings.answers
    priority = 2 if rating.reaction == "liked" else int(rating.saved)
    return content == "all" or selected, priority


def _read_records(
    root: Path, manifest: tuple[tuple[str, int, int], ...],
    config: ProjectType, feedback: FeedbackSnapshot,
    kept: SavedMessages | None,
) -> tuple[MemoryRecord, ...]:
    """Collect eligible occurrences from active saved conversations.

    Parameters
    ----------
    root: pathlib.Path
        Project workspace root.
    manifest: tuple[tuple[str, int, int], ...]
        Active files already checked for ownership and size.
    config: ProjectType
        Effective intent and content policies.
    feedback: FeedbackSnapshot
        Validated user feedback snapshot.
    kept: SavedMessages | None
        Messages from earlier calls, or None to read every file.

    Returns
    -------
    tuple[MemoryRecord, ...]
        One record for each turn and role, with all active branch origins,
        ordered by time.

    Raises
    ------
    ValueError
        If an active saved record is malformed or inherited content differs.

    """

    contents: dict[tuple[str, str], tuple[str, str, int]] = {}
    origins: dict[tuple[str, str], set[MemoryOrigin]] = {}
    for message in _saved_messages(root, manifest, kept):
        eligible, priority = _eligible(message, config, feedback)
        if not eligible:
            continue
        key = (message.turn_uuid, message.role)
        text = message.text[:_MAX_MESSAGE_CHARS]
        content = (text, message.timestamp, priority)
        if contents.setdefault(key, content) != content:
            raise ValueError("Branches disagree on an inherited memory turn.")
        origins.setdefault(key, set()).add(
            MemoryOrigin(message.conversation_id, message.turn_number)
        )
    records = [
        MemoryRecord(
            turn_uuid, role, text, timestamp,
            memory_fingerprint(role, text), priority,
            tuple(sorted(origins[turn_uuid, role], key=lambda item: (
                item.conversation_id, item.turn_number
            ))),
        )
        for (turn_uuid, role), (text, timestamp, priority) in contents.items()
    ]
    return tuple(sorted(records, key=lambda item: (
        item.timestamp, item.turn_uuid, item.role
    )))


def _checked_vector(
    value: object, dimension: int | None,
) -> tuple[float, ...]:
    """Require one finite vector as long as the others.

    Parameters
    ----------
    value: object
        Embedding from the model or from the saved index.
    dimension: int | None
        Length of the other vectors, or None for the first one.

    Returns
    -------
    tuple[float, ...]
        The same numbers.

    Raises
    ------
    ValueError
        If the vector is empty, has another length or another type, or
        contains a value that is not a finite number.

    """

    if (
        not isinstance(value, (list, tuple)) or not value
        or any(type(number) not in (float, int) or not isfinite(number)
               for number in value)
    ):
        raise ValueError("The computed memory embedding is invalid.")
    if dimension not in (None, len(value)):
        raise ValueError("Memory embedding dimensions do not match.")
    return tuple(float(number) for number in value)


def _decode(
    saved: dict[str, object], model_identity: str,
) -> MemoryIndex | None:
    """Validate a saved index for reuse without trusting its JSON records.

    Parameters
    ----------
    saved: dict[str, object]
        Checksum-validated derived JSON.
    model_identity: str
        Identity of the current embedding model.

    Returns
    -------
    MemoryIndex | None
        Index of the same model with valid data, else None. It can be stale:
        its vectors are still valid for unchanged texts, and the caller
        checks whether its records are current.

    """

    if (
        saved["model_identity"] != model_identity
        or not isinstance(saved["vectors"], dict)
        or not isinstance(saved["records"], list)
    ):
        return None
    vectors: dict[str, tuple[float, ...]] = {}
    records: list[MemoryRecord] = []
    dimension = None
    try:
        for key, value in saved["vectors"].items():
            if re.fullmatch(r"[0-9a-f]{64}", key) is None:
                return None
            vectors[key] = _checked_vector(value, dimension)
            dimension = len(value)
        for value in saved["records"]:
            # Missing and unknown fields raise TypeError or KeyError.
            record = MemoryRecord(**{**value, "origins": tuple(
                MemoryOrigin(**origin) for origin in value["origins"]
            )})
            if (
                record.role not in ("user", "assistant")
                or not isinstance(record.text, str) or not record.text
                or record.fingerprint != memory_fingerprint(
                    record.role, record.text
                )
                or record.fingerprint not in vectors
                or record.priority not in (0, 1, 2)
            ):
                return None
            records.append(record)
    except (KeyError, TypeError, ValueError):
        return None
    return MemoryIndex(model_identity, tuple(records), vectors)


def synchronize_memory(
    project_directory: str | Path,
    config: ProjectType,
    embedding_session: object,
    *,
    model_identity: str,
    messages: SavedMessages | None = None,
) -> MemoryIndex:
    """Synchronize the independent memory index with active conversations.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Root of the active KíLín project.
    config: ProjectType
        Validated effective project behavior.
    embedding_session: object
        Already loaded embedding session with ``embed_documents``. It is
        only called for texts without a saved vector.
    model_identity: str
        Verified current embedding-model identity.
    messages: SavedMessages | None, optional
        Messages that the caller keeps between calls, so that unchanged
        conversations are not read again. Defaults to ``None``, which reads
        every conversation if one of them changed.

    Returns
    -------
    MemoryIndex
        Eligible records and vectors; no writes when the state is current.

    Raises
    ------
    ValueError
        If the feedback, an active conversation or a calculated vector is
        invalid.
    ConversationLockedError
        If another writer owns the index file.
    OSError
        If a file cannot be read or written.

    Notes
    -----
    Disabled memory returns an empty index immediately, without accessing the
    filesystem or embedding model. A saved index then stays as it is.

    """

    if not config.conversation_memory.enabled:
        return MemoryIndex(model_identity, (), {})
    root = Path(project_directory).resolve()
    manifest = _manifest(root)
    feedback = FeedbackStore(root).load()
    digest = _policy_digest(config)
    path = memory_index_path(root)

    def observation() -> tuple[object, ...]:
        """Describe everything that the index depends on, and its file."""

        stat = path.stat() if path.is_file() else None
        return manifest, digest, feedback.revision, (
            None if stat is None else (stat.st_size, stat.st_mtime_ns)
        )

    saved = read_memory_index(path)
    previous = None if saved is None else _decode(saved, model_identity)
    key = (str(root), model_identity)
    current = observation()
    if previous is not None and _OBSERVED_MANIFESTS.get(key) == current:
        return previous
    records = _read_records(root, manifest, config, feedback, messages)
    # Detailed traces share the conversation JSON. An unrelated progress
    # event may change its file stat without changing committed turns.
    # Avoid rewriting the index merely because diagnostic events changed.
    if (
        previous is not None
        and previous.records == records
        and saved["policy_digest"] == digest
        and saved["feedback_revision"] == feedback.revision
    ):
        _OBSERVED_MANIFESTS[key] = current
        return previous
    texts = {item.fingerprint: item.text for item in records}
    known = previous.vectors if previous is not None else {}
    vectors = {item: known[item] for item in texts if item in known}
    dimension = len(next(iter(vectors.values()))) if vectors else None
    missing = sorted(texts.keys() - vectors.keys())
    for batch in batched(missing, _BATCH_SIZE):
        embedded = embedding_session.embed_documents(
            [texts[item] for item in batch], purpose="documents"
        )
        if len(embedded) != len(batch):
            raise ValueError("Memory embedding count does not match input.")
        for item, vector in zip(batch, embedded):
            vectors[item] = _checked_vector(vector, dimension)
            dimension = len(vector)
    write_memory_index(path, {
        "model_identity": model_identity,
        "manifest": manifest,
        "policy_digest": digest,
        "feedback_revision": feedback.revision,
        "records": [asdict(item) for item in records],
        "vectors": vectors,
    })
    _OBSERVED_MANIFESTS[key] = observation()
    return MemoryIndex(
        model_identity, records, vectors, changed=True,
        embedded_count=len(missing),
    )
