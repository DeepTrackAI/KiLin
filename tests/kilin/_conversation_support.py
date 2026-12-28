"""Build current conversation records and model-free memory fixtures.

These explicit constructors describe legitimate lifecycle states. They never
repair supplied records, so tests can mutate one field to isolate rejection
behavior without accidentally supplying unrelated missing-field failures.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from kilin.conversation_format import conversation_state
from kilin.conversations import ConversationInfo, ConversationStore
from kilin.rag import ConversationTurn, _turn_to_data


def saved_turn(
    question: str = "Question",
    answer: str = "Answer",
    *,
    turn_uuid: str | None = None,
    timestamp: str = "2026-01-01T00:00:00Z",
    evidence: list[dict[str, object]] | None = None,
    parameters: dict[str, object] | None = None,
    timeline: dict[str, object] | None = None,
) -> dict[str, object]:
    """Construct an explicit completed turn, including nullable timing.

    Parameters
    ----------
    question: str, optional
        User question. Defaults to "Question".
    answer: str, optional
        Completed answer. Defaults to "Answer".
    turn_uuid: str | None, optional
        Persisted identity. None generates a fresh UUID4.
    timestamp: str, optional
        Saved display timestamp. Defaults to a fixed UTC timestamp.
    evidence: list[dict[str, object]] | None, optional
        Complete evidence records. None supplies an empty list.
    parameters: dict[str, object] | None, optional
        JSON generation and orchestration settings. None supplies a mapping.
    timeline: dict[str, object] | None, optional
        Valid explicit timing, or None for an untimed completed turn.

    Returns
    -------
    dict[str, object]
        Seven-field turn record with independent empty mutable defaults.

    """

    return {
        "conversation_turn_uuid": uuid4().hex if turn_uuid is None
        else turn_uuid,
        "timestamp": timestamp,
        "question": question,
        "answer": answer,
        "evidence": [] if evidence is None else evidence,
        "parameters": {} if parameters is None else parameters,
        "timeline": timeline,
    }


def resumable_state(
    turns: list[dict[str, object]] | None = None,
    *,
    system_prompt: str = "Use project sources.",
) -> dict[str, object]:
    """Construct resumable state without claiming a checkpoint.

    Parameters
    ----------
    turns: list[dict[str, object]] | None, optional
        Completed turns, or None for a new empty history.
    system_prompt: str, optional
        Saved model instruction. Defaults to "Use project sources.".

    Returns
    -------
    dict[str, object]
        Complete prompt and turn group, suitable for a truncated branch.

    """

    return {
        "system_prompt": system_prompt,
        "turns": [] if turns is None else turns,
    }


def save_turns(
    store: ConversationStore,
    conversation: ConversationInfo | str,
    turns: Iterable[ConversationTurn | dict[str, object]],
) -> Path:
    """Give a saved chat these turns and the usual system prompt.

    Parameters
    ----------
    store: ConversationStore
        Store that knows the chat.
    conversation: ConversationInfo | str
        The chat, or its identity.
    turns: Iterable[ConversationTurn | dict[str, object]]
        All turns that the chat has afterwards, as objects or as saved.

    Returns
    -------
    Path
        File of the chat, for tests that read or change it further.

    """

    path = store.state_path(conversation)
    data = json.loads(path.read_text(encoding="utf-8"))
    conversation_state(data).update(resumable_state([
        turn if isinstance(turn, dict) else _turn_to_data(turn)
        for turn in turns
    ]))
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def checkpoint_state(
    checkpoint_id: str = "checkpoint_1",
    turns: list[dict[str, object]] | None = None,
    *,
    system_prompt: str = "Use project sources.",
    parent_checkpoint_id: str | None = None,
    index_fingerprint: str = "fixture-index",
) -> dict[str, object]:
    """Construct a complete checkpoint with an independently computed digest.

    Parameters
    ----------
    checkpoint_id: str, optional
        Opaque saved checkpoint identity. Defaults to "checkpoint_1".
    turns: list[dict[str, object]] | None, optional
        Completed turns, or None for a saved empty history.
    system_prompt: str, optional
        Saved model instruction. Defaults to "Use project sources.".
    parent_checkpoint_id: str | None, optional
        Previous checkpoint, or None for an independent initial state.
    index_fingerprint: str, optional
        Captured source index identity. Defaults to "fixture-index".

    Returns
    -------
    dict[str, object]
        Resumable state and matching checkpoint identity, count, and digest.

    """

    state = resumable_state(turns, system_prompt=system_prompt)
    digest = sha256(json.dumps(
        state, sort_keys=True, ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    return {
        **state,
        "checkpoint_id": checkpoint_id,
        "checkpoint": {
            "checkpoint_id": checkpoint_id,
            "parent_checkpoint_id": parent_checkpoint_id,
            "conversation_sha256": digest,
            "index_fingerprint": index_fingerprint,
            "turn_count": len(state["turns"]),
        },
    }


def conversation_metadata(
    conversation_id: str = "fixture-conversation",
    name: str = "Fixture conversation",
    *,
    created_at_utc: str = "2026-01-01T00:00:00Z",
    updated_at_utc: str = "2026-01-01T00:00:00Z",
    parent_conversation_id: str | None = None,
    origin_checkpoint_id: str | None = None,
    origin_turn_count: int | None = None,
) -> dict[str, object]:
    """Construct complete current registration metadata.

    Parameters
    ----------
    conversation_id: str, optional
        Safe opaque identity. Defaults to "fixture-conversation".
    name: str, optional
        Visible name. Defaults to "Fixture conversation".
    created_at_utc: str, optional
        Original creation timestamp. Defaults to a fixed UTC timestamp.
    updated_at_utc: str, optional
        Last update timestamp. Defaults to the same fixed UTC timestamp.
    parent_conversation_id: str | None, optional
        Parent identity, or None for an independent conversation.
    origin_checkpoint_id: str | None, optional
        Captured branch checkpoint, or None when no checkpoint existed.
    origin_turn_count: int | None, optional
        Branch prefix length, or None for an independent conversation.

    Returns
    -------
    dict[str, object]
        Seven explicitly present registration fields.

    """

    return {
        "conversation_id": conversation_id,
        "name": name,
        "created_at_utc": created_at_utc,
        "updated_at_utc": updated_at_utc,
        "parent_conversation_id": parent_conversation_id,
        "origin_checkpoint_id": origin_checkpoint_id,
        "origin_turn_count": origin_turn_count,
    }


class FakeEmbedding:
    """Record document and query calls using stable three-component vectors."""

    def __init__(self):
        self.embedded = []
        self.queries = []

    def embed_documents(self, texts, *, purpose="documents"):
        self.embedded.extend(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return self._vector(text)

    @staticmethod
    def _vector(text):
        lower = text.lower()
        if "foldon" in lower:
            return [1.0, 0.0, 0.0]
        if "review" in lower:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]
