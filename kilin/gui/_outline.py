"""Give the page the outline of a conversation and the overview of a project.

The core makes them from the saved turns (``kilin.conversation_outline``,
``kilin.project_overview``). This module writes them as the data of events. It
decides nothing about their content.

Key Features
------------
- The same data for the conversation that the engine has open and for one that
  is only read, while the engine answers in another.

Module Structure
----------------
- ``outline_data``

    An outline as JSON-compatible data.

- ``remembered_data``

    What KíLín remembers in the conversation, as a part of these data.

- ``saved_outline``

    The outline of saved turns that the engine has not loaded.

- ``overview_data``

    An overview as JSON-compatible data.

Examples
--------
>>> from kilin.conversation_outline import ConversationOutline
>>> from kilin.gui._outline import outline_data
>>> outline_data(ConversationOutline())["questions"]
0

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.remembered import RememberedStore
from kilin.conversation_outline import (
    NOT_FOUND,
    ConversationOutline,
    OutlineEntry,
    outline_conversation,
)
from kilin.project_behavior import effective_project_type
from kilin.project_overview import ProjectOverview
from kilin.remembering import ListedEntry

__all__ = [
    "outline_data", "overview_data", "remembered_data", "saved_outline",
]


def _entry(entry: OutlineEntry) -> dict[str, object]:
    """Describe one question.

    Parameters
    ----------
    entry: OutlineEntry
        Question of the core's outline.

    Returns
    -------
    dict[str, object]
        Position in the saved conversation, identity of the turn, question,
        what came out of it, and its status.

    """

    return {
        "number": entry.number, "turn_uuid": entry.turn_uuid,
        "question": entry.question, "outcome": entry.outcome,
        "status": entry.status,
    }


def _listed(item: ListedEntry) -> dict[str, object]:
    """Describe something that KíLín remembers.

    Parameters
    ----------
    item: ListedEntry
        Entry of the core's list.

    Returns
    -------
    dict[str, object]
        ``turn_uuid``, ``role`` and ``number`` identify it for a change;
        ``text`` and ``project`` tell what holds, and whether in the whole
        project. ``question`` is the position of its turn, or 0, in the chat
        with this ``conversation_id`` and ``name``; both are empty in the
        outline of one chat.

    """

    return {
        **asdict(item.entry), "question": item.number,
        "conversation_id": item.conversation_id, "name": item.name,
    }


def remembered_data(outline: ConversationOutline) -> dict[str, object]:
    """Write what KíLín remembers in a conversation as the data of an event.

    Parameters
    ----------
    outline: ConversationOutline
        Outline made by the core.

    Returns
    -------
    dict[str, object]
        ``remembered``, the entries that hold there, in the order in which
        they count; ``forgotten``, the positions of the confirmations that no
        longer hold; and the ``revision`` that a change has to name.

    """

    return {
        "remembered": [_listed(item) for item in outline.remembered],
        "forgotten": list(outline.forgotten),
        "revision": outline.revision,
    }


def outline_data(outline: ConversationOutline) -> dict[str, object]:
    """Write an outline as the data of an event.

    Parameters
    ----------
    outline: ConversationOutline
        Outline made by the core.

    Returns
    -------
    dict[str, object]
        ``topics`` (each a list of questions), ``not_found`` (the questions
        that the documents do not answer), the number of ``questions``, what
        ``remembered_data`` gives, and the outline as a text to copy in
        ``markdown``.

    """

    return {
        "topics": [
            [_entry(entry) for entry in topic.entries]
            for topic in outline.topics
        ],
        "not_found": [
            _entry(entry) for entry in outline.with_status(NOT_FOUND)
        ],
        "questions": outline.questions,
        **remembered_data(outline),
        "markdown": outline.markdown(),
    }


def saved_outline(
    root: Path, turns: Sequence[Mapping[str, object]] | None,
) -> dict[str, object] | None:
    """Outline saved turns without the engine.

    Parameters
    ----------
    root: pathlib.Path
        Open project folder.
    turns: Sequence[Mapping[str, object]] | None
        Turns as they are saved, or None if they could not be read.

    Returns
    -------
    dict[str, object] | None
        As from ``outline_data``, or None if the turns, the ratings, what
        KíLín remembers or the project type cannot be read. The conversation
        can still be shown.

    """

    if turns is None:
        return None
    try:
        return outline_data(outline_conversation(
            turns, effective_project_type(root), FeedbackStore(root).load(),
            RememberedStore(root).load(),
        ))
    except (KeyError, OSError, TypeError, ValueError):
        return None


def overview_data(overview: ProjectOverview) -> dict[str, object]:
    """Write the overview of a project as the data of an event.

    Parameters
    ----------
    overview: ProjectOverview
        Overview made by the core.

    Returns
    -------
    dict[str, object]
        ``name`` of the project; ``chats``, each with ``conversation_id``,
        ``name``, ``last_question`` (its time), ``continues`` (chat, name and
        ``number`` of the last question shared with another chat, or None),
        ``topics`` as in ``outline_data``, the number of ``questions``, and
        ``remembered`` for what holds only there; ``remembered`` for the whole
        project; ``not_found``, the questions that the documents do not
        answer, with their chats; ``kept_out``, the chats that the user keeps
        out; the number of all ``questions``; the ``revision`` that a change
        of ``kept_out`` or ``remembered`` has to name; and the text to copy in
        ``markdown``.

    """

    return {
        "name": overview.name,
        "chats": [{
            "conversation_id": chat.conversation_id, "name": chat.name,
            "last_question": chat.last_question,
            "continues": (
                None if chat.continues is None else asdict(chat.continues)),
            "topics": [[_entry(entry) for entry in topic.entries]
                       for topic in chat.outline.topics],
            "questions": chat.outline.questions,
            "remembered": [
                _listed(item) for item in chat.outline.remembered],
        } for chat in overview.chats],
        "remembered": [_listed(item) for item in overview.remembered],
        "not_found": [{
            **_entry(entry), "conversation_id": chat.conversation_id,
            "name": chat.name,
        } for chat, entry in overview.not_found()],
        "kept_out": [{
            "conversation_id": chat.conversation_id, "name": chat.name,
        } for chat in overview.kept_out],
        "questions": overview.questions,
        "revision": overview.revision,
        "markdown": overview.markdown(),
    }
