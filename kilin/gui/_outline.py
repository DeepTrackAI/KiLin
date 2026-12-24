"""Give the page the outline of a conversation.

The core makes the outline from the saved turns
(``kilin.conversation_outline``). This module writes it as the data of an
event. It decides nothing about its content.

Key Features
------------
- The same data for the conversation that the engine has open and for one that
  is only read, while the engine answers in another.

Module Structure
----------------
- ``outline_data``

    An outline as JSON-compatible data.

- ``saved_outline``

    The outline of saved turns that the engine has not loaded.

Examples
--------
>>> from kilin.conversation_outline import ConversationOutline
>>> from kilin.gui._outline import outline_data
>>> outline_data(ConversationOutline())["questions"]
0

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_outline import (
    NOT_FOUND,
    ConversationOutline,
    OutlineEntry,
    outline_conversation,
)
from kilin.project_behavior import effective_project_type

__all__ = ["outline_data", "saved_outline"]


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
        that the documents do not answer), the number of ``questions``, and
        the outline as a text to copy in ``markdown``.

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
        As from ``outline_data``, or None if the turns, the ratings or the
        project type cannot be read. The conversation can still be shown.

    """

    if turns is None:
        return None
    try:
        return outline_data(outline_conversation(
            turns, effective_project_type(root), FeedbackStore(root).load(),
        ))
    except (KeyError, OSError, TypeError, ValueError):
        return None
