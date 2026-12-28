"""Remember a message that the user points at.

"Remember this" under a message does with a click what "Remember that ..."
does in words. Of the user's own message KíLín keeps what the message asks to
remember, or else the whole message. Of an answer it keeps the one sentence
that was saved with it, because a whole answer would fill every later prompt.

Key Features
------------
- No model is called: the sentence is the one from the outline of the chat.
- The words are the ones that the user sees. They can be removed, not edited.

Module Structure
----------------
- ``words_to_remember``

    The entries that a message gives.

- ``remember_message``

    Find a saved message and remember it.

Examples
--------
>>> from types import SimpleNamespace
>>> from kilin.remember_message import words_to_remember
>>> words_to_remember(SimpleNamespace(question="The lamp is broken."), "user")
(Entry(text='The lamp is broken.', project=False),)

"""

from __future__ import annotations

from pathlib import Path
import re
from types import SimpleNamespace
from typing import Final

from kilin.chat import USER_ROLE
from kilin.conversation_memory.models import (
    FeedbackRole, require_feedback_role,
)
from kilin.conversation_memory.remembered import (
    RememberedSnapshot, RememberedStore,
)
from kilin.conversation_outline import saved_sentence
from kilin.conversations import ConversationStore
from kilin.remembering import REMEMBERING
from kilin.to_remember import Entry, to_remember

__all__ = ["remember_message", "words_to_remember"]

# The list that the app adds under a message with attached files.
_ATTACHED: Final[re.Pattern[str]] = re.compile(
    r"\n\nAttached files:\n(?:- [^\n]+(?:\n|$))+$")


def words_to_remember(
    turn: object, role: FeedbackRole,
) -> tuple[Entry, ...]:
    """Return what KíLín keeps of a message.

    Parameters
    ----------
    turn: object
        Saved turn with its question, answer and parameters.
    role: FeedbackRole
        ``user`` for the user's message, ``assistant`` for the answer.

    Returns
    -------
    tuple[Entry, ...]
        For the user's message, its sentences to remember, or all of it. For
        an answer, the sentence that was saved with it.

    Raises
    ------
    ValueError
        If the answer has no such sentence, or only tells what is in the chat.

    """

    require_feedback_role(role)
    if role == USER_ROLE:
        message = _ATTACHED.sub("", turn.question).strip()
        found = to_remember(message)
        return found.entries if found is not None else (Entry(message),)
    quotes = ("about_chat" in turn.parameters
              or turn.parameters.get("intent") == REMEMBERING.intent_id)
    sentence = "" if quotes else saved_sentence(turn)
    if not sentence:
        raise ValueError(
            "This answer has no sentence to remember. Write in a message "
            "what KíLín should remember.")
    return (Entry(sentence),)


def remember_message(
    project_directory: str | Path, conversation_id: str, turn_uuid: str,
    role: FeedbackRole, *, expected_revision: str | None = None,
) -> RememberedSnapshot:
    """Remember a saved message in its chat.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Root of the KíLín workspace.
    conversation_id: str
        Chat of the project that has the turn.
    turn_uuid: str
        Turn of the message.
    role: FeedbackRole
        ``user`` for the user's message, ``assistant`` for the answer.
    expected_revision: str | None, optional
        Revision of the file that the caller read. None, the default, changes
        the latest state.

    Returns
    -------
    RememberedSnapshot
        Everything that KíLín remembers after that. It holds in the whole
        project if the words say so, otherwise in the chat.

    Raises
    ------
    ValueError
        If there is no such message, if it has nothing to keep or is too
        long, or if the chat would have too many entries.
    RememberedConflictError
        If the file is not the one that the caller read.
    OSError
        If the file cannot be written.

    """

    turn = next((
        turn for info, turns in ConversationStore(
            project_directory).saved_turns()
        if info.conversation_id == conversation_id for turn in turns
        if turn["conversation_turn_uuid"] == turn_uuid), None)
    if turn is None:
        raise ValueError("The message does not belong to the chat.")
    return RememberedStore(project_directory).remember(
        conversation_id, turn_uuid, role,
        words_to_remember(SimpleNamespace(**turn), role),
        expected_revision=expected_revision)
