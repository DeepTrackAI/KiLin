"""Take note of what the user only tells.

"The first ferry leaves at 7:10 now." asks for nothing. Read as a question, it
gets an answer such as "The documents do not mention this time." So such a
message has an intent of its own, for all project types. KíLín looks for a few
passages about it, and the answering model writes a note: what holds now, what
in the files no longer fits, and a question only if something has to be
decided.

Key Features
------------
- A model tells such messages from requests (``kilin.answering``); the router
  model is not asked, and it cannot choose this intent.
- The model is told to give no source for what the user says, and not to write
  that the files are silent about it.
- The message is not added to what KíLín remembers. ``kilin.remembering`` is
  for that.

Module Structure
----------------
- ``STATEMENT``

    Intent that is saved with a note.

- ``intent_of``

    Find an intent of a project type, or this one.

- ``note_prompt``

    Write the message for the answering model.

Examples
--------
>>> from kilin.statements import note_prompt
>>> note_prompt("We take the night train.").splitlines()[1]
'We take the night train.'

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Final

from kilin._instructions import CONDITIONAL_PROMPTS
from kilin.project_type import (
    HISTORY_POLICY_RECENT, RETRIEVAL_MODE_NONE, RETRIEVAL_MODE_SEARCH,
    RETRIEVAL_STRATEGY_HYBRID, Intent, ProjectType,
)

__all__ = ["STATEMENT", "intent_of", "note_prompt"]

# The usual instructions about evidence make a model write that the documents
# do not mention what the user says, so they are left out. A change of the
# words here and below needs trials with small and large models.
STATEMENT: Final[Intent] = Intent(
    "statement", "What the user tells without asking for anything.",
    system_prompt=(
        "The user's last message is no question: it tells you something. "
        "Take note of it in one to three short sentences. No file has to "
        "confirm it."
    ),
    answer_guidance="",
    history_policy=HISTORY_POLICY_RECENT,
    retrieval_mode=RETRIEVAL_MODE_SEARCH,
    retrieval_strategy=RETRIEVAL_STRATEGY_HYBRID,
    memory_read=False,
    conditional_prompts=tuple(
        (name, "Behind what a file says, put the number of its passage."
         if name == "evidence_available" else False)
        for name in CONDITIONAL_PROMPTS),
    conditional_answer_guidance=tuple(
        (name, False) for name in CONDITIONAL_PROMPTS),
)

_NOTE: Final[str] = (
    "Take note of this message, in its own language:\n"
    "- First one short sentence with what holds now, such as \"Noted: ...\". "
    "The user says it, not a file, so it gets no citation number."
)
_FILES: Final[str] = (
    "- Then, only if a passage above gives something that this message "
    "changes, or the value that counts from now on: one short sentence with "
    "what the passage says, and its number."
)
_DECISION: Final[str] = (
    "- Then, only if something has to be decided because of it: one short "
    "question about that.\n"
    "Write nothing else. Do not say what the files do not mention, do not "
    "sum up passages, do not offer help, and do not promise to remember or "
    "to change anything.\n"
    "If the message asks for something after all, do that instead."
)


def intent_of(project: ProjectType, intent_id: object) -> Intent | None:
    """Find an intent of a project type, or the one for statements.

    Parameters
    ----------
    project: ProjectType
        Project type with its intents.
    intent_id: object
        Identifier from a route or a saved turn.

    Returns
    -------
    Intent | None
        The intent. The one for statements does not search if the default
        intent of the project type answers without documents. None for any
        other identifier that the project type does not have.

    """

    own = project.intents.get(intent_id) if isinstance(
        intent_id, str) else None
    if own is not None or intent_id != STATEMENT.intent_id:
        return own
    default = project.intents[project.default_intent]
    if default.tool is None and default.retrieval_mode == RETRIEVAL_MODE_NONE:
        return replace(STATEMENT, retrieval_mode=RETRIEVAL_MODE_NONE)
    return STATEMENT


def note_prompt(
    message: str, passages: Sequence[str] = (), others: Sequence[str] = (),
    *, asked: str | None = None,
) -> str:
    """Write the message for the model that takes note.

    Parameters
    ----------
    message: str
        What the user tells.
    passages: Sequence[str], optional
        Numbered passages of the files, found with its words. Defaults to
        none.
    others: Sequence[str], optional
        Other sections, such as short forms of earlier turns and what the
        user asked to remember. Defaults to none.
    asked: str | None, optional
        The question of KíLín that the message replies to ("Yes."). Defaults
        to ``None``.

    Returns
    -------
    str
        The message, the passages and how to take note of it. The rule about
        passages is left out if there are none.

    """

    if asked:
        message = f"{message}\n(This replies to your question: {asked})"
    return "\n\n".join((
        f"Message of the user:\n{message}",
        *(("Passages from the files of the project:", *passages)
          if passages else ()),
        *others,
        "\n".join((_NOTE, *((_FILES,) if passages else ()), _DECISION)),
        f"The message again:\n{message}",
    ))
