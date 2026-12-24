"""Confirm what the user asked KíLín to remember.

"From now on, all lengths are in micrometres." asks for nothing else. KíLín
answers it with a fixed text that repeats the user's words. No model is called
and nothing is searched. A message that also asks for something is answered as
usual, and its sentence is remembered next to that.

Key Features
------------
- The confirmation tells whether the words hold for the chat or the project.
- A chat with too many entries gets no further one, and the answer says so.
- A confirmation whose entry was removed is no longer shown to a model.

Module Structure
----------------
- ``Confirmation``

    What is remembered of a message, and the answer to one that asks for
    nothing else.

- ``not_remembered``

    Tell that there is no place for further entries.

- ``forgotten_turns``

    Find the confirmations that no longer hold.

- ``REMEMBERING``

    Intent that is saved with a confirmation.

Examples
--------
>>> from kilin.remembering import Confirmation
>>> from kilin.to_remember import Entry
>>> Confirmation((Entry("Always answer in German."),)).text
"I'll remember this for this chat: \u201cAlways answer in German.\u201d"

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from kilin.conversation_memory.remembered import (
    RememberedEntry, RememberedLimitError,
)
from kilin.project_type import (
    HISTORY_POLICY_RELEVANT, RETRIEVAL_MODE_NONE, RETRIEVAL_STRATEGY_HYBRID,
    Intent,
)
from kilin.regeneration import REPLACES_FIELD
from kilin.to_remember import Entry

__all__ = [
    "REMEMBERING", "Confirmation", "forgotten_turns", "not_remembered",
]

# No project type has this intent, so the router never chooses it. The
# conversation memory does not keep the turn: the entry is what counts, and
# it can be removed.
REMEMBERING: Final[Intent] = Intent(
    "remembering", "What the user asks KíLín to remember.",
    system_prompt="", answer_guidance="",
    history_policy=HISTORY_POLICY_RELEVANT,
    retrieval_mode=RETRIEVAL_MODE_NONE,
    retrieval_strategy=RETRIEVAL_STRATEGY_HYBRID,
    memory_indexing="never", memory_read=False,
)


def _quoted(entry: Entry) -> str:
    """Write an entry in quotation marks.

    Parameters
    ----------
    entry: Entry
        Something to remember.

    Returns
    -------
    str
        The user's words. Double marks, because a message often has single
        ones: "Never use the word 'bloom'."

    """

    return f"\u201c{entry.text}\u201d"


@dataclass(frozen=True, slots=True)
class Confirmation:
    """What KíLín does with the sentences to remember of one message.

    Attributes
    ----------
    entries: tuple[Entry, ...]
        At least one sentence, in the order of the message.
    asks: bool
        Whether the message also asks for something. It is then answered as
        usual, and this is not its answer.
    refused: bool
        Whether they are not remembered, because the chat has too many
        entries.

    """

    entries: tuple[Entry, ...]
    asks: bool = False
    refused: bool = False

    @property
    def intent(self) -> Intent:
        """Return the intent that is saved with the answer.

        Returns
        -------
        Intent
            ``REMEMBERING``.

        """

        return REMEMBERING

    @property
    def shortcut(self) -> str:
        """Tell in the routing decision why no router was asked.

        Returns
        -------
        str
            Name of the rule.

        """

        return "to_remember"

    @property
    def numbers(self) -> tuple[int, ...]:
        """List the earlier turns that the answer uses.

        Returns
        -------
        tuple[int, ...]
            None of them.

        """

        return ()

    @property
    def related(self) -> tuple[int, ...]:
        """List the earlier turns that the message is about.

        Returns
        -------
        tuple[int, ...]
            None of them: the words speak for themselves.

        """

        return ()

    @property
    def activity(self) -> str:
        """Tell what KíLín does for this answer.

        Returns
        -------
        str
            Label for the progress of the answer.

        """

        return "Saving what to remember"

    @property
    def text(self) -> str:
        """Write the answer.

        Returns
        -------
        str
            For the chat and for the project, what is remembered, word for
            word.

        """

        if self.refused:
            return not_remembered(self.entries)
        parts = []
        for project, place in ((False, "this chat"),
                               (True, "the whole project")):
            words = [_quoted(entry) for entry in self.entries
                     if entry.project is project]
            if words:
                parts.append(f"I'll remember this for {place}:" + (
                    f" {words[0]}" if len(words) == 1 else
                    "\n\n" + "\n".join(f"- {text}" for text in words)))
        return "\n\n".join(parts)

    @property
    def summary(self) -> str:
        """Write the answer in one sentence, for later routing.

        Returns
        -------
        str
            What KíLín does with the message.

        """

        if self.refused:
            return "KíLín does not remember it."
        return "KíLín remembers it for " + (
            "the whole project." if all(
                entry.project for entry in self.entries) else "this chat.")

    def parameters(self) -> dict[str, object]:
        """Return what is saved with this answer only.

        Returns
        -------
        dict[str, object]
            Nothing: what a message asks to remember is saved with every
            turn that has it.

        """

        return {}


def not_remembered(entries: Sequence[Entry]) -> str:
    """Tell that a chat has too many entries.

    Parameters
    ----------
    entries: Sequence[Entry]
        Sentences that are not remembered.

    Returns
    -------
    str
        The words, why, and what the user can do.

    """

    words = ", ".join(_quoted(entry) for entry in entries)
    return f"This is not remembered: {words}\n\n{RememberedLimitError()}"


def forgotten_turns(
    turns: Iterable[tuple[str, Mapping[str, object]]],
    entries: Iterable[RememberedEntry],
) -> frozenset[int]:
    """Find the confirmations of a chat that no longer hold.

    Parameters
    ----------
    turns: Iterable[tuple[str, Mapping[str, object]]]
        Identity and saved parameters of all its turns, in their order.
    entries: Iterable[RememberedEntry]
        What KíLín remembers.

    Returns
    -------
    frozenset[int]
        One-based positions of the confirmations without an entry, because
        the user removed it or there was no place for it. A regenerated one
        has the entries of the turn that it replaces.

    """

    known = {entry.turn_uuid for entry in entries}
    forgotten = set()
    for number, (identity, parameters) in enumerate(turns, 1):
        if parameters.get(REPLACES_FIELD) in known:
            known.add(identity)
        if (parameters.get("intent") == REMEMBERING.intent_id
                and identity not in known):
            forgotten.add(number)
    return frozenset(forgotten)
