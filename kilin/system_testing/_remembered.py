"""Follow through a recording what KíLín remembers.

The project trace tells which entry a click changed, and the trace of a chat
that a message was remembered. Neither has the words: these stand in the saved
chats and in ``memory/remembered.json``. This module puts the records together,
so that validation can compare them with the final file, and a single question
can be asked again with what KíLín knew then.

Key Features
------------
- An entry is identified by its message and its position there.
- Each step is checked against the result that the engine recorded.
- The revision of the file follows from step to step. It is a hash of the whole
  file, so an equal one at the end also stands for the words.

Module Structure
----------------
- ``EntryMark``

    An entry without its words.

- ``RememberedHistory``

    The entries and the chats kept out, after each recorded step.

- ``entry_marks``

    The entries of a project, as they are saved.

Examples
--------
>>> from kilin.system_testing._remembered import RememberedHistory
>>> RememberedHistory().marks
()

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from kilin.chat import USER_ROLE
from kilin.conversation_memory.remembered import (
    RememberedEntry, RememberedSnapshot,
)

__all__ = ["EntryMark", "RememberedHistory", "entry_marks"]


@dataclass(frozen=True, slots=True)
class EntryMark:
    """An entry without its words.

    Attributes
    ----------
    turn_uuid: str
        Turn of its message.
    role: str
        ``user`` or ``assistant``.
    number: int
        Position among the entries of the message.
    project: bool
        Whether it holds in the whole project.

    """

    turn_uuid: str
    role: str
    number: int
    project: bool

    def result(self) -> dict[str, object]:
        """Describe it as the engine does after a change.

        Returns
        -------
        dict[str, object]
            Position in the message, and whether it holds everywhere.

        """

        return {"number": self.number, "project": self.project}


def entry_marks(
    entries: Iterable[RememberedEntry],
) -> tuple[EntryMark, ...]:
    """Take the words from saved entries.

    Parameters
    ----------
    entries: Iterable[RememberedEntry]
        Entries in the order in which they count.

    Returns
    -------
    tuple[EntryMark, ...]
        The same without their words.

    """

    return tuple(EntryMark(*entry.key, entry.project) for entry in entries)


@dataclass(slots=True)
class RememberedHistory:
    """What KíLín remembers after each recorded step.

    Attributes
    ----------
    revision: str
        Revision of the file.
    kept_out: frozenset[str]
        Chats that the overview leaves out.
    marks: tuple[EntryMark, ...]
        Entries in the order in which they count.

    """

    revision: str = RememberedSnapshot().revision
    kept_out: frozenset[str] = field(default_factory=frozenset)
    marks: tuple[EntryMark, ...] = ()

    def said(self, result: Mapping[str, object], turn_uuid: str,
             made: Sequence[Mapping[str, object]]) -> None:
        """Add what a message asked to remember.

        Parameters
        ----------
        result: Mapping[str, object]
            Details of ``turn.to_remember.saved``.
        turn_uuid: str
            Its turn.
        made: Sequence[Mapping[str, object]]
            The entries that are saved with this turn.

        Raises
        ------
        ValueError
            If the record and the turn disagree.

        """

        revision = result.get("remembered_revision")
        if (not made or result.get("entries") != len(made)
                or not isinstance(revision, str)):
            raise ValueError("The entries of a message differ from its "
                             "record.")
        self.marks += tuple(
            EntryMark(turn_uuid, USER_ROLE, number, item["project"] is True)
            for number, item in enumerate(made, 1))
        self.revision = revision

    def changed(self, request: Mapping[str, object],
                result: Mapping[str, object]) -> None:
        """Apply a click of the user.

        Parameters
        ----------
        request: Mapping[str, object]
            What ``change_remembered`` was asked for.
        result: Mapping[str, object]
            Details of ``gui.conversation.remembered.saved``.

        Raises
        ------
        ValueError
            If the click does not follow the step before, or if the engine
            recorded another result.

        """

        operation = request.get("operation")
        names = ("operation", "conversation_id", "turn_uuid", "role",
                 "number")
        if any(request.get(name) != result.get(name) for name in names):
            raise ValueError("The saved change is not the requested one.")
        if request.get("expected_revision") != self.revision:
            raise ValueError("The change does not follow the previous one.")
        if operation in ("keep_out", "include"):
            chat = {request.get("conversation_id")}
            self.kept_out -= chat
            if operation == "keep_out":
                self.kept_out |= chat
        else:
            self._change_entries(request, result)
        if (result.get("kept_out") != sorted(self.kept_out)
                or not isinstance(result.get("revision"), str)):
            raise ValueError("The saved change differs from the requested "
                             "one.")
        self.revision = result["revision"]

    def _change_entries(self, request: Mapping[str, object],
                        result: Mapping[str, object]) -> None:
        """Change the entries of one message.

        Parameters
        ----------
        request: Mapping[str, object]
            Operation, message and position.
        result: Mapping[str, object]
            Its recorded ``entries`` afterwards.

        Raises
        ------
        ValueError
            If the operation is unknown, if it changes nothing, or if the
            engine recorded other entries.

        """

        operation, number = request.get("operation"), request.get("number")
        message = request.get("turn_uuid"), request.get("role")
        own = tuple(mark for mark in self.marks
                    if (mark.turn_uuid, mark.role) == message)
        chosen = tuple(mark for mark in own if number in (None, mark.number))
        recorded = result.get("entries")
        if not isinstance(recorded, list):
            raise ValueError("The entries after a change are missing.")
        if operation == "remember":
            # How many sentences there are, only the engine knows.
            added = () if own else tuple(
                EntryMark(*message, place, item.get("project") is True)
                for place, item in enumerate(recorded, 1))
            if not own and not added:
                raise ValueError("Nothing was remembered.")
            self.marks += added
        elif operation in ("forget", "for_project") and chosen:
            moved = tuple(replace(mark, project=True) for mark in chosen
                          if not mark.project)
            gone = chosen if operation == "forget" else tuple(
                mark for mark in chosen if not mark.project)
            self.marks = (*(mark for mark in self.marks if mark not in gone),
                          *(moved if operation == "for_project" else ()))
        else:
            raise ValueError("Unknown change of what KíLín remembers.")
        if recorded != [mark.result() for mark in self.marks
                        if (mark.turn_uuid, mark.role) == message]:
            raise ValueError("The saved entries differ from the requested "
                             "change.")
