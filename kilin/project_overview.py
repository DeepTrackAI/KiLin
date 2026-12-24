"""Give an overview of the chats of a project, from their outlines.

Like the outline of one chat, the overview is calculated from the saved turns
each time it is needed. It quotes them: no model is called, nothing is saved,
and the conversation files do not change.

Key Features
------------
- Every chat that is not deleted, with its topics and what came out of each
  question.
- Turns that several chats share, because one was branched from the other,
  count once. A branch lists only its own questions and tells which chat it
  continues.
- The user can keep a chat out. The others then list the turns that they share
  with it.
- What KíLín remembers in the whole project, and in each chat.
- The questions that the documents do not answer, over all chats.
- The overview can be written as a text to copy.

Module Structure
----------------
- ``outline_project``

    Overview of the saved chats of a project.

- ``ProjectOverview``, ``OverviewChat``, ``Continuation``

    The overview, one chat, and where a branch goes on.

Examples
--------
>>> from kilin.project_overview import ProjectOverview
>>> ProjectOverview("study").markdown()
'# study\\n\\n0 chats, 0 questions'

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.remembered import RememberedStore
from kilin.conversation_outline import (
    NOT_FOUND, ConversationOutline, OutlineEntry, OutlineTopic,
    outline_conversation, remembered_lines,
)
from kilin.conversation_format import _parse_utc_timestamp
from kilin.conversations import ConversationInfo, ConversationStore
from kilin.project_behavior import effective_project_type
from kilin.remembering import ListedEntry

__all__ = [
    "Continuation", "OverviewChat", "ProjectOverview", "outline_project",
]


@dataclass(frozen=True, slots=True)
class Continuation:
    """Where a branch goes on from another chat.

    Attributes
    ----------
    conversation_id: str
        Chat that lists the shared questions.
    name: str
        Its name.
    number: int
        Position of the last shared question.

    """

    conversation_id: str
    name: str
    number: int


@dataclass(frozen=True, slots=True)
class OverviewChat:
    """One chat of the overview.

    Attributes
    ----------
    conversation_id: str
        Identity of the chat.
    name: str
        Its name.
    last_question: str
        UTC time saved with its last question.
    outline: ConversationOutline
        Topics with the questions, and entries with the turns, that no other
        chat of the overview lists. Their numbers are positions in this chat.
        Entries for the whole project are listed in the overview itself.
    continues: Continuation | None
        The chat that lists the questions before them, for a branch.

    """

    conversation_id: str
    name: str
    last_question: str
    outline: ConversationOutline = ConversationOutline()
    continues: Continuation | None = None


@dataclass(frozen=True, slots=True)
class ProjectOverview:
    """The chats of a project.

    Attributes
    ----------
    name: str
        Name of the project.
    chats: tuple[OverviewChat, ...]
        Chats with at least one saved question, in the wanted order.
    kept_out: tuple[OverviewChat, ...]
        Chats that the user keeps out, without their outlines.
    revision: str
        Revision of the file with the chats that are kept out and with all
        entries.
    remembered: tuple[ListedEntry, ...]
        What KíLín remembers in the whole project, each with the chat that
        lists its turn, if there is one.

    """

    name: str
    chats: tuple[OverviewChat, ...] = ()
    kept_out: tuple[OverviewChat, ...] = ()
    revision: str = ""
    remembered: tuple[ListedEntry, ...] = ()

    @property
    def questions(self) -> int:
        """Count the questions of all chats.

        Returns
        -------
        int
            Questions in the outlines. Shared ones count once.

        """

        return sum(chat.outline.questions for chat in self.chats)

    def not_found(self) -> tuple[tuple[OverviewChat, OutlineEntry], ...]:
        """List the questions that the documents do not answer.

        Returns
        -------
        tuple[tuple[OverviewChat, OutlineEntry], ...]
            Each with its chat, in the order of the chats.

        """

        return tuple(
            (chat, entry) for chat in self.chats
            for entry in chat.outline.with_status(NOT_FOUND)
        )

    def markdown(self) -> str:
        """Write the overview as a text to copy.

        Returns
        -------
        str
            Name of the project, what KíLín remembers in it, then a section
            for each chat with its outline, and at the end the questions that
            the documents do not answer. Chats that are kept out do not
            appear.

        """

        parts = [f"# {self.name}", ", ".join((
            _counted(len(self.chats), "chat"),
            _counted(self.questions, "question")))]
        if self.remembered:
            parts += ["## Always remembered", "\n".join(
                remembered_lines(self.remembered, project=False))]
        for chat in self.chats:
            day = _local_day(chat.last_question)
            parts.append(f"## {chat.name}" + (f" ({day})" if day else ""))
            if chat.continues is not None:
                parts.append(f"Continues *{chat.continues.name}* after "
                             f"question {chat.continues.number}.")
            topics = chat.outline.markdown(missing=False)
            if topics:
                parts.append(topics)
        missing = self.not_found()
        if missing:
            parts += ["## Not found in the documents", "\n".join(
                f"- {entry.written()} (*{chat.name}*)"
                for chat, entry in missing)]
        return "\n\n".join(parts)


def _counted(number: int, name: str) -> str:
    """Count things in words.

    Parameters
    ----------
    number: int
        How many there are.
    name: str
        Name of one of them.

    Returns
    -------
    str
        Such as ``1 chat`` or ``3 chats``.

    """

    return f"{number} {name}{'' if number == 1 else 's'}"


def _local_day(saved: str) -> str:
    """Write the day of a saved time as the user's calendar has it.

    Parameters
    ----------
    saved: str
        UTC time of a turn, such as ``2026-12-24T10:15:00Z``.

    Returns
    -------
    str
        Date, such as ``2026-12-24``. Empty if the text is not a time.

    """

    try:
        moment = datetime.fromisoformat(saved)
    except ValueError:
        return ""
    return moment.astimezone().date().isoformat()


def _in_order(
    chats: list[tuple[ConversationInfo, OverviewChat]], order: Sequence[str],
) -> tuple[OverviewChat, ...]:
    """Put chats into the wanted order.

    Parameters
    ----------
    chats: list[tuple[ConversationInfo, OverviewChat]]
        Chats with their saved metadata.
    order: Sequence[str]
        Identifiers in the wanted order.

    Returns
    -------
    tuple[OverviewChat, ...]
        The named chats first, then those that changed last.

    """

    places = {identifier: place for place, identifier in enumerate(order)}
    latest = sorted(chats, reverse=True, key=lambda item: (
        _parse_utc_timestamp(item[0].updated_at_utc)))
    return tuple(chat for info, chat in sorted(latest, key=lambda item: (
        places.get(item[0].conversation_id, len(places)))))


def _own_questions(
    outline: ConversationOutline, known: dict[str, Continuation],
) -> tuple[ConversationOutline, Continuation | None]:
    """Take out of a chat what an earlier chat of the overview lists.

    Parameters
    ----------
    outline: ConversationOutline
        Outline of the complete chat.
    known: dict[str, Continuation]
        Turns that earlier chats list, with their places.

    Returns
    -------
    tuple[ConversationOutline, Continuation | None]
        The remaining questions, and where they go on.

    Notes
    -----
    If the first question of a topic is shared, the first remaining one gives
    the topic its title.

    """

    shared = [
        entry for topic in outline.topics for entry in topic.entries
        if entry.turn_uuid in known
    ]
    if not shared:
        return outline, None
    topics = (
        tuple(entry for entry in topic.entries
              if entry.turn_uuid not in known)
        for topic in outline.topics
    )
    own = replace(outline, topics=tuple(sorted(
        (OutlineTopic(entries) for entries in topics if entries),
        key=lambda topic: topic.entries[0].number)))
    last = max(shared, key=lambda entry: entry.number)
    return own, known[last.turn_uuid]


def _own_entries(
    chat: OverviewChat, known: dict[tuple[str, str, int], ListedEntry],
) -> tuple[ListedEntry, ...]:
    """List what KíLín remembers only in one chat.

    Parameters
    ----------
    chat: OverviewChat
        Chat with its complete outline.
    known: dict[tuple[str, str, int], ListedEntry]
        Entries of the turns of earlier chats, by their keys. Those of this
        chat are added, also the ones for the whole project.

    Returns
    -------
    tuple[ListedEntry, ...]
        Entries that no earlier chat lists and that hold only here.

    """

    own = []
    for item in chat.outline.remembered:
        if not item.number or item.entry.key in known:
            continue
        item = replace(item, conversation_id=chat.conversation_id,
                       name=chat.name)
        known[item.entry.key] = item
        if not item.entry.project:
            own.append(item)
    return tuple(own)


def outline_project(
    project_directory: str | Path, *, order: Sequence[str] = (),
) -> ProjectOverview:
    """Give an overview of the saved chats of a project.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Root of the KíLín workspace.
    order: Sequence[str], optional
        Identifiers of the chats in the wanted order. Others come after them,
        those that changed last first. Defaults to none.

    Returns
    -------
    ProjectOverview
        Chats that are not deleted and have at least one saved question.

    Raises
    ------
    ValueError
        If the project, the user's marks or the decisions about its chats are
        invalid. A conversation file that is invalid is left out instead, as
        in the list of chats.
    OSError
        If a file cannot be read.

    Notes
    -----
    A turn that several chats share belongs to the oldest one of them that is
    in the overview. This is the chat from which the others were branched, as
    long as it is not deleted and not kept out.

    """

    store = ConversationStore(project_directory)
    project = effective_project_type(store.project_directory)
    ratings = FeedbackStore(store.project_directory).load()
    decisions = RememberedStore(store.project_directory).load()
    complete: list[tuple[ConversationInfo, OverviewChat]] = []
    kept_out: list[tuple[ConversationInfo, OverviewChat]] = []
    for info, turns in store.saved_turns():
        if not turns:
            continue
        chat = OverviewChat(
            info.conversation_id, info.name, str(turns[-1]["timestamp"]))
        if info.conversation_id in decisions.kept_out:
            kept_out.append((info, chat))
        else:
            complete.append((info, replace(chat, outline=outline_conversation(
                turns, project, ratings, decisions))))
    complete.sort(key=lambda item: (
        _parse_utc_timestamp(item[0].created_at_utc),
        item[0].conversation_id))
    known: dict[str, Continuation] = {}
    said: dict[tuple[str, str, int], ListedEntry] = {}
    chats = []
    for info, chat in complete:
        own, continues = _own_questions(chat.outline, known)
        own = replace(own, remembered=_own_entries(chat, said))
        known.update({
            entry.turn_uuid: Continuation(
                chat.conversation_id, chat.name, entry.number)
            for topic in own.topics for entry in topic.entries
        })
        chats.append((info, replace(chat, outline=own, continues=continues)))
    return ProjectOverview(
        store.project_directory.name, _in_order(chats, order),
        _in_order(kept_out, order), decisions.revision,
        tuple(said.get(entry.key, ListedEntry(entry))
              for entry in decisions.entries if entry.project))
