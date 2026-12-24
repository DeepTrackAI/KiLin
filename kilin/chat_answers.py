"""Answer questions about the chat and the project from the saved turns.

"What have we discussed?", "What is still open?" and "Summarize this chat." are
answered with the outline. No model is called, so nothing can be added or mixed
up, and the documents are not searched. Every answer says so.

Key Features
------------
- "We" means the chat in which the question is asked. The other chats of the
  project are used if the question names them, or if this one has no questions
  yet. The answer tells which ones it shows.
- A chat that the user keeps out of the project overview is not listed.
- Turns that the user rejected, and earlier questions about the chat, are not
  listed either.
- Each line of an answer has a reference to its saved turn, so that a user
  interface can link it.

Module Structure
----------------
- ``answer_from_chats``

    Answer a recognized question, or tell that there is nothing to show.

- ``ChatAnswer``, ``ChatReference``

    The answer, and the saved turn behind one of its lines.

Examples
--------
>>> from kilin.chat_answers import ChatReference
>>> ChatReference("chat", "turn", 3).record()
{'conversation_id': 'chat', 'turn_uuid': 'turn', 'number': 3}

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kilin.about_chat import (
    COVERED, OPEN, OTHER_CHATS, PROJECT, SUMMARY, THIS_CHAT, ChatQuestion,
)
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_outline import (
    NOT_FOUND, UNANSWERED, ConversationOutline, OutlineEntry,
    outline_conversation,
)
from kilin.project_overview import OverviewChat, outline_project
from kilin.project_type import (
    HISTORY_POLICY_RELEVANT, RETRIEVAL_MODE_NONE, RETRIEVAL_STRATEGY_HYBRID,
    Intent, ProjectType,
)

__all__ = [
    "ABOUT_THE_CHAT", "ChatAnswer", "ChatReference", "answer_from_chats",
]

# Intent that is saved with such an answer. No project type has it, so the
# router never chooses it, and the conversation memory does not keep the turn.
ABOUT_THE_CHAT: Final[Intent] = Intent(
    "about_the_chat", "Questions about the chat or the project itself.",
    system_prompt="", answer_guidance="",
    history_policy=HISTORY_POLICY_RELEVANT,
    retrieval_mode=RETRIEVAL_MODE_NONE,
    retrieval_strategy=RETRIEVAL_STRATEGY_HYBRID,
    memory_indexing="never", memory_read=False,
)

# Lines of one answer. An outline can be much longer, and an answer goes into
# the history of the next question.
_MOST_LINES: Final[int] = 60
_NOT_SEARCHED: Final[str] = "The documents were not searched."
_TITLES: Final[dict[str, str]] = {
    COVERED: "Topics in {place}",
    OPEN: "Not answered in {place}",
    SUMMARY: "Outline of {place}",
}
_PLACES: Final[dict[str, str]] = {
    THIS_CHAT: "this chat",
    OTHER_CHATS: "the other chats",
    PROJECT: "this project",
}


@dataclass(frozen=True, slots=True)
class ChatReference:
    """The saved turn behind one line of an answer.

    Attributes
    ----------
    conversation_id: str
        Chat of the turn; empty for one that is not saved yet.
    turn_uuid: str
        Identity of the turn. A branch keeps it.
    number: int
        One-based position of the turn in this chat.

    """

    conversation_id: str
    turn_uuid: str
    number: int

    def record(self) -> dict[str, object]:
        """Write the reference as it is saved with an answer.

        Returns
        -------
        dict[str, object]
            Its fields.

        """

        return {
            "conversation_id": self.conversation_id,
            "turn_uuid": self.turn_uuid,
            "number": self.number,
        }


@dataclass(frozen=True, slots=True)
class ChatAnswer:
    """An answer that was put together from saved turns.

    Attributes
    ----------
    question: ChatQuestion
        What was asked.
    where: str
        What the answer shows: ``chat``, ``other_chats`` or ``project``.
    text: str
        The answer as Markdown text, without dates.
    summary: str
        The answer in one sentence, for later routing.
    references: tuple[ChatReference, ...]
        One for each list item, in their order.
    numbers: tuple[int, ...]
        Positions of the turns of this chat among them, in ascending order.

    """

    question: ChatQuestion
    where: str
    text: str
    summary: str
    references: tuple[ChatReference, ...]
    numbers: tuple[int, ...] = ()

    @property
    def activity(self) -> str:
        """Tell what KíLín does for this answer.

        Returns
        -------
        str
            Label for the progress of the answer.

        """

        return f"Reading the outline of {_PLACES[self.where]}"

    def record(self) -> dict[str, object]:
        """Describe the answer as it is saved with its turn.

        Returns
        -------
        dict[str, object]
            Kind of the question, and what the answer shows.

        """

        return {"kind": self.question.kind, "where": self.where}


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


def _lines(
    outline: ConversationOutline, kind: str,
) -> tuple[tuple[str, OutlineEntry], ...]:
    """Write what an outline tells about a question.

    Parameters
    ----------
    outline: ConversationOutline
        Outline of one chat.
    kind: str
        Kind of the question.

    Returns
    -------
    tuple[tuple[str, OutlineEntry], ...]
        Items of a Markdown list with their questions: the topics, the
        questions without an answer, or all questions.

    """

    if kind == SUMMARY:
        return outline.lines()
    if kind == OPEN:
        return tuple(
            (f"- {entry.line()}", entry) for entry in sorted(
                (*outline.with_status(NOT_FOUND),
                 *outline.with_status(UNANSWERED)),
                key=lambda entry: entry.number))
    return tuple(
        (f"- {topic.entries[0].line(title=True)}" + (
            f" (and {_counted(len(topic.entries) - 1, 'more question')})"
            if len(topic.entries) > 1 else ""), topic.entries[0])
        for topic in outline.topics)


def _latest(
    lines: Sequence[tuple[str, OutlineEntry]], most: int,
) -> tuple[Sequence[tuple[str, OutlineEntry]], str]:
    """Keep the last lines of a long list.

    Parameters
    ----------
    lines: Sequence[tuple[str, OutlineEntry]]
        Lines with their questions.
    most: int
        Largest number of lines.

    Returns
    -------
    tuple[Sequence[tuple[str, OutlineEntry]], str]
        The last lines, from the beginning of a topic on if there is one, and
        a sentence that tells where they begin. Empty for a complete list.

    """

    if len(lines) <= most:
        return lines, ""
    kept = lines[-most:]
    start = next((position for position, (line, _) in enumerate(kept)
                  if line.startswith("- ")), 0)
    kept = kept[start:]
    return kept, f"This list begins with question {kept[0][1].number}."


def _listed(
    question: ChatQuestion, where: str, chats: Sequence[OverviewChat],
    source: str,
) -> ChatAnswer:
    """List what the outlines of some chats tell about a question.

    Parameters
    ----------
    question: ChatQuestion
        Question about a chat or the project.
    where: str
        What the chats are: ``chat``, ``other_chats`` or ``project``.
    chats: Sequence[OverviewChat]
        Chats with their outlines, in the order of the answer.
    source: str
        Sentence that tells where the answer comes from.

    Returns
    -------
    ChatAnswer
        A list for each chat that has something to tell.

    """

    place = _PLACES[where]
    title = _TITLES[question.kind].format(place=place)
    parts, references = [f"**{title}**"], []
    left, not_listed = _MOST_LINES, 0
    for chat in chats:
        lines = _lines(chat.outline, question.kind)
        if not lines:
            continue
        if not left:
            not_listed += 1
            continue
        lines, begins = _latest(lines, left)
        left -= len(lines)
        if where != THIS_CHAT:
            parts.append(f"**{chat.name}**" + (
                f" (continues *{chat.continues.name}* after question "
                f"{chat.continues.number})" if chat.continues else ""))
        parts += filter(None, (begins, "\n".join(line for line, _ in lines)))
        entries = [entry for _, entry in lines]
        if where == THIS_CHAT and question.kind == SUMMARY:
            missing = chat.outline.with_status(NOT_FOUND)
            if missing and not begins:
                parts += ["**Not found in the documents**", "\n".join(
                    f"- {entry.written()}" for entry in missing)]
                entries += missing
        references += [ChatReference(
            chat.conversation_id, entry.turn_uuid, entry.number,
        ) for entry in entries]
    if not references:
        parts.append(f"Every question in {place} was answered.")
    if not_listed:
        parts.append(f"{_counted(not_listed, 'more chat')} not listed here.")
    parts.append(f"*{source} {_NOT_SEARCHED}*")
    return ChatAnswer(
        question, where, "\n\n".join(parts),
        f"{title}: listed from the saved questions.", tuple(references),
        tuple(sorted({item.number for item in references}))
        if where == THIS_CHAT else (),
    )


def answer_from_chats(
    question: ChatQuestion, project_directory: str | Path,
    turns: Sequence[object], project: ProjectType, *,
    conversation_id: str = "",
) -> ChatAnswer | None:
    """Answer a question about the chat or the project from saved turns.

    Parameters
    ----------
    question: ChatQuestion
        What ``about_chat`` recognized.
    project_directory: str | pathlib.Path
        Root of the KíLín workspace.
    turns: Sequence[object]
        Turns of the chat in which it is asked.
    project: ProjectType
        Effective project type.
    conversation_id: str, optional
        Identity of this chat. Defaults to an empty text for one that is not
        saved yet.

    Returns
    -------
    ChatAnswer | None
        The answer. None if there are no questions to list, and for what the
        outline does not tell: what was said about a topic, the decisions,
        what KíLín should remember, and a text of a wanted length or form.
        Such a question is answered like any other.

    Raises
    ------
    ValueError
        If the user's marks or the decisions about the chats are invalid.
    OSError
        If a file cannot be read.

    """

    if question.formatted or question.kind not in _TITLES:
        return None
    where = question.where
    if where == THIS_CHAT:
        outline = outline_conversation(
            turns, project, FeedbackStore(project_directory).load())
        if outline.questions:
            return _listed(question, where, (OverviewChat(
                conversation_id, "", "", outline),),
                "This comes from the outline of this chat.")
    overview = outline_project(project_directory)
    chats = tuple(chat for chat in overview.chats if chat.outline.topics and (
        where != OTHER_CHATS or chat.conversation_id != conversation_id))
    if not chats:
        return None
    source = ("This chat has no questions yet, so this comes from the "
              "overview of the project" if where == THIS_CHAT else
              "This comes from the outlines of the other chats"
              if where == OTHER_CHATS else
              "This comes from the overview of the project")
    if overview.kept_out:
        kept = _counted(len(overview.kept_out), "chat")
        source += f", without {kept} that you keep out of it"
    return _listed(question, PROJECT if where == THIS_CHAT else where, chats,
                   source + ".")
