"""Answer questions about the chat and the project from the saved turns.

"What did we decide about the laser?" is answered with the turns themselves:
the user's words, and the sentence that KíLín saved with its answer. "What have
we discussed?", "What is still open?" and "Summarize this chat." are answered
with the outline, and "What have we decided?" with what the user asked KíLín to
remember. No model is called, so nothing can be added or mixed up, and the
documents are not searched. Every answer says so.

Key Features
------------
- The user's own words come first and as they are. Only a very long message is
  shortened.
- "We" means the chat in which the question is asked. The other chats of the
  project are used if the question names them, if this chat does not mention
  the topic, or if it has no questions yet. The answer tells which ones it
  shows.
- A chat that the user keeps out of the project overview is quoted only in
  itself.
- "What do you remember about the laser?" gives what KíLín always remembers
  about it, then the quotes.
- Turns that the user rejected, and earlier questions about the chat, are
  neither listed nor quoted. What KíLín confirmed is quoted as long as it
  remembers it.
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
from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Final

from kilin.about_chat import (
    COVERED, DECIDED, OPEN, OTHER_CHATS, PROJECT, REMEMBERED, SUMMARY,
    THIS_CHAT, TOPIC, ChatQuestion, about_chat,
)
from kilin.conversation_format import _parse_utc_timestamp
from kilin.conversation_memory.feedback import FeedbackSnapshot, FeedbackStore
from kilin.conversation_memory.recall import recall_topic
from kilin.conversation_memory.remembered import (
    RememberedSnapshot, RememberedStore,
)
from kilin.conversation_outline import (
    NOT_FOUND, UNANSWERED, ConversationOutline, OutlineEntry,
    outline_conversation, remembered_lines,
)
from kilin.conversations import ConversationStore
from kilin.topic_turns import (
    SavedChat, SavedTurn, choose_turns, is_about, passage_about,
)
from kilin.project_overview import OverviewChat, outline_project
from kilin.remembering import ListedEntry
from kilin.to_remember import is_wish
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
# "What do you remember about the laser?" does not say anything about it.
_RECALLS: Final[re.Pattern[str]] = re.compile(
    r"\byou (?:still )?(?:remember|recall)\b", re.I)
_TITLES: Final[dict[str, str]] = {
    COVERED: "Topics in {place}",
    OPEN: "Not answered in {place}",
    SUMMARY: "Outline of {place}",
    DECIDED: "Always remembered in {place}",
    REMEMBERED: "Always remembered in {place}",
}
_ALWAYS: Final[str] = "Always remembered"
_NOTHING: Final[str] = (
    "You have not asked me to remember anything in {place} yet.\n\n"
    "To do so, write it in a message, for example \u201cFrom now on, give "
    "all lengths in micrometres.\u201d, or click **Remember this** below a "
    "message or an answer."
)
_ASKED: Final[str] = "This is what you asked KíLín to remember."
_PLACES: Final[dict[str, str]] = {
    THIS_CHAT: "this chat",
    OTHER_CHATS: "the other chats",
    PROJECT: "this project",
}


@dataclass(frozen=True, slots=True)
class ChatReference:
    """The saved turn behind one line or quote of an answer.

    Attributes
    ----------
    conversation_id: str
        Chat of the turn; empty for one that is not saved yet.
    turn_uuid: str
        Identity of the turn. A branch keeps it.
    number: int
        One-based position of the turn in this chat.
    timestamp: str
        UTC time at which the turn was saved, for a quote. Otherwise empty.
    remembered: bool
        Whether the line is something that KíLín always remembers. If its
        chat is deleted, the reference has neither chat nor position.

    """

    conversation_id: str
    turn_uuid: str
    number: int
    timestamp: str = ""
    remembered: bool = False

    def record(self) -> dict[str, object]:
        """Write the reference as it is saved with an answer.

        Returns
        -------
        dict[str, object]
            Its fields, without an empty time.

        """

        return {
            "conversation_id": self.conversation_id,
            "turn_uuid": self.turn_uuid,
            "number": self.number,
            **({"timestamp": self.timestamp} if self.timestamp else {}),
            **({"remembered": True} if self.remembered else {}),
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
        One for each list item, or for each quote, in their order.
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
    def intent(self) -> Intent:
        """Return the intent that is saved with the answer.

        Returns
        -------
        Intent
            ``ABOUT_THE_CHAT``.

        """

        return ABOUT_THE_CHAT

    @property
    def shortcut(self) -> str:
        """Tell in the routing decision why no router was asked.

        Returns
        -------
        str
            Name of the rule and the kind of the question.

        """

        return f"about_chat:{self.question.kind}"

    @property
    def related(self) -> tuple[int, ...]:
        """List the turns of this chat that the question is about.

        Returns
        -------
        tuple[int, ...]
            Positions of the quoted turns; none for a list of questions.

        """

        return self.numbers if self.question.kind == TOPIC else ()

    @property
    def activity(self) -> str:
        """Tell what KíLín does for this answer.

        Returns
        -------
        str
            Label for the progress of the answer.

        """

        quotes = sum(not item.remembered for item in self.references)
        if self.question.kind == TOPIC and quotes:
            return f"Quoting {_counted(quotes, 'question')}"
        if self.question.kind in (TOPIC, DECIDED, REMEMBERED):
            return "Reading what to remember"
        return f"Reading the outline of {_PLACES[self.where]}"

    def record(self) -> dict[str, object]:
        """Describe the answer as it is saved with its turn.

        Returns
        -------
        dict[str, object]
            Kind of the question, what the answer shows, and the topic.

        """

        return {
            "kind": self.question.kind,
            "where": self.where,
            "topic": self.question.phrase,
        }

    def parameters(self) -> dict[str, object]:
        """Return what is saved with this answer only.

        Returns
        -------
        dict[str, object]
            The description of the answer and its references.

        """

        return {
            "about_chat": self.record(),
            "chat_references": [item.record() for item in self.references],
        }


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


def _saved_chat(
    conversation_id: str, name: str, turns: Sequence[object],
    project: ProjectType, ratings: FeedbackSnapshot,
    remembered: RememberedSnapshot,
) -> SavedChat:
    """Collect the turns of a chat that can be quoted.

    Parameters
    ----------
    conversation_id: str
        Identity of the chat, or an empty text.
    name: str
        Its name.
    turns: Sequence[object]
        All its turns, as saved records or as loaded turns.
    project: ProjectType
        Effective project type.
    ratings: FeedbackSnapshot
        The user's marks.
    remembered: RememberedSnapshot
        What the user asked to remember.

    Returns
    -------
    SavedChat
        The turns of the outline, except questions about the chat that were
        answered in another way, and the confirmations of what is still
        remembered.

    """

    saved = [turn if isinstance(turn, dict) else {
        name: getattr(turn, name) for name in (
            "answer", "parameters", "timestamp", "conversation_turn_uuid")
    } for turn in turns]
    outline = outline_conversation(turns, project, ratings, remembered)
    entries = [
        *(entry for topic in outline.topics for entry in topic.entries
          if about_chat(entry.question) is None
          and recall_topic(entry.question) is None
          and not _RECALLS.search(entry.question)),
        *outline.confirmed,
    ]
    quotable = []
    for entry in entries:
        turn = saved[entry.number - 1]
        quotable.append(SavedTurn(
            entry.number, entry.turn_uuid, entry.question,
            answer=turn["answer"], result=entry.result,
            complete=entry.status != UNANSWERED,
            related=tuple(turn["parameters"].get("related_turn_ids") or ()),
            timestamp=turn["timestamp"],
        ))
    return SavedChat(conversation_id, name, tuple(sorted(
        quotable, key=lambda turn: turn.number)))


def _other_chats(
    project_directory: str | Path, conversation_id: str,
    project: ProjectType, ratings: FeedbackSnapshot,
    remembered: RememberedSnapshot,
) -> list[SavedChat]:
    """Read the other chats of a project.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Root of the KíLín workspace.
    conversation_id: str
        The chat that is not wanted.
    project: ProjectType
        Effective project type.
    ratings: FeedbackSnapshot
        The user's marks.
    remembered: RememberedSnapshot
        What the user asked to remember, and which chats are kept out.

    Returns
    -------
    list[SavedChat]
        Chats that are neither deleted nor kept out of the overview, oldest
        first.

    """

    saved = sorted((
        (info, turns)
        for info, turns in ConversationStore(project_directory).saved_turns()
        if info.conversation_id != conversation_id
        and info.conversation_id not in remembered.kept_out
    ), key=lambda item: (_parse_utc_timestamp(item[0].created_at_utc),
                         item[0].conversation_id))
    return [_saved_chat(info.conversation_id, info.name, turns, project,
                        ratings, remembered) for info, turns in saved]


def _references(entries: Sequence[ListedEntry]) -> list[ChatReference]:
    """Refer to the messages in which entries were said.

    Parameters
    ----------
    entries: Sequence[ListedEntry]
        Entries in the order of the answer.

    Returns
    -------
    list[ChatReference]
        One for each.

    """

    return [ChatReference(item.conversation_id, item.entry.turn_uuid,
                          item.number, remembered=True) for item in entries]


def _entries(
    where: str, project_directory: str | Path, chat: OverviewChat,
) -> list[tuple[str, tuple[ListedEntry, ...]]]:
    """Collect what KíLín remembers in a chat or a project.

    Parameters
    ----------
    where: str
        ``chat``, ``other_chats`` or ``project``.
    project_directory: str | pathlib.Path
        Root of the KíLín workspace.
    chat: OverviewChat
        Chat in which it is asked, with its complete outline.

    Returns
    -------
    list[tuple[str, tuple[ListedEntry, ...]]]
        Entries with their places. All entries of one chat stand together,
        those of a project by the chats in which alone they hold; the ones
        for the whole project come first and have no name.

    """

    own = tuple(
        replace(item, conversation_id=chat.conversation_id)
        if item.number else item for item in chat.outline.remembered)
    if where == THIS_CHAT and all(item.number for item in own):
        return [("", own)]
    overview = outline_project(project_directory)
    if where == THIS_CHAT:
        # Said in another chat, for the whole project.
        said = {item.entry.key: item for item in overview.remembered}
        return [("", tuple(item if item.number else said.get(
            item.entry.key, item) for item in own))]
    groups = [("", overview.remembered), *(
        (other.name, other.outline.remembered) for other in overview.chats)]
    if where == OTHER_CHATS:
        groups = [(name, tuple(
            item for item in entries
            if item.conversation_id != chat.conversation_id))
            for name, entries in groups]
    return [(name, entries) for name, entries in groups if entries]


def _only_says(
    turn: SavedTurn, entries: Sequence[ListedEntry],
) -> bool:
    """Tell whether a message has nothing but entries that are listed.

    Parameters
    ----------
    turn: SavedTurn
        Turn that could be quoted.
    entries: Sequence[ListedEntry]
        Listed entries.

    Returns
    -------
    bool
        True if a quote would only repeat them.

    """

    rest = " ".join(turn.question.split())
    for item in entries:
        rest = rest.replace(item.entry.text, "")
    return not re.search(r"\w", rest)


def _always_remembered(
    question: ChatQuestion, conversation_id: str,
    groups: Sequence[tuple[str, Sequence[ListedEntry]]],
) -> ChatAnswer | None:
    """List what KíLín always remembers.

    Parameters
    ----------
    question: ChatQuestion
        Question for the decisions, or for what KíLín should remember.
    conversation_id: str
        Chat in which it is asked.
    groups: Sequence[tuple[str, Sequence[ListedEntry]]]
        Entries by chat, with its name or an empty text.

    Returns
    -------
    ChatAnswer | None
        The user's words. Without any, that there are none yet if the
        question asks what KíLín remembers, otherwise None: "Which rules do
        you follow?" can be about something else. None also for a question
        about the decisions if there are only wishes about the answers.

    """

    if question.remembers and not any(entries for _, entries in groups):
        return ChatAnswer(
            question, question.where,
            _NOTHING.format(place=_PLACES[question.where]),
            "KíLín has nothing to remember yet.", (), ())
    if not any(question.kind == REMEMBERED or not is_wish(item.entry.text)
               for _, entries in groups for item in entries):
        return None
    where = question.where
    title = _TITLES[question.kind].format(place=_PLACES[where])
    parts, references = [f"**{title}**"], []
    left, not_listed = _MOST_LINES, 0
    for name, entries in groups:
        shown = entries[max(0, len(entries) - left):]
        not_listed += len(entries) - len(shown)
        if not shown:
            continue
        left -= len(shown)
        if name:
            parts.append(f"**{name}**")
        parts.append("\n".join(remembered_lines(
            shown, project=where == THIS_CHAT)))
        references += _references(shown)
    if not_listed:
        parts.append(f"{not_listed} more not listed here.")
    parts.append(f"*{_ASKED} {_NOT_SEARCHED}*")
    return ChatAnswer(
        question, where, "\n\n".join(parts),
        f"{title}: listed in the user's words.", tuple(references),
        _numbers(references, conversation_id) if where == THIS_CHAT else ())


def _numbers(
    references: Sequence[ChatReference], conversation_id: str,
) -> tuple[int, ...]:
    """List the turns of one chat that an answer refers to.

    Parameters
    ----------
    references: Sequence[ChatReference]
        References of the answer.
    conversation_id: str
        The chat.

    Returns
    -------
    tuple[int, ...]
        Positions in ascending order.

    """

    return tuple(sorted({
        item.number for item in references
        if item.number and item.conversation_id == conversation_id}))


def _quoted(
    question: ChatQuestion, chat: SavedChat,
    found: Sequence[tuple[SavedChat, SavedTurn]],
    entries: Sequence[ListedEntry] = (),
) -> ChatAnswer:
    """Quote the turns that concern a topic.

    Parameters
    ----------
    question: ChatQuestion
        Question about the topic.
    chat: SavedChat
        Chat in which it is asked.
    found: Sequence[tuple[SavedChat, SavedTurn]]
        Turns with their chats, in the order of the answer.
    entries: Sequence[ListedEntry], optional
        What KíLín always remembers about the topic. Defaults to nothing.

    Returns
    -------
    ChatAnswer
        The entries, then for each turn its place, the user's words as a
        quote, and what KíLín saved about its answer.

    """

    here = sum(origin is chat for origin, _ in found)
    where = (question.where if not found else
             THIS_CHAT if here == len(found) else
             PROJECT if here else OTHER_CHATS)
    topic = f"about \u201c{question.phrase}\u201d"
    parts = [f"**{_ALWAYS} {topic}**", "\n".join(remembered_lines(
        entries))] if entries else []
    if found:
        parts.append(f"**What was said {topic}**")
    for origin, turn in found:
        place = f"question {turn.number}"
        if where != THIS_CHAT:
            name = "This chat" if origin is chat else origin.name
            place = f"{name}, {place}"
        words = passage_about(turn.question, question.topic)
        parts += [
            f"**{place[0].upper()}{place[1:]}**",
            "\n".join(f"> {line}".rstrip() for line in words.splitlines()),
        ]
        said = turn.result if turn.complete else "No complete answer."
        if said:
            parts.append(said)
    source = {
        THIS_CHAT: "These are quotes from this chat.",
        PROJECT: "These are quotes from the chats of this project.",
        OTHER_CHATS: "These are quotes from other chats of this project.",
    }[where]
    if where == OTHER_CHATS and question.where == THIS_CHAT:
        source = ("This chat does not mention it, so these are quotes from "
                  "other chats of this project.")
    if not found:
        source = _ASKED
    parts.append(f"*{source} {_NOT_SEARCHED}*")
    listed = _references(entries)
    return ChatAnswer(
        question, where, "\n\n".join(parts),
        f"Earlier questions {topic} were quoted." if found else
        f"What KíLín remembers {topic} was listed.",
        (*listed, *(ChatReference(origin.conversation_id, turn.turn_uuid,
                                  turn.number, turn.timestamp)
                    for origin, turn in found)),
        tuple(sorted({
            *(turn.number for origin, turn in found if origin is chat),
            *_numbers(listed, chat.conversation_id),
        })),
    )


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
        # What was said earlier is no open question, whatever answered it.
        return tuple(
            (f"- {entry.line()}", entry) for entry in sorted(
                (*outline.with_status(NOT_FOUND),
                 *outline.with_status(UNANSWERED)),
                key=lambda entry: entry.number)
            if about_chat(entry.question) is None)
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
    source: str, remembered: Sequence[ListedEntry] = (),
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
    remembered: Sequence[ListedEntry], optional
        What KíLín always remembers there, for a summary. Defaults to
        nothing.

    Returns
    -------
    ChatAnswer
        A list for each chat that has something to tell.

    """

    place = _PLACES[where]
    title = _TITLES[question.kind].format(place=place)
    parts, references = [f"**{title}**"], _references(remembered)
    if remembered:
        parts += [f"**{_ALWAYS}**", "\n".join(remembered_lines(
            remembered, project=where == THIS_CHAT))]
    left, not_listed = _MOST_LINES, 0
    for chat in chats:
        lines = _lines(chat.outline, question.kind)
        own = (chat.outline.remembered
               if question.kind == SUMMARY and where != THIS_CHAT else ())
        if not lines and not own:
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
        if own:
            parts += [f"{_ALWAYS}:", "\n".join(remembered_lines(own))]
            references += _references(own)
        if lines and (own or remembered and where == THIS_CHAT):
            parts.append("Topics:" if own else "**Topics**")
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
        _numbers(references, chats[0].conversation_id)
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
        The answer. None if nothing was said about the topic, if there is
        nothing to list, and for a text of a wanted length or form. Such a
        question is answered like any other. So is one about the decisions if
        KíLín only remembers wishes about its answers: what was decided
        without telling KíLín stands in the chat itself.

    Raises
    ------
    ValueError
        If the user's marks or the decisions about the chats are invalid.
    OSError
        If a file cannot be read.

    """

    if question.formatted:
        return None
    ratings = FeedbackStore(project_directory).load()
    remembered = RememberedStore(project_directory).load()
    where = question.where
    here = OverviewChat(conversation_id, "", "", outline_conversation(
        turns, project, ratings, remembered))
    if question.kind in (DECIDED, REMEMBERED):
        return _always_remembered(
            question, conversation_id,
            _entries(where, project_directory, here))
    if question.kind == TOPIC:
        entries = tuple(
            item for _, group in _entries(where, project_directory, here)
            for item in group if is_about(item.entry.text, question.topic)
        ) if question.remembers else ()
        chat = _saved_chat(
            conversation_id, "", turns, project, ratings, remembered)
        found = [(origin, turn) for origin, turn in choose_turns(
            chat, lambda: _other_chats(
                project_directory, conversation_id, project, ratings,
                remembered), question.topic, where=where)
            if not entries or not _only_says(turn, entries)]
        return (_quoted(question, chat, found, entries)
                if found or entries else None)
    # What the user only asked to remember is all there may be.
    said = question.kind == SUMMARY and any(
        item.number for item in here.outline.remembered)
    if where == THIS_CHAT and (here.outline.questions or said):
        return _listed(
            question, where, (here,),
            "This comes from the outline of this chat.",
            _entries(where, project_directory, here)[0][1]
            if question.kind == SUMMARY else ())
    overview = outline_project(project_directory)
    summary = question.kind == SUMMARY
    chats = tuple(chat for chat in overview.chats if (
        chat.outline.topics or summary and chat.outline.remembered) and (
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
                   source + ".", overview.remembered if summary else ())
