"""Answer questions about the chat and the project from the saved turns.

"What did we decide about the laser?" is answered with the turns themselves:
the user's words, and a short answer or the sentence that KíLín saved with a
longer one. "What have we discussed?", "What is still open?" and "Summarize
this chat." are answered with the outline, and "What have we decided?" with
what the user asked KíLín to remember and what the user told. No model is
called, so nothing can be added or mixed up, and the documents are not
searched. Every answer says so.

Key Features
------------
- The user's own words come first and as they are. Only a very long message is
  shortened.
- What the user told later in the same chat stands below a quoted statement,
  because it can change it without naming the topic again.
- "We" means the chat in which the question is asked. The other chats of the
  project are used if the question names them, if this chat does not mention
  the topic, or if it has no questions yet. The answer tells which ones it
  shows.
- Several topics in one question are looked for one by one. A topic that nobody
  has mentioned is named, and nothing else is done about it.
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

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path
import re
from typing import Final, TypeVar

from kilin._citation_text import remove_history_citations
from kilin._model_completion import strip_thinking
from kilin.about_chat import (
    COVERED, DECIDED, OPEN, OTHER_CHATS, PROJECT, REMEMBERED, SUMMARY,
    THIS_CHAT, TOPIC, ChatQuestion, about_chat, topic_words,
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
from kilin.languages import MESSAGES, counted
from kilin.topic_turns import (
    SavedChat, SavedTurn, answer_of, choose_turns, is_about, passage_about,
    says,
)
from kilin.project_overview import OverviewChat, outline_project
from kilin.remembering import ListedEntry
from kilin.to_remember import is_wish
from kilin.project_type import (
    HISTORY_POLICY_RELEVANT, RETRIEVAL_MODE_NONE, RETRIEVAL_STRATEGY_HYBRID,
    Intent,
)

__all__ = [
    "ABOUT_THE_CHAT", "ChatAnswer", "ChatReference", "answer_from_chats",
]

_WORDS: Final = MESSAGES.about_chat
_TEXTS: Final = MESSAGES.chat_answers
_Item = TypeVar("_Item")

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
# Later statements below the quotes.
_MOST_TOLD: Final[int] = 6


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
    told: bool
        Whether the line is something else that the user told. Like what is
        remembered, it is no question and has no answer behind it.

    """

    conversation_id: str
    turn_uuid: str
    number: int
    timestamp: str = ""
    remembered: bool = False
    told: bool = False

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
            **({"told": True} if self.told else {}),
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
    related: tuple[int, ...]
        Those among them that the question is about. None for a list of
        questions.

    """

    question: ChatQuestion
    where: str
    text: str
    summary: str
    references: tuple[ChatReference, ...]
    numbers: tuple[int, ...] = ()
    related: tuple[int, ...] = ()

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
    def activity(self) -> str:
        """Tell what KíLín does for this answer.

        Returns
        -------
        str
            Label for the progress of the answer.

        """

        quotes = sum(not item.remembered for item in self.references)
        if self.question.kind == TOPIC and quotes:
            return f"Quoting {counted(quotes, _TEXTS.QUESTIONS)}"
        if self.question.kind == TOPIC and not self.references:
            return "Searching the chats"
        if self.question.kind == DECIDED:
            return "Looking for decisions"
        if self.question.kind in (TOPIC, REMEMBERED):
            return "Reading what to remember"
        return f"Reading the outline of {_TEXTS.PLACES[self.where]}"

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


def _is_about_the_chat(question: str) -> bool:
    """Tell whether an earlier question was about the chat itself.

    Parameters
    ----------
    question: str
        Message of the user.

    Returns
    -------
    bool
        True also if it was answered in another way. Its words say nothing
        about a topic.

    """

    return (about_chat(question) is not None
            or recall_topic(question) is not None
            or _WORDS.RECALLS_IT.search(question) is not None)


def _plain(answer: str) -> str:
    """Return the text of an answer alone.

    Parameters
    ----------
    answer: str
        Saved answer.

    Returns
    -------
    str
        The answer without the numbers of its citations and without thinking
        text. They say nothing about a topic.

    """

    return remove_history_citations(strip_thinking(answer)).strip()


def _saved_chat(
    conversation_id: str, name: str, turns: Sequence[object],
    ratings: FeedbackSnapshot, remembered: RememberedSnapshot,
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
    ratings: FeedbackSnapshot
        The user's marks.
    remembered: RememberedSnapshot
        What the user asked to remember.

    Returns
    -------
    SavedChat
        The turns of the outline, except questions about the chat that were
        answered in another way, and the confirmations of what is still
        remembered. What the others say is kept as well.

    """

    saved = [turn if isinstance(turn, dict) else {
        name: getattr(turn, name) for name in (
            "question", "answer", "parameters", "timestamp",
            "conversation_turn_uuid")
    } for turn in turns]
    outline = outline_conversation(turns, ratings, remembered)
    entries = [
        *(entry for topic in outline.topics for entry in topic.entries
          if not _is_about_the_chat(entry.question)),
        *outline.confirmed,
    ]
    numbers = {entry.number for entry in entries}
    quotable = []
    for entry in entries:
        turn = saved[entry.number - 1]
        quotable.append(SavedTurn(
            entry.number, entry.turn_uuid, entry.question,
            answer=_plain(turn["answer"]),
            # Of a note, only what a file says is not in the message.
            result=entry.result.removeprefix(f"{_TEXTS.NOTED}.").strip()
            if entry.told else entry.result,
            complete=entry.status != UNANSWERED,
            related=tuple(turn["parameters"].get("related_turn_ids") or ()),
            timestamp=turn["timestamp"],
            told=entry.told or entry in outline.confirmed
            and not is_wish(entry.question),
        ))
    return SavedChat(
        conversation_id, name,
        tuple(sorted(quotable, key=lambda turn: turn.number)),
        (*(f"{turn['question']}\n{_plain(turn['answer'])}"
           for number, turn in enumerate(saved, 1)
           if number not in numbers
           and not _is_about_the_chat(turn["question"])),
         *(turn.answer for turn in quotable if not turn.complete)))


def _other_chats(
    project_directory: str | Path, conversation_id: str,
    ratings: FeedbackSnapshot, remembered: RememberedSnapshot,
) -> tuple[list[SavedChat], int]:
    """Read the other chats of a project.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Root of the KíLín workspace.
    conversation_id: str
        The chat that is not wanted.
    ratings: FeedbackSnapshot
        The user's marks.
    remembered: RememberedSnapshot
        What the user asked to remember, and which chats are kept out.

    Returns
    -------
    tuple[list[SavedChat], int]
        Chats that are neither deleted nor kept out of the overview, oldest
        first, and the number of those that are kept out.

    """

    saved = sorted((
        (info, turns)
        for info, turns in ConversationStore(project_directory).saved_turns()
        if info.conversation_id != conversation_id
    ), key=lambda item: (_parse_utc_timestamp(item[0].created_at_utc),
                         item[0].conversation_id))
    chats = [_saved_chat(info.conversation_id, info.name, turns, ratings,
                         remembered) for info, turns in saved
             if info.conversation_id not in remembered.kept_out]
    return chats, len(saved) - len(chats)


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


def _by_chat(
    groups: Sequence[tuple[str, Sequence[_Item]]],
    write: Callable[[Sequence[_Item]], Sequence[str]],
) -> tuple[list[str], list[_Item]]:
    """Write a list for each chat, with at most 60 lines altogether.

    Parameters
    ----------
    groups: Sequence[tuple[str, Sequence[_Item]]]
        Items by chat, with its name, the chat that changed last first. Items
        without a chat have an empty text as their name.
    write: Callable[[Sequence[_Item]], Sequence[str]]
        Writes items as lines.

    Returns
    -------
    tuple[list[str], list[_Item]]
        Names and lists as paragraphs, and the items in them. The chat that
        changed last stands at the end, as the last item of each list is the
        latest. Of a longer list the last items stay, and a sentence tells
        how many are missing.

    """

    chosen = []
    left, not_listed = _MOST_LINES, 0
    for name, items in groups:
        shown = items[max(0, len(items) - left):]
        not_listed += len(items) - len(shown)
        left -= len(shown)
        if shown:
            # Before the chats that changed later, but after those without.
            chosen.insert(sum(not other for other, _ in chosen), (name, shown))
    parts, listed = [], []
    for name, shown in chosen:
        if name:
            parts.append(f"**{name}**")
        parts.append("\n".join(write(shown)))
        listed += shown
    if not_listed:
        parts.append(_TEXTS.MORE_NOT_LISTED.format(number=not_listed))
    return parts, listed


def _remembered(
    where: str, groups: Sequence[tuple[str, Sequence[ListedEntry]]],
) -> tuple[list[str], list[ChatReference]]:
    """List what KíLín always remembers.

    Parameters
    ----------
    where: str
        ``chat``, ``other_chats`` or ``project``.
    groups: Sequence[tuple[str, Sequence[ListedEntry]]]
        Entries by chat, with its name or an empty text.

    Returns
    -------
    tuple[list[str], list[ChatReference]]
        Title and lists as paragraphs, and the turns behind the lines.

    """

    title = _TEXTS.TITLES["remembered"].format(place=_TEXTS.PLACES[where])
    parts, listed = _by_chat(groups, partial(
        remembered_lines, project=where == THIS_CHAT))
    return [f"**{title}**", *parts], _references(listed)


def _told(
    where: str, chats: Sequence[OverviewChat],
) -> tuple[list[str], list[ChatReference]]:
    """List what the user told without asking for anything.

    Parameters
    ----------
    where: str
        What the chats are: ``chat``, ``other_chats`` or ``project``.
    chats: Sequence[OverviewChat]
        Chats with their outlines, the one that changed last first. The one
        in which it is asked has no name.

    Returns
    -------
    tuple[list[str], list[ChatReference]]
        Title and lists as paragraphs, and the turns behind the lines. Both
        are empty without any such message.

    """

    parts, listed = _by_chat([
        (chat.name, [(chat.conversation_id, entry)
                     for entry in chat.outline.told]) for chat in chats
    ], lambda items: [
        _told_line(entry, _TEXTS.QUESTION.format(number=entry.number))
        for _, entry in items])
    if listed:
        title = _TEXTS.TITLES["told"].format(place=_TEXTS.PLACES[where])
        parts.insert(0, f"**{title}**")
    return parts, [
        ChatReference(chat, entry.turn_uuid, entry.number, told=True)
        for chat, entry in listed]


def _always_remembered(
    question: ChatQuestion, conversation_id: str,
    groups: Sequence[tuple[str, Sequence[ListedEntry]]],
) -> ChatAnswer | None:
    """Tell what KíLín always remembers.

    Parameters
    ----------
    question: ChatQuestion
        Question for what KíLín should remember.
    conversation_id: str
        Chat in which it is asked.
    groups: Sequence[tuple[str, Sequence[ListedEntry]]]
        Entries by chat, with its name or an empty text.

    Returns
    -------
    ChatAnswer | None
        The user's words. Without any, that there are none yet if the
        question asks what KíLín remembers, otherwise None: "Which rules do
        you follow?" can be about something else.

    """

    where = question.where
    place = _TEXTS.PLACES[where]
    if not any(entries for _, entries in groups):
        return ChatAnswer(
            question, where, _TEXTS.NOTHING_YET.format(place=place),
            "KíLín has nothing to remember yet.", (),
        ) if question.remembers else None
    parts, references = _remembered(where, groups)
    parts.append(f"*{_TEXTS.ASKED_TO_REMEMBER} {_TEXTS.NOT_SEARCHED}*")
    return ChatAnswer(
        question, where, "\n\n".join(parts),
        f"Always remembered in {place}: listed in the user's words.",
        tuple(references),
        _numbers(references, conversation_id) if where == THIS_CHAT else ())


def _decided(
    question: ChatQuestion, project_directory: str | Path,
    here: OverviewChat, *, notes: bool,
) -> ChatAnswer | None:
    """Tell what the user has settled.

    Parameters
    ----------
    question: ChatQuestion
        Question for the decisions.
    project_directory: str | pathlib.Path
        Root of the KíLín workspace.
    here: OverviewChat
        Chat in which it is asked, with its complete outline.
    notes: bool
        Whether KíLín takes note of statements in this project.

    Returns
    -------
    ChatAnswer | None
        What KíLín always remembers, unless these are only wishes about its
        answers, then what the user told. Without both, that no decision is
        noted, or None if KíLín takes no notes here.

    Notes
    -----
    A chat without any question has nothing of its own, so the other chats
    are read as well.

    """

    places = [question.where]
    if question.where == THIS_CHAT and not here.outline.questions:
        places.append(PROJECT)
    for where in places:
        chats, not_searched = (here,), _TEXTS.NOT_SEARCHED
        if where != THIS_CHAT:
            overview = outline_project(project_directory)
            not_searched = _not_searched(len(overview.kept_out))
            chats = [chat for chat in overview.chats if where == PROJECT
                     or chat.conversation_id != here.conversation_id]
        groups = _entries(where, project_directory, here)
        parts, references = _remembered(where, groups) if not all(
            is_wish(item.entry.text) for _, entries in groups
            for item in entries) else ([], [])
        told, more = _told(where, chats)
        place = _TEXTS.PLACES[where]
        if references or more:
            source = _TEXTS.YOUR_WORDS if more else _TEXTS.ASKED_TO_REMEMBER
            parts += told
            references += more
            title = parts[0].strip("*")
            return ChatAnswer(
                question, where,
                "\n\n".join((*parts, f"*{source} {not_searched}*")),
                f"{title}: listed in the user's words.", tuple(references),
                _numbers(references, here.conversation_id)
                if where == THIS_CHAT else ())
    if not notes:
        return None
    return ChatAnswer(
        question, where,
        f"{_TEXTS.NO_DECISION.format(place=place)}\n\n*{not_searched}*",
        f"No decision is noted in {place} yet.", ())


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


def _named(topics: Sequence[str]) -> str:
    """Name topics in a text.

    Parameters
    ----------
    topics: Sequence[str]
        At least one, in the words of the question.

    Returns
    -------
    str
        The topics in quotation marks.

    """

    names = [_TEXTS.TOPIC.format(topic=topic) for topic in topics]
    if len(names) == 1:
        return names[0]
    return _TEXTS.SEVERAL_TOPICS.format(
        topics=", ".join(names[:-1]), last=names[-1])


def _words_of(topic: str) -> str:
    """Return the words by which a topic is looked for.

    Parameters
    ----------
    topic: str
        Topic in the words of the question.

    Returns
    -------
    str
        The same without the words between them.

    """

    return " ".join(topic_words(topic))


def _by_topic(
    question: ChatQuestion, chat: SavedChat,
    others: Callable[[], Sequence[SavedChat]],
) -> dict[str, tuple[tuple[SavedChat, SavedTurn], ...]]:
    """Look for what was said about each topic of a question.

    Parameters
    ----------
    question: ChatQuestion
        Question about one topic or several.
    chat: SavedChat
        Chat in which it is asked.
    others: Callable[[], Sequence[SavedChat]]
        Reads the other chats.

    Returns
    -------
    dict[str, tuple[tuple[SavedChat, SavedTurn], ...]]
        Turns with their chats, oldest first, for each topic in the words of
        the question. An expression that stands in one of them as it is, such
        as "black and white paint", is a single topic.

    """

    choose = partial(choose_turns, chat, others, where=question.where)
    whole = choose(question.topic)
    if not question.topics or any(
            says(turn, question.phrase) for _, turn in whole):
        return {question.phrase: whole}
    return {topic: choose(_words_of(topic)) for topic in question.topics}


def _not_searched(kept_out: int) -> str:
    """Tell where KíLín did not look.

    Parameters
    ----------
    kept_out: int
        Number of chats that the user keeps out of the overview.

    Returns
    -------
    str
        Sentence for the last line of an answer.

    """

    if not kept_out:
        return _TEXTS.NOT_SEARCHED
    return _TEXTS.NEITHER_SEARCHED.format(
        chats=counted(kept_out, _TEXTS.CHATS))


def _nothing_about(
    topics: Sequence[str], where: str, chats: Sequence[SavedChat],
) -> str:
    """Tell which topics did not come up.

    Parameters
    ----------
    topics: Sequence[str]
        At least one topic without a quote.
    where: str
        ``project`` or ``other_chats``.
    chats: Sequence[SavedChat]
        The chats that were searched.

    Returns
    -------
    str
        One sentence, and another one for topics that only turns mention
        which are not quoted.

    """

    there = [topic for topic in topics if any(
        is_about(text, _words_of(topic))
        for chat in chats for text in chat.left_out)]
    return " ".join(
        text.format(topics=_named(group)) for text, group in (
            (_TEXTS.NEVER_CAME_UP[where],
             [topic for topic in topics if topic not in there]),
            (_TEXTS.NOT_QUOTED, there)) if group)


def _place(
    origin: SavedChat, turn: SavedTurn, own: SavedChat | None,
) -> str:
    """Tell where a turn stands.

    Parameters
    ----------
    origin: SavedChat
        Its chat.
    turn: SavedTurn
        The turn.
    own: SavedChat | None
        Chat in which it is asked. None if everything comes from there, so
        that no name is needed.

    Returns
    -------
    str
        "question 3", with the name of the chat in front of it.

    """

    number = _TEXTS.QUESTION.format(number=turn.number)
    if own is None:
        return number
    return f"{_TEXTS.THIS_CHAT if origin is own else origin.name}, {number}"


def _told_line(item: OutlineEntry | SavedTurn, place: str) -> str:
    """Write something that the user told as a line of a list.

    Parameters
    ----------
    item: OutlineEntry | SavedTurn
        The message with its position.
    place: str
        Where it stands.

    Returns
    -------
    str
        The user's words on one line, and the place.

    """

    entry = OutlineEntry(item.number, item.turn_uuid, item.question, "")
    return f"- {entry.written()} ({place})"


def _told_later(
    quotes: Sequence[tuple[SavedChat, SavedTurn]],
) -> list[tuple[SavedChat, SavedTurn]]:
    """Find what the user told after something that is quoted.

    Parameters
    ----------
    quotes: Sequence[tuple[SavedChat, SavedTurn]]
        Quoted turns with their chats, oldest first.

    Returns
    -------
    list[tuple[SavedChat, SavedTurn]]
        Every later statement of the chats from which a statement is quoted,
        oldest first, without the quoted ones.

    """

    quoted = {turn.turn_uuid for _, turn in quotes}
    later = {
        other.turn_uuid: (origin, other)
        for origin, turn in quotes if turn.told
        for other in origin.turns
        if other.told and other.number > turn.number
        and other.turn_uuid not in quoted}
    return sorted(later.values(), key=_when)


def _when(item: tuple[SavedChat, SavedTurn]) -> tuple[str, int]:
    """Put turns in order.

    Parameters
    ----------
    item: tuple[SavedChat, SavedTurn]
        Turn with its chat.

    Returns
    -------
    tuple[str, int]
        When it was saved, and its position.

    """

    return item[1].timestamp, item[1].number


def _quoted(
    question: ChatQuestion, chat: SavedChat,
    others: Callable[[], tuple[Sequence[SavedChat], int]],
    remembered: Sequence[ListedEntry] = (),
) -> ChatAnswer:
    """Quote the turns that concern a topic, or several.

    Parameters
    ----------
    question: ChatQuestion
        Question about the topic.
    chat: SavedChat
        Chat in which it is asked.
    others: Callable[[], tuple[Sequence[SavedChat], int]]
        Gives the other chats, and how many are kept out of the overview.
    remembered: Sequence[ListedEntry], optional
        What KíLín always remembers, if the question asks for this. Defaults
        to nothing.

    Returns
    -------
    ChatAnswer
        Which topics did not come up; the entries about the others; for each
        turn its place, the user's words as a quote, and what KíLín answered;
        then a list of what the user told later.

    """

    found = _by_topic(question, chat, lambda: others()[0])
    entries = {topic: [
        item for item in remembered
        if is_about(item.entry.text, _words_of(topic))] for topic in found}
    parts, not_searched = [], _TEXTS.NOT_SEARCHED
    missing = [topic for topic in found
               if not found[topic] and not entries[topic]]
    if missing:
        chats, kept_out = others()
        searched = OTHER_CHATS if question.where == OTHER_CHATS else PROJECT
        parts.append(_nothing_about(missing, searched, (
            chats if searched == OTHER_CHATS else (chat, *chats))))
        not_searched = _not_searched(kept_out)
        if len(missing) == len(found):
            return ChatAnswer(
                question, searched, f"{parts[0]}\n\n*{not_searched}*",
                f"Nothing about {_named(missing)} was found in the chats.",
                ())
    listed = [item for item in remembered
              if any(item in group for group in entries.values())]
    if listed:
        topics = _named([topic for topic in entries if entries[topic]])
        summary = f"What KíLín remembers about {topics} was listed."
        parts += [f"**{_TEXTS.REMEMBERED_ABOUT.format(topics=topics)}**",
                  "\n".join(remembered_lines(listed))]
        found = {topic: [item for item in group
                         if not _only_says(item[1], listed)]
                 for topic, group in found.items()}
    quotes = sorted({
        turn.turn_uuid: (origin, turn)
        for group in found.values() for origin, turn in group
    }.values(), key=_when)
    if quotes:
        topics = _named([topic for topic in found if found[topic]])
        summary = f"Earlier questions about {topics} were quoted."
        parts.append(f"**{_TEXTS.SAID_ABOUT.format(topics=topics)}**")
    here = sum(origin is chat for origin, _ in quotes)
    where = (question.where if not quotes else
             THIS_CHAT if here == len(quotes) else
             PROJECT if here else OTHER_CHATS)
    own = None if where == THIS_CHAT else chat
    for origin, turn in quotes:
        place = _place(origin, turn, own)
        words = passage_about(turn.question, question.topic)
        parts += filter(None, (
            f"**{place[0].upper()}{place[1:]}**",
            "\n".join(f"> {line}".rstrip() for line in words.splitlines()),
            answer_of(turn) if turn.complete else _TEXTS.NOT_COMPLETE))
    later = _told_later(quotes)
    if later:
        parts += [f"**{_TEXTS.TOLD_LATER}**", "\n".join(
            _told_line(turn, _place(origin, turn, own))
            for origin, turn in later[-_MOST_TOLD:])]
        if len(later) > _MOST_TOLD:
            parts.append(_TEXTS.MORE_NOT_LISTED.format(
                number=len(later) - _MOST_TOLD))
    source = _TEXTS.QUOTED_FROM[where]
    if where == OTHER_CHATS and question.where == THIS_CHAT:
        source = _TEXTS.QUOTED_INSTEAD
    if not quotes:
        source = _TEXTS.ASKED_TO_REMEMBER
    parts.append(f"*{source} {not_searched}*")
    references = _references(listed)
    about = [*references, *(
        ChatReference(origin.conversation_id, turn.turn_uuid, turn.number,
                      turn.timestamp) for origin, turn in quotes)]
    references = [*about, *(
        ChatReference(origin.conversation_id, turn.turn_uuid, turn.number,
                      told=True) for origin, turn in later[-_MOST_TOLD:])]
    return ChatAnswer(
        question, where, "\n\n".join(parts), summary, tuple(references),
        _numbers(references, chat.conversation_id),
        _numbers(about, chat.conversation_id))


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
        Items of a Markdown list with their questions: the topics without
        what the user only told, the questions without an answer, or all.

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
    topics = [[entry for entry in topic.entries if not entry.told]
              for topic in outline.topics]
    return tuple(
        (f"- {first.line(title=True)}" + (
            " (" + _TEXTS.AND_MORE.format(questions=counted(
                len(others), _TEXTS.MORE_QUESTIONS)) + ")"
            if others else ""), first)
        for first, *others in filter(None, topics))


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
    return kept, _TEXTS.LIST_BEGINS.format(number=kept[0][1].number)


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
        A list for each chat that has something to tell. What the user only
        told follows the topics.

    """

    place = _TEXTS.PLACES[where]
    title = _TEXTS.TITLES[question.kind].format(place=place)
    parts, references = [f"**{title}**"], _references(remembered)
    if remembered:
        parts += [f"**{_TEXTS.ALWAYS_REMEMBERED}**",
                  "\n".join(remembered_lines(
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
                " (" + _TEXTS.CONTINUES.format(
                    chat=chat.continues.name, number=chat.continues.number
                ) + ")" if chat.continues else ""))
        if own:
            parts += [f"{_TEXTS.ALWAYS_REMEMBERED}:",
                      "\n".join(remembered_lines(own))]
            references += _references(own)
        if lines and (own or remembered and where == THIS_CHAT):
            parts.append(f"{_TEXTS.TOPICS}:" if own
                         else f"**{_TEXTS.TOPICS}**")
        parts += filter(None, (begins, "\n".join(line for line, _ in lines)))
        entries = [entry for _, entry in lines]
        if where == THIS_CHAT and question.kind == SUMMARY:
            missing = chat.outline.with_status(NOT_FOUND)
            if missing and not begins:
                parts += [f"**{_TEXTS.OUTCOMES[NOT_FOUND]}**", "\n".join(
                    f"- {entry.written()}" for entry in missing)]
                entries += missing
        references += [ChatReference(
            chat.conversation_id, entry.turn_uuid, entry.number,
        ) for entry in entries]
    if not_listed:
        parts.append(_TEXTS.CHATS_NOT_LISTED.format(
            chats=counted(not_listed, _TEXTS.MORE_CHATS)))
    if question.kind == COVERED:
        told, more = _told(where, chats)
        # Without a topic, its title goes.
        parts = [*(parts if references else ()), *told]
        references += more
    if not references:
        parts.append(_TEXTS.ALL_ANSWERED.format(place=place))
    parts.append(f"*{source} {_TEXTS.NOT_SEARCHED}*")
    return ChatAnswer(
        question, where, "\n\n".join(parts),
        f"{title}: listed from the saved questions.", tuple(references),
        _numbers(references, chats[0].conversation_id)
        if where == THIS_CHAT else (),
    )


def answer_from_chats(
    question: ChatQuestion, project_directory: str | Path,
    turns: Sequence[object], *, conversation_id: str = "",
    notes: bool = True,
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
    conversation_id: str, optional
        Identity of this chat. Defaults to an empty text for one that is not
        saved yet.
    notes: bool, optional
        Whether KíLín takes note of what the user only tells
        (``answering.takes_notes``). Without notes, it cannot know whether
        anything was decided. Defaults to True.

    Returns
    -------
    ChatAnswer | None
        The answer, also if nobody has mentioned the topic or decided
        anything. None if there is no question to list, and for a text of a
        wanted length or form. Such a question is answered like any other.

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
        turns, ratings, remembered))
    if question.kind == DECIDED:
        return _decided(question, project_directory, here, notes=notes)
    if question.kind == REMEMBERED:
        return _always_remembered(
            question, conversation_id,
            _entries(where, project_directory, here))
    if question.kind == TOPIC:
        return _quoted(
            question,
            _saved_chat(conversation_id, "", turns, ratings, remembered),
            cache(lambda: _other_chats(
                project_directory, conversation_id, ratings, remembered)),
            [item for _, group in _entries(where, project_directory, here)
             for item in group] if question.remembers else ())
    # What the user only asked to remember is all there may be.
    said = question.kind == SUMMARY and any(
        item.number for item in here.outline.remembered)
    if where == THIS_CHAT and (here.outline.questions or said):
        return _listed(
            question, where, (here,),
            _TEXTS.FROM_THIS_OUTLINE,
            _entries(where, project_directory, here)[0][1]
            if question.kind == SUMMARY else ())
    overview = outline_project(project_directory)
    summary = question.kind == SUMMARY
    chats = tuple(chat for chat in overview.chats if (
        chat.outline.topics or summary and chat.outline.remembered) and (
        where != OTHER_CHATS or chat.conversation_id != conversation_id))
    if not chats:
        return None
    source = _TEXTS.FROM_OUTLINES[where]
    if overview.kept_out:
        source += _TEXTS.WITHOUT_CHATS.format(
            chats=counted(len(overview.kept_out), _TEXTS.CHATS))
    return _listed(question, PROJECT if where == THIS_CHAT else where, chats,
                   source + ".", overview.remembered if summary else ())
