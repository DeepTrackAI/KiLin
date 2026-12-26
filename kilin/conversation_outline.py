"""Outline a conversation: its topics, and what came out of each question.

An outline is calculated from the saved turns each time it is needed. It
quotes: the title of a topic is its first question, and the result of a
question is the sentence that KíLín saved with the answer. No model is called,
nothing is saved, and the turns do not change.

Key Features
------------
- A question joins the topic of the latest earlier question that it is related
  to. The relations are those that the routing saved with the turn. A question
  without one that points back ("and with 25 ms?") joins the question before
  it. Every other question opens a topic.
- Turns that the user rejected are left out at once: a disliked or excluded
  message, or an answer that was replaced. So are small talk and questions
  about KíLín or the chat itself.
- What the user only asked KíLín to remember belongs to no topic. Everything
  that KíLín remembers in the chat is a list of its own, before the topics.
- Questions that the documents do not answer, and answers that were not
  completed, can be listed by themselves. What the user only states ("We use
  the 532 nm laser.") is never among them.
- The outline can be written as a text to copy.

Module Structure
----------------
- ``outline_conversation``

    Outline the saved turns of one conversation.

- ``ConversationOutline``, ``OutlineTopic``, ``OutlineEntry``

    The outline, one topic, and one question.

- ``saved_sentence``

    What came out of a question, in one sentence.

- ``remembered_lines``

    What KíLín remembers, as lines of a list.

Notes
-----
Whether an answer says that the documents do not state something is recognized
by its usual English wordings. An answer in another language, or with an
unusual wording, counts as an ordinary one.

Examples
--------
>>> from kilin.conversation_memory.feedback import FeedbackSnapshot
>>> from kilin.conversation_outline import outline_conversation
>>> from kilin.project_type import project_type
>>> outline_conversation([], project_type("literature"),
...                      FeedbackSnapshot("", {})).topics
()

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from types import SimpleNamespace
from typing import Final

from kilin.answering import (
    _REPRESENTATION_MAX_CHARACTERS,
    _ignores_conversation, _repeat_key, _stored_representation, refers_back,
    states_something, strip_thinking,
)
from kilin.chat import ASSISTANT_ROLE, USER_ROLE
from kilin.conversation_memory.feedback import FeedbackSnapshot
from kilin.conversation_memory.remembered import RememberedSnapshot
from kilin.project_type import ProjectType
from kilin.regeneration import replaced_turns
from kilin.remembering import REMEMBERING, ListedEntry, forgotten_turns
from kilin.tools._registry import (
    TOOL_ASSISTANT_GUIDE, TOOL_BATCH_REVIEW, TOOL_FIND_FACT,
)

__all__ = [
    "ConversationOutline", "OutlineEntry", "OutlineTopic",
    "outline_conversation", "remembered_lines", "saved_sentence",
]

ANSWERED: Final[str] = "answered"
NOT_FOUND: Final[str] = "not_found"
UNANSWERED: Final[str] = "unanswered"
# What stands in place of the saved sentence.
_OUTCOMES: Final[dict[str, str]] = {
    NOT_FOUND: "Not found in the documents",
    UNANSWERED: "No complete answer",
}
# Characters of a question in the written outline. A message can hold a whole
# text to work on.
_WRITTEN_QUESTION: Final[int] = 200
# Characters of a message that can be a statement. A longer one is a text to
# work on.
_STATEMENT: Final[int] = 500
# Markdown in the beginning of an answer, where no model wrote the sentence.
_EMPHASIS: Final[re.Pattern[str]] = re.compile(
    r"(?P<mark>\*\*\*|\*\*|~~)(?=\S)(?P<text>.+?)(?<=\S)(?P=mark)"
    r"|(?<![\w*])\*(?=[^\s*])(?P<one>[^*]+?)(?<=[^\s*])\*(?![\w*])"
    r"|(?P<ticks>`+)(?P<code>[^`]+)(?P=ticks)"
    r"|!?\[(?P<label>[^\[\]]*)\]\([^()\s]*\)"
)
_LINE_MARK: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:#{1,6}\s+|[-*+\u2022]\s+|>\s*)+"
)

# Tools that look for one answer in the documents, like a direct answer.
_ANSWERING_TOOLS: Final[frozenset[str]] = frozenset((
    TOOL_BATCH_REVIEW, TOOL_FIND_FACT,
))
_ASKS: Final[re.Pattern[str]] = re.compile(
    r"\?|^\s*(?:what|which|who|whose|when|where|why|how|is|are|was|were|do"
    r"|does|did|has|have|had|can|could|should|would|will)\b",
    re.I,
)
_DOCUMENTS: Final[str] = (
    r"(?:documents?|materials?|papers?|articles?|manuscripts?|files?|texts?"
    r"|(?:re)?sources?|passages?|excerpts?|notes?|stud(?:y|ies)|evidence"
    r"|information|[\w-]+\.(?:pdf|md|txt|tex|docx?|ipynb|py|m))"
)
_ADVERB: Final[str] = (
    r"(?:(?:explicitly|directly|clearly|specifically|actually|itself|further"
    r"|any|provided|specified)\s+)*"
)
# "The material does not state ...", "... is not specified in the paper",
# "no information about ... in the documents".
_NOT_STATED: Final[re.Pattern[str]] = re.compile(
    rf"\b{_DOCUMENTS}\b[^.!?]*?\b(?:do|does|did)(?:\s+not|n['\u2019]t)\s+"
    rf"{_ADVERB}(?:state|specify|mention|say|give|report|provide|contain"
    r"|describe|include|indicate|name|list|discuss|cover|explain|address)\b"
    r"|\b(?:is|are|was|were|be)(?:\s+not|n['\u2019]t)\s+"
    rf"{_ADVERB}(?:stated|specified|mentioned|given|reported|provided"
    r"|described|included|indicated|found|documented|available|discussed"
    rf"|determined)\b[^.!?]*?\b{_DOCUMENTS}\b"
    rf"|\bno\s+(?:information|mention|details?|indication|statement)\b[^.!?]*?"
    rf"\b{_DOCUMENTS}\b",
    re.I,
)
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class OutlineEntry:
    """One question and what came out of it.

    Attributes
    ----------
    number: int
        One-based position of the turn in the saved conversation. Turns that
        are left out keep theirs.
    turn_uuid: str
        Identity of the turn. A branch keeps it.
    question: str
        The question as the user wrote it.
    result: str
        The sentence saved with the answer, without Markdown; an ellipsis
        marks one that was saved in part. Empty if it only repeats the
        question, as for "We use the 532 nm laser.", or if such a statement
        got no complete answer.
    status: "answered" | "not_found" | "unanswered"
        ``not_found`` if the answer says that the documents do not state it,
        ``unanswered`` if there is no complete answer. A statement of the user
        is always ``answered``, because it leaves nothing open.

    """

    number: int
    turn_uuid: str
    question: str
    result: str
    status: str = ANSWERED

    @property
    def outcome(self) -> str:
        """Tell in a few words what came out of the question.

        Returns
        -------
        str
            The result, or that the documents do not state it, or that there
            is no complete answer.

        """

        return _OUTCOMES.get(self.status, self.result)

    def written(self) -> str:
        """Write the question on one line, for a text to copy.

        Returns
        -------
        str
            The question without line breaks and Markdown, and at most its
            beginning if it is long.

        """

        text = _without_marks(self.question)
        if len(text) <= _WRITTEN_QUESTION:
            return text
        kept = text[:_WRITTEN_QUESTION].rsplit(" ", 1)[0]
        return kept.rstrip(" ,;:") + "\u2026"

    def line(self, *, title: bool = False) -> str:
        """Write the question and what came out of it on one line.

        Parameters
        ----------
        title: bool, optional
            Whether to emphasize the question. Defaults to False.

        Returns
        -------
        str
            Markdown text without a list mark.

        """

        question = f"**{self.written()}**" if title else self.written()
        return question + (f" \u2192 {self.outcome}" if self.outcome else "")


@dataclass(frozen=True, slots=True)
class OutlineTopic:
    """Questions that belong together, in order.

    Attributes
    ----------
    entries: tuple[OutlineEntry, ...]
        At least one question.

    """

    entries: tuple[OutlineEntry, ...]

    @property
    def title(self) -> str:
        """Return the first question of the topic.

        Returns
        -------
        str
            Exact text of the question.

        """

        return self.entries[0].question


@dataclass(frozen=True, slots=True)
class ConversationOutline:
    """The topics of one conversation.

    Attributes
    ----------
    topics: tuple[OutlineTopic, ...]
        Topics in the order of their first questions.
    left_out: tuple[int, ...]
        Positions of the turns that are not part of the topics.
    confirmed: tuple[OutlineEntry, ...]
        Those among them that KíLín only confirmed, because the user asked to
        remember something, and that still hold. They have no result.
    forgotten: tuple[int, ...]
        Positions of the confirmations that no longer hold.
    remembered: tuple[ListedEntry, ...]
        What KíLín remembers in this conversation, in the order in which it
        counts.
    revision: str
        Revision of the file with these entries, or empty.

    """

    topics: tuple[OutlineTopic, ...] = ()
    left_out: tuple[int, ...] = ()
    confirmed: tuple[OutlineEntry, ...] = ()
    forgotten: tuple[int, ...] = ()
    remembered: tuple[ListedEntry, ...] = ()
    revision: str = ""

    def with_status(self, status: str) -> tuple[OutlineEntry, ...]:
        """List the questions with one status, over all topics.

        Parameters
        ----------
        status: str
            ``answered``, ``not_found`` or ``unanswered``.

        Returns
        -------
        tuple[OutlineEntry, ...]
            Questions in the order in which they were asked.

        """

        return tuple(sorted(
            (entry for topic in self.topics for entry in topic.entries
             if entry.status == status),
            key=lambda entry: entry.number,
        ))

    @property
    def questions(self) -> int:
        """Count the questions of all topics.

        Returns
        -------
        int
            Questions in the outline, without those that were left out.

        """

        return sum(len(topic.entries) for topic in self.topics)

    def lines(self) -> tuple[tuple[str, OutlineEntry], ...]:
        """Write every question as a line of a Markdown list.

        Returns
        -------
        tuple[tuple[str, OutlineEntry], ...]
            Lines with their questions: the first question of each topic,
            then the further ones, indented.

        """

        return tuple(
            (("  - " if position else "- ") + entry.line(title=not position),
             entry)
            for topic in self.topics
            for position, entry in enumerate(topic.entries)
        )

    def markdown(self, *, missing: bool = True) -> str:
        """Write the outline as a Markdown list.

        Parameters
        ----------
        missing: bool, optional
            Whether to list the questions that the documents do not answer
            once more at the end. Defaults to True.

        Returns
        -------
        str
            What KíLín remembers, then a line for each topic with its first
            question, the further questions below it, and what came out of
            each. Empty without both.

        """

        lines = [line for line, _ in self.lines()]
        if self.remembered:
            lines = ["**Always remembered**", "",
                     *remembered_lines(self.remembered),
                     *(("", "**Topics**", "") if lines else ()), *lines]
        unknown = self.with_status(NOT_FOUND) if missing else ()
        if unknown:
            lines += ["", f"**{_OUTCOMES[NOT_FOUND]}**", ""]
            lines += [f"- {entry.written()}" for entry in unknown]
        return "\n".join(lines)


def remembered_lines(
    entries: Sequence[ListedEntry], *, project: bool = True,
) -> tuple[str, ...]:
    """Write what KíLín remembers as lines of a Markdown list.

    Parameters
    ----------
    entries: Sequence[ListedEntry]
        Entries in the order of the list.
    project: bool, optional
        Whether to tell which ones hold in the whole project. Defaults to
        True.

    Returns
    -------
    tuple[str, ...]
        One line for each, in the user's words.

    """

    return tuple(
        f"- {item.entry.text}"
        + (" *(whole project)*" if project and item.entry.project else "")
        for item in entries)


def _without_marks(text: str) -> str:
    """Take Markdown and line breaks out of a text that is quoted on a line.

    Parameters
    ----------
    text: str
        Question, or a sentence saved with an answer.

    Returns
    -------
    str
        The words alone. Underscores stay, because ``__init__`` and
        ``trial_plan.md`` are names, and so do single signs, as in ``2 * 3``.

    """

    text = " ".join(filter(None, (
        _LINE_MARK.sub("", line).strip() for line in text.splitlines()
    )))
    return " ".join(_EMPHASIS.sub(
        lambda match: next(
            match[name] for name in ("text", "one", "code", "label")
            if match[name] is not None
        ), text,
    ).split())


def _tool(parameters: Mapping[str, object]) -> object:
    """Name the tool that answered a turn.

    Parameters
    ----------
    parameters: Mapping[str, object]
        Saved parameters of the turn.

    Returns
    -------
    object
        Registered name, or None for a direct answer.

    """

    tool = parameters.get("tool")
    return tool.get("name") if isinstance(tool, Mapping) else None


def _states_only(message: str) -> bool:
    """Tell whether a message only states something.

    Parameters
    ----------
    message: str
        Message of the user.

    Returns
    -------
    bool
        True if every sentence is recognized as one that tells something.
        False for a question, a request and a long text, and if in doubt.

    """

    return len(message) <= _STATEMENT and "?" not in message and all(
        states_something(sentence)
        for sentence in _SENTENCE_END.split(message.strip()))


def saved_sentence(turn: object) -> str:
    """Return the sentence that was saved with an answer.

    Parameters
    ----------
    turn: object
        Saved turn with its question, answer and parameters.

    Returns
    -------
    str
        Complete sentence, or the saved part with an ellipsis, without
        Markdown. Empty if it only repeats the question, and for a statement
        without a complete answer.

    """

    if turn.parameters.get("completion") and _states_only(turn.question):
        return ""
    saved = _stored_representation(turn, 1)
    complete = saved.get("full_summary")
    if isinstance(complete, str) and complete.strip():
        return _without_marks(complete)
    text = str(saved["summary"])
    if _repeat_key(text) == _repeat_key(turn.question):
        return ""
    # Older turns, and answers without a sentence by the routing model, have
    # only the part that fits into its prompt. The first sentence of an answer
    # can be a whole list, so it is not completed from there.
    full = len(text) == _REPRESENTATION_MAX_CHARACTERS
    return _without_marks(text) + ("\u2026" if full else "")


def _status(turn: SimpleNamespace, result: str) -> str:
    """Tell whether a question was answered from the documents.

    Parameters
    ----------
    turn: SimpleNamespace
        Saved turn.
    result: str
        Sentence saved with its answer.

    Returns
    -------
    str
        ``answered``, ``not_found`` or ``unanswered``.

    """

    parameters = turn.parameters
    if parameters.get("completion") and not _states_only(turn.question):
        return UNANSWERED
    tool = _tool(parameters)
    if (tool is None or tool in _ANSWERING_TOOLS) and _ASKS.search(
            turn.question):
        answer = " ".join(strip_thinking(turn.answer).split())
        first = _SENTENCE_END.split(answer, maxsplit=1)[0]
        if _NOT_STATED.search(first) or _NOT_STATED.search(result):
            return NOT_FOUND
    return ANSWERED


def outline_conversation(
    turns: Sequence[Mapping[str, object] | object],
    project: ProjectType,
    ratings: FeedbackSnapshot,
    remembered: RememberedSnapshot = RememberedSnapshot(),
) -> ConversationOutline:
    """Outline the saved turns of one conversation.

    Parameters
    ----------
    turns: Sequence[Mapping[str, object] | object]
        All turns in their saved order, as records of the conversation file
        or as loaded turns.
    project: ProjectType
        Effective project type. It tells which intents are small talk.
    ratings: FeedbackSnapshot
        The user's marks. A disliked message, or one that is excluded from the
        memory, takes its turn out of the outline.
    remembered: RememberedSnapshot, optional
        What KíLín remembers in the project. Defaults to nothing.

    Returns
    -------
    ConversationOutline
        Topics with their questions, the turns that were left out, what KíLín
        only confirmed, and what it remembers here.

    Notes
    -----
    A turn that is left out still connects others: a question that is related
    to it stays in the same topic. If it was the first one, the next question
    gives the topic its title.

    """

    fields = ("question", "answer", "evidence", "parameters",
              "conversation_turn_uuid")
    saved = [
        SimpleNamespace(**{
            name: turn[name] if isinstance(turn, Mapping)
            else getattr(turn, name) for name in fields
        }) for turn in turns
    ]
    replaced = replaced_turns(turn.parameters for turn in saved)
    forgotten = forgotten_turns(
        ((turn.conversation_turn_uuid, turn.parameters) for turn in saved),
        remembered.entries)
    topic: dict[int, int] = {}
    entries: dict[int, list[OutlineEntry]] = {}
    left_out: list[int] = []
    confirmed: list[OutlineEntry] = []
    before = None
    for number, turn in enumerate(saved, 1):
        parameters = turn.parameters
        related = [item for item in parameters.get("related_turn_ids") or ()
                   if item in topic]
        about_chat = "about_chat" in parameters
        marks = [ratings.get(turn.conversation_turn_uuid, role)
                 for role in (USER_ROLE, ASSISTANT_ROLE)]
        rejected = number in replaced or any(
            mark.excluded or mark.reaction == "disliked" for mark in marks)
        if parameters.get("intent") == REMEMBERING.intent_id:
            left_out.append(number)
            if not rejected and number not in forgotten:
                confirmed.append(OutlineEntry(
                    number, turn.conversation_turn_uuid, turn.question, ""))
            continue
        if (_ignores_conversation(turn, project)
                or _tool(parameters) == TOOL_ASSISTANT_GUIDE
                or about_chat and not related):
            left_out.append(number)
            continue
        origin = max(related) if related else (
            before if refers_back(turn.question) else None)
        topic[number] = number if origin is None else topic[origin]
        before = number
        if about_chat or rejected:
            left_out.append(number)
            continue
        result = saved_sentence(turn)
        entries.setdefault(topic[number], []).append(OutlineEntry(
            number, turn.conversation_turn_uuid, turn.question, result,
            _status(turn, result),
        ))
    # What was said with a question that was asked again belongs to the last
    # one of these turns.
    place, places = 0, {}
    for number in range(len(saved), 0, -1):
        place = place if number in replaced else number
        places[saved[number - 1].conversation_turn_uuid] = place
    return ConversationOutline(
        tuple(OutlineTopic(tuple(group)) for group in sorted(
            entries.values(), key=lambda group: group[0].number)),
        tuple(left_out), tuple(confirmed), tuple(sorted(forgotten)),
        tuple(ListedEntry(entry, places.get(entry.turn_uuid, 0))
              for entry in remembered.for_chat(places)),
        remembered.revision,
    )
