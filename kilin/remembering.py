"""Confirm what the user asked KíLín to remember, and use it in answers.

"From now on, all lengths are in micrometres." asks for nothing else. KíLín
answers it with a fixed text that repeats the user's words. No model is called
and nothing is searched. A message that also asks for something is answered as
usual, and its sentence is remembered next to that.

Every later answer that a model writes gets the entries as a list, in the
user's words. What the user settled is no document's statement, and a
model does not always keep the two apart. So the entries that a question is
about are also shown below the answer, without a model.

Key Features
------------
- The confirmation tells whether the words hold for the chat or the project.
- A chat with too many entries gets no further one, and the answer says so.
- A confirmation whose entry was removed is no longer shown to a model.
- Whoever writes what a document says gets only the wishes about the answers.

Module Structure
----------------
- ``Confirmation``

    What is remembered of a message, and the answer to one that asks for
    nothing else.

- ``not_remembered``

    Tell that there is no place for further entries.

- ``forgotten_turns``

    Find the confirmations that no longer hold.

- ``in_words``

    The words of the entries, each once.

- ``PromptList``

    What the prompt of one answer gets of them, and where it stands.

- ``concerning``

    Find the entries that a question or its answer is about.

- ``ListedEntry``

    An entry with the place where it was said, for a list.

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

from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
import re
from typing import Final

from kilin._citation_matching import statement_terms
from kilin._citation_text import remove_history_citations
from kilin.conversation_memory.remembered import (
    RememberedEntry, RememberedLimitError,
)
from kilin.project_type import (
    HISTORY_POLICY_NONE, HISTORY_POLICY_RELEVANT, RETRIEVAL_MODE_NONE,
    RETRIEVAL_STRATEGY_HYBRID, Intent,
)
from kilin.regeneration import REPLACES_FIELD
from kilin.to_remember import Entry, is_wish
from kilin.tools._registry import (
    TOOL_BATCH_REVIEW, TOOL_FIND_FACT, TOOL_GENERATE_PAPER_SUMMARY,
    TOOL_PAPER_OVERVIEW, TOOL_PROJECT_SUMMARY, TOOL_SHOW_SOURCE,
    TOOL_WRITING_CHECK, _BUILTIN_TOOL_ORDER,
)

__all__ = [
    "REMEMBERING", "Confirmation", "ListedEntry", "PromptList", "concerning",
    "forgotten_turns", "in_words", "not_remembered",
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

# The answer to "Remember that."
_WHAT: Final[str] = (
    "Nothing is remembered yet, because I can't tell which words you mean. "
    "Click **Remember this** below your message or below an answer, or write "
    "the sentence itself, for example \u201cRemember that the samples are "
    "kept at 4 \u00b0C.\u201d"
)
# The list in a prompt. Its words are those of the tests with five models
# (docs/answering_pipeline.md); a change needs new ones.
_HEAD: Final[str] = "The user asked you to remember this, in these words:"
_ABOUT_ANSWERS: Final[str] = (
    "- What it says about your answers (language, length, units, format, "
    "words) applies to this answer, unless the question itself asks for "
    "something else."
)
_SETTLED: Final[str] = (
    "- Everything else is settled by the user and counts more than the "
    "documents. If the documents say something else, give what the user "
    "settled first and then what the documents say. Only if the question "
    "asks what a document says, answer from the document.\n"
    "- It does not come from the documents: give it no citation number, and "
    "never write that a document, a file, the notes or the material says it. "
    'Write "you decided" or "as you told me".'
)
_LATER: Final[str] = (
    "- If two of these contradict each other, the later one counts."
)
_NOT_ASKED: Final[str] = (
    "- Leave out everything here that the question does not ask about."
)
# Tools whose model answers a question. They get the whole list.
_ANSWERING_TOOLS: Final[frozenset[str]] = frozenset((
    TOOL_BATCH_REVIEW, TOOL_FIND_FACT, TOOL_PAPER_OVERVIEW,
))
# Tools that write a report about documents, or rewrite a line of one. What
# the user has settled would stand there as a statement of the document.
_WISHES_IN_INSTRUCTIONS: Final[frozenset[str]] = frozenset((
    TOOL_GENERATE_PAPER_SUMMARY, TOOL_PROJECT_SUMMARY, TOOL_WRITING_CHECK,
))
# An answer repeats an entry if one of its sentences has this share of the
# entry's words. A question is about an entry that has this share of its own.
_REPEATED: Final[float] = 0.7
_ASKED: Final[float] = 0.6
# An answer overlooks an entry if one of its sentences has this share of the
# words, but another number or date.
_OVERLOOKED: Final[float] = 0.5
_DATES: Final[frozenset[str]] = statement_terms(
    "january february march april may june july august september october "
    "november december monday tuesday wednesday thursday friday saturday "
    "sunday"
)
_SENTENCES: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?])[\"'\u201d\u2019)\]*_]*\s+|\n+")
# Words that tell how something is remembered or asked, not what.
_FRAME: Final[frozenset[str]] = statement_terms(
    "agreed always asked chat day decided every first follow from going how "
    "keep kind last later long many mind much never next note now often only "
    "please project remember said settled that the this time told what when "
    "where which who why with you your"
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
        The sentences, in the order of the message. None for "Remember
        that.", which does not say what is meant.
    asks: bool
        Whether the message also asks for something. It is then answered as
        usual, and this is not its answer.
    refused: bool
        Whether nothing is remembered, because the chat has too many entries
        or because there are none.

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


@dataclass(frozen=True, slots=True)
class ListedEntry:
    """An entry with the place where it was said.

    Attributes
    ----------
    entry: RememberedEntry
        The entry.
    number: int
        Position of its turn in the chat. 0 if this chat is not listed or
        deleted.
    conversation_id: str
        The chat, in a list for several chats. Otherwise empty.
    name: str
        Its name, or empty.

    """

    entry: RememberedEntry
    number: int = 0
    conversation_id: str = ""
    name: str = ""


def not_remembered(entries: Sequence[Entry]) -> str:
    """Tell that something is not remembered.

    Parameters
    ----------
    entries: Sequence[Entry]
        Sentences that are not remembered, because the chat has too many
        entries. Empty if the message does not say what is meant.

    Returns
    -------
    str
        The words, why, and what the user can do.

    """

    if not entries:
        return _WHAT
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


def in_words(entries: Iterable[RememberedEntry | Entry]) -> tuple[str, ...]:
    """Return the words of entries, each once.

    Parameters
    ----------
    entries: Iterable[RememberedEntry | Entry]
        Entries in the order in which they count.

    Returns
    -------
    tuple[str, ...]
        Their words. What was said twice stands where it was said last.

    """

    words: dict[str, str] = {}
    for entry in entries:
        key = entry.text.casefold()
        words.pop(key, None)
        words[key] = entry.text
    return tuple(words.values())


def _written(entries: Sequence[str], *, wishes: bool) -> str:
    """Write entries as a list for the prompt of an answer.

    Parameters
    ----------
    entries: Sequence[str]
        Their words, in the order in which they count.
    wishes: bool
        Whether they are only wishes about the answers.

    Returns
    -------
    str
        The list and how to use it. Empty without entries.

    """

    if not entries:
        return ""
    return "\n".join((
        _HEAD, *(f"- {entry}" for entry in entries), "", "Use it like this:",
        _ABOUT_ANSWERS, *((_LATER,) if wishes else (
            _SETTLED, _LATER, _NOT_ASKED)),
    ))


@dataclass(frozen=True, slots=True)
class PromptList:
    """What the prompt of one answer gets, and where it stands.

    Attributes
    ----------
    entries: tuple[str, ...]
        Words of all entries that hold.
    given: tuple[str, ...]
        Those in the prompt, in the same order.
    question: str
        The list next to the question. Empty if it stands elsewhere or if
        there is nothing to give.
    instructions: str
        The list as a part of the instructions, or empty.

    """

    entries: tuple[str, ...] = ()
    given: tuple[str, ...] = ()
    question: str = ""
    instructions: str = ""

    @classmethod
    def for_intent(
        cls, entries: Sequence[str], intent: Intent,
    ) -> PromptList:
        """Choose the entries and their place for an answer.

        Parameters
        ----------
        entries: Sequence[str]
            Words of all entries that hold.
        intent: Intent
            Intent of the answer.

        Returns
        -------
        PromptList
            All entries, next to the question, for tools that answer a
            question, and for direct answers in the instructions as well.
            Only the wishes for tools whose text says or rewrites what a
            document says, and for small talk.
            Nothing for tools that write no text of their own.

        """

        entries = tuple(entries)
        wishes = tuple(entry for entry in entries if is_wish(entry))
        tool = intent.tool.name if intent.tool is not None else None
        if tool in _WISHES_IN_INSTRUCTIONS or (
            tool is None and intent.history_policy == HISTORY_POLICY_NONE
            and intent.retrieval_mode == RETRIEVAL_MODE_NONE
        ):
            return cls(entries, wishes,
                       instructions=_written(wishes, wishes=True))
        if tool == TOOL_SHOW_SOURCE:
            return cls(entries, wishes, _written(wishes, wishes=True))
        if tool in _BUILTIN_TOOL_ORDER and tool not in _ANSWERING_TOOLS:
            return cls(entries)
        text = _written(entries, wishes=False)
        # A direct answer follows it much better with the list in both places
        # (docs/answering_pipeline.md).
        return cls(entries, entries, text, text if tool is None else "")

    @property
    def wishes(self) -> str:
        """Write only the wishes, for a tool that says what a document says.

        Returns
        -------
        str
            The list, or an empty text.

        """

        return _written(tuple(entry for entry in self.entries
                              if is_wish(entry)), wishes=True)

    @property
    def settled(self) -> tuple[str, ...]:
        """List the given entries that are no wishes about the answers.

        Returns
        -------
        tuple[str, ...]
            Their words.

        """

        return tuple(entry for entry in self.given if not is_wish(entry))


def concerning(
    entries: Sequence[str], question: str, answer: str,
) -> tuple[str, ...]:
    """Find the entries that a question or its answer is about.

    Parameters
    ----------
    entries: Sequence[str]
        Words of all entries that hold.
    question: str
        Question of the user.
    answer: str
        Final answer, without thinking.

    Returns
    -------
    tuple[str, ...]
        What the user settled and the question asks about, or the answer
        repeats or overlooks: "from April to October" for "in March, not in
        April". Wishes about the answers are left out: they are about every
        question.

    Notes
    -----
    Words are compared, not meanings. In an answer in another language than
    the entry, only the question and the numbers can match.

    """

    asked = statement_terms(question) - _FRAME
    said = [statement_terms(sentence) for sentence in _SENTENCES.split(
        remove_history_citations(answer)) if sentence.strip()]
    found = []
    for entry in entries:
        terms = statement_terms(entry) - _FRAME
        if is_wish(entry) or not terms:
            continue
        if (len(terms & asked) >= _ASKED * max(len(asked), 1)
                or any(_weight(terms & sentence) >= _REPEATED * _weight(terms)
                       for sentence in said)
                or terms & asked and any(
                    _overlooks(sentence, terms, asked) for sentence in said)):
            found.append(entry)
    return tuple(found)


def _overlooks(
    sentence: Set[str], entry: Set[str], asked: Set[str],
) -> bool:
    """Tell whether a sentence says something else than an entry.

    Parameters
    ----------
    sentence: Set[str]
        Words and numbers of a sentence of an answer.
    entry: Set[str]
        Those of the entry.
    asked: Set[str]
        Those of the question.

    Returns
    -------
    bool
        True if the sentence has much of the entry, not only what was asked,
        and each of them has a number or a date that the other one lacks.

    """

    here, there = ({term for term in terms
                    if term[0].isdigit() or term in _DATES}
                   for terms in (sentence, entry))
    return (len(entry & sentence) >= max(2, _OVERLOOKED * len(entry))
            and bool((entry & sentence) - asked)
            and bool(here - there) and bool(there - here))


def _weight(terms: Iterable[str]) -> int:
    """Sum up how much terms tell about one another.

    Parameters
    ----------
    terms: Iterable[str]
        Words and numbers.

    Returns
    -------
    int
        A number counts like two words.

    """

    return sum(2 if term[0].isdigit() else 1 for term in terms)
