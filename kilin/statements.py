"""Take note of what the user only tells.

"The first ferry leaves at 7:10 now." asks for nothing. Read as a question, it
gets an answer such as "The documents do not mention this time." So KíLín
writes a note instead. It quotes the user, and if a file says something about
it, one sentence tells what: "The timetable has 7:40 [1]."

Key Features
------------
- A model tells such messages from requests (``kilin.answering``); the router
  model is not asked, and it cannot choose this intent.
- No model repeats what the user has said, so a note cannot turn it around, in
  any language.
- A model writes only what a file says. Its sentence is left out if it cites
  no passage, if it only repeats the user, and if it asks something or tells
  what the files do not mention.
- The message is not added to what KíLín remembers. ``kilin.remembering`` is
  for that.

Module Structure
----------------
- ``STATEMENT``

    Intent that is saved with a note.

- ``intent_of``

    Find an intent of a project type, or this one.

- ``Note``

    What the user tells, and what a file says about it.

- ``PASSAGE_SYSTEM``, ``passage_prompt``, ``passage_sentence``

    Ask a model what a file says, and take the sentence from its reply.

Examples
--------
>>> from kilin.statements import Note
>>> Note("We take the night train.", "The plan has a bus [1].").text
'Noted: \u201cWe take the night train.\u201d The plan has a bus [1].'

"""

from __future__ import annotations

from collections.abc import Iterator, Sequence, Set
from dataclasses import dataclass
import re
from typing import Final

from kilin._citation_matching import _Passage, statement_terms
from kilin._citation_text import cited_numbers, remove_history_citations
from kilin._settled_citations import remove_settled_citations
from kilin.answering import _QUESTION_MARK
from kilin.languages import MESSAGES
from kilin.project_type import (
    HISTORY_POLICY_RELEVANT, RETRIEVAL_MODE_SEARCH,
    RETRIEVAL_STRATEGY_HYBRID, Intent, ProjectType,
)

__all__ = [
    "PASSAGE_SYSTEM", "STATEMENT", "Note", "intent_of", "passage_prompt",
    "passage_sentence",
]

_COMMON: Final = MESSAGES.common_words
_TEXTS: Final = MESSAGES.chat_answers
_WORDS: Final = MESSAGES.chats

# No project type has this intent, so the router never chooses it.
STATEMENT: Final[Intent] = Intent(
    "statement", "What the user tells without asking for anything.",
    system_prompt="", answer_guidance="",
    history_policy=HISTORY_POLICY_RELEVANT,
    retrieval_mode=RETRIEVAL_MODE_SEARCH,
    retrieval_strategy=RETRIEVAL_STRATEGY_HYBRID,
    memory_read=False,
)

# How a model is asked what a file says. An example in these words would turn
# up in the notes. A change needs trials with small and large models.
PASSAGE_SYSTEM: Final[str] = (
    "You help KíLín, which works with the files of a project. You tell what a "
    "file says, in one sentence."
)
_NOTHING: Final[str] = "NOTHING"
_ASK: Final[str] = (
    "If this changes what a passage says, or if a value from a passage is "
    "needed now, tell what the passage says about it, in one short sentence "
    "and in the language of the new text. Begin with the name of the file, "
    "and end with the number of the passage in square brackets.\n"
    f"If there is no such passage, reply only: {_NOTHING}"
)

# Characters of the user's words in a note. The message stands above it.
_LONGEST_QUOTE: Final[int] = 200
# A number in square brackets, which the chat would link to a passage.
_BRACKETED: Final[re.Pattern[str]] = re.compile(
    r"\[(\d+(?:\s*[,\u2013-]\s*\d+)*)\]")
_MARKS: Final[str] = ".!?\u2026\u3002\uff01\uff1f"
# Where a sentence ends, with the citations behind its period. Not behind
# "Dr.", "Fig.", the "K." of a name, or the number in "4. Mai".
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(
    "".join(rf"(?<!\b{word})" for word in (
        *_COMMON.ABBREVIATIONS, *_COMMON.TITLES, r"[^\W\d_]"))
    + rf"(?<!\s\d)(?<!\s\d\d)[{_MARKS}]+[\"'\u201d\u2019)\]*_]*"
    r"(?:[ \t]*\[\d[\d\s,]*\])*"
    r"(?=\s*$|\s+(?:[^\Wa-z_]|[\"'\u201c\u2018(\[*])"
    r"|(?<=[\u3002\uff01\uff1f])\S)")
_LINE_MARK: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:[-*+\u2022>]\s+|\d+[.)]\s+)*")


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
        The intent. None for an identifier that the project type does not
        have, except that of ``STATEMENT``.

    """

    own = project.intents.get(intent_id) if isinstance(
        intent_id, str) else None
    return STATEMENT if (
        own is None and intent_id == STATEMENT.intent_id) else own


@dataclass(frozen=True, slots=True)
class Note:
    """What KíLín writes about a message that only tells something.

    Attributes
    ----------
    message: str
        What the user tells.
    found: str
        What a file says about it, with its citation. Empty if there is
        nothing.

    """

    message: str
    found: str = ""

    @property
    def text(self) -> str:
        """Write the note.

        Returns
        -------
        str
            The user's words as a quote, on one line and shortened if they are
            long, and what a file says. A number in square brackets, such as
            "[2]", stands in round ones, because the note does not cite it.

        """

        words = " ".join(self.message.split())
        if len(words) > _LONGEST_QUOTE:
            words = words[:_LONGEST_QUOTE].rsplit(" ", 1)[0].rstrip(
                " ,;:") + "\u2026"
        end = "" if words.endswith(tuple(_MARKS)) else "."
        words = _BRACKETED.sub(r"(\1)", words)
        return " ".join(filter(None, (
            f"{_TEXTS.NOTED}: \u201c{words}\u201d{end}", self.found)))

    @property
    def summary(self) -> str:
        """Write the note without the user's words, for an outline.

        Returns
        -------
        str
            One or two sentences without citations. The message always stands
            next to them.

        """

        return " ".join(filter(None, (
            f"{_TEXTS.NOTED}.", remove_history_citations(self.found))))


def passage_prompt(
    message: str, evidence: Sequence[_Passage],
    before: tuple[str, str] | None = None,
) -> str:
    """Ask a model what a file says about something new.

    Parameters
    ----------
    message: str
        What the user tells.
    evidence: Sequence[_Passage]
        Passages of the files, found with its words.
    before: tuple[str, str] | None, optional
        The last message and its answer in short, if this one points back to
        them ("That is not enough for us."). Defaults to ``None``.

    Returns
    -------
    str
        The passages, the message, and what to write about them. A passage
        has only its number and the name of its file in front, because small
        models copy everything else that stands there.

    """

    return "\n\n".join((
        "Passages from the files of the project:",
        *(f"[{item.citation}] {item.path.name}\n{item.text.strip()}"
          for item in evidence),
        *(("This was said before: {}\nThe answer was: {}".format(*before),)
          if before else ()),
        f"This is new: \"{message}\"", _ASK))


def _terms(text: str) -> Set[str]:
    """Return the words by which a sentence is compared with the message.

    Parameters
    ----------
    text: str
        The message, or a sentence of a model.

    Returns
    -------
    Set[str]
        The distinctive words and numbers, or all words of a text without
        any, such as one in Chinese.

    """

    text = remove_history_citations(text)
    return statement_terms(text) or set(
        re.findall(r"\w+", text.casefold()))


def _sentences(reply: str) -> Iterator[str]:
    """Split the reply of a model into sentences.

    Parameters
    ----------
    reply: str
        Its text.

    Yields
    ------
    str
        Each sentence with its citations, without the mark of a list. One
        without a period counts only if it ends with a citation: the reply
        can have been cut off.

    """

    for line in reply.splitlines():
        line = _LINE_MARK.sub("", line).strip()
        begin = 0
        for match in _SENTENCE_END.finditer(line):
            yield line[begin:match.end()].strip()
            begin = match.end()
        if line[begin:].endswith(("]", *_MARKS)):
            yield line[begin:].strip()


def passage_sentence(
    reply: str, message: str, evidence: Sequence[_Passage],
) -> str:
    """Take what a file says from the reply of a model.

    Parameters
    ----------
    reply: str
        Reply to ``passage_prompt``, with citations such as "[1]".
    message: str
        What the user tells.
    evidence: Sequence[_Passage]
        Passages that the model was given.

    Returns
    -------
    str
        The first sentence that cites them and no others, and that says more
        than the message. Empty if there is none. A question is none, and
        neither is a sentence about what the files do not mention, or one
        with a citation for what only the user says. What stands behind the
        word "nothing" does not count.

    """

    numbers = {item.citation for item in evidence}
    told = _terms(message)
    for sentence in _sentences(re.split(
            rf"\b{_NOTHING}\b", reply, maxsplit=1, flags=re.I)[0]):
        cited = cited_numbers(sentence)
        if (
            cited and numbers.issuperset(cited)
            and not _QUESTION_MARK.search(sentence)
            and not _WORDS.NOT_STATED.search(sentence)
            and not remove_settled_citations(
                sentence, evidence, (message,))[1]
            and _terms(sentence) - told
        ):
            return sentence
    return ""
