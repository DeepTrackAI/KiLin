"""Recognize what a message asks KíLín to remember, by its wording.

"From now on, all lengths are in micrometres." and "Remember that the boat is
in Vadstena." are meant for more than one answer. This module finds such
sentences in a message, with the wordings of the language in
``kilin.languages``. Nothing is read but the message, and no model is called.

A sentence is something to remember if it says so rather explicitly:

- "Remember ...", "Keep in mind ...", "Note: ...", "..., please remember this",
- "From now on ...", "In future, ...", "As a rule ...",
- "Always ...", "Never ...", "Whenever I ask for a table, give me LaTeX.",
- "In this project, ..." or "In this chat, ..." with a statement or a wish,
- "We decided ...", "Our decision: ...",
- "Keep every answer below 40 words.", "In all answers, ...".

A statement alone ("We use the 532 nm laser.") is not, and neither is a
question, a request about one text or answer, or a sentence in quotation marks.

Key Features
------------
- The user's words are kept as they are, with an explanation that stands next
  to them.
- Tells whether the message also asks for something.
- Recognizes a sentence that names the project.
- Tells a wish about the answers ("Always answer in German.") from what the
  user has settled ("We decided to survey twelve sites.").

Module Structure
----------------
- ``to_remember``

    Find what a message asks to remember, or None.

- ``ToRemember``, ``Entry``

    What was found.

- ``is_wish``

    Tell whether an entry is about KíLín's answers.

Examples
--------
>>> from kilin.to_remember import is_wish, to_remember
>>> to_remember("In this project, depths are in metres.").entries[0]
Entry(text='In this project, depths are in metres.', project=True)
>>> to_remember("Remember that it is broken. Which one do we take?").asks
True
>>> to_remember("Which laser should we use from now on?") is None
True
>>> is_wish("Always answer in German."), is_wish("We decided to use metres.")
(True, False)

"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final, NamedTuple

from kilin.about_chat import _QUOTED
from kilin.answering import states_something
from kilin.conversation_memory.remembered import LONGEST_ENTRY
from kilin.languages import MESSAGES

__all__ = ["Entry", "ToRemember", "is_wish", "only_points", "to_remember"]

_COMMON: Final = MESSAGES.common_words
_WORDS: Final = MESSAGES.to_remember

_SENTENCE: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?])" + "".join(
        rf"(?<!\b{word}\.)"
        for word in (*_COMMON.ABBREVIATIONS, *_COMMON.TITLES))
    + r"\s+(?=[A-Z\u00c0-\u00de0-9\"'\u201c\u2018(\[])"
    # A new line that does not go on with the sentence or list a point of it.
    r"|\s*\n\s*(?=[A-Z\u00c0-\u00de\"\u201c])")


class Entry(NamedTuple):
    """Something to remember, in the user's words.

    Attributes
    ----------
    text: str
        One or more sentences, on one line.
    project: bool
        Whether it names the project and holds in all its chats. Otherwise it
        holds in the chat in which it was said.

    """

    text: str
    project: bool = False


@dataclass(frozen=True, slots=True)
class ToRemember:
    """What a message asks to remember.

    Attributes
    ----------
    entries: tuple[Entry, ...]
        At least one, in the order of the message.
    asks: bool
        Whether the message also asks for something.

    """

    entries: tuple[Entry, ...]
    asks: bool = False


def _unquoted(text: str) -> str:
    """Replace the words in quotation marks, which are not the user's own.

    Parameters
    ----------
    text: str
        Sentence with straight apostrophes.

    Returns
    -------
    str
        The sentence with an empty pair of quotation marks in their place.

    """

    return _QUOTED.sub('""', text)


def _kind(sentence: str) -> str:
    """Tell what one sentence of a message is.

    Parameters
    ----------
    sentence: str
        Sentence on one line.

    Returns
    -------
    str
        ``remember`` for something to remember, ``besides`` for what is that
        only without a request next to it, ``points`` for "Remember that.",
        ``tells`` for a statement, ``asks`` for a question or request, and
        nothing for "Thanks!".

    """

    text = _unquoted(sentence.replace("\u2019", "'"))
    if _WORDS.FILLER.match(text):
        return ""
    polite = _WORDS.POLITE.sub("", text)
    if polite != text:
        text = polite.rstrip("? ")
    elif text.rstrip("\"') ]").endswith("?") or _WORDS.ASKS.match(text):
        return "asks"
    for kind, pattern in (("points", _WORDS.POINTS),
                          ("remember", _WORDS.EXPLICIT),
                          ("besides", _WORDS.BESIDES)):
        if pattern.search(text):
            return kind
    return "tells" if (
        states_something(text) or _WORDS.EXPLAINS.match(text)) else "asks"


def _sentences(message: str) -> list[str]:
    """Split a message into sentences and points of a list.

    Parameters
    ----------
    message: str
        Message as typed.

    Returns
    -------
    list[str]
        Its sentences in order, each on one line.

    """

    return [" ".join(part.split()) for part in _SENTENCE.split(
        message.strip()) if part.strip()]


def to_remember(message: str) -> ToRemember | None:
    """Find what a message asks to remember.

    Parameters
    ----------
    message: str
        Message of the user.

    Returns
    -------
    ToRemember | None
        The sentences to remember, each with the statements around it that
        explain it. None if there are none, for a long message, and for one
        with a text to work on.

    Notes
    -----
    "Remember that." alone has no entry, because the message does not say
    what is meant. ``only_points`` recognizes it.

    """

    if len(message) > LONGEST_ENTRY or _WORDS.WORKS_ON.match(
            message.replace("\u2019", "'")):
        # A long message is a text to work on, too.
        return None
    sentences = _sentences(message)
    kinds = [_kind(sentence) for sentence in sentences]
    asked = " ".join(
        sentence for sentence, kind in zip(sentences, kinds)
        if kind == "asks")
    if asked:
        kinds = ["tells" if kind == "besides" else kind for kind in kinds]
    entries: list[list[str]] = []
    before: list[str] = []
    for sentence, kind in zip(sentences, kinds):
        if kind == "points" and (before or entries):
            if before:
                entries.append([*before, sentence])
            else:
                entries[-1].append(sentence)
        elif kind in ("remember", "besides"):
            # An explanation in front belongs to the first entry, unless the
            # message goes on with a request that may need it.
            entries.append([*(() if asked else before), sentence])
        elif kind == "tells" and entries:
            entries[-1].append(sentence)
        elif kind == "tells":
            before.append(sentence)
            continue
        elif kind:
            asked = asked or sentence
        before = []
    if not entries:
        return None
    return ToRemember(tuple(
        Entry(text, _WORDS.NAMES_PROJECT.search(_unquoted(text))
              is not None)
        for text in map(" ".join, entries)
    ), bool(asked))


def only_points(message: str) -> bool:
    """Tell whether a message asks to remember something it does not name.

    Parameters
    ----------
    message: str
        Message of the user.

    Returns
    -------
    bool
        True for "Remember that." and "Thanks! Please keep this in mind.",
        with nothing else in the message.

    """

    if len(message) > LONGEST_ENTRY:
        return False
    kinds = [(_kind(sentence), sentence) for sentence in _sentences(message)]
    return [kind for kind, _ in kinds if kind] == ["points"] and any(
        kind and _WORDS.KEEP.search(sentence.replace("\u2019", "'"))
        for kind, sentence in kinds)


def is_wish(entry: str) -> bool:
    """Tell whether an entry is about KíLín's answers.

    Parameters
    ----------
    entry: str
        Something that the user asked to remember.

    Returns
    -------
    bool
        True for a wish about the language, length, form or words of the
        answers. False for everything that the user has settled, and for a
        text in another language than English.

    """

    return _WORDS.ABOUT_ANSWERS.search(
        entry.replace("\u2019", "'")) is not None
