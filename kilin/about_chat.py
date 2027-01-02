"""Recognize questions about the conversation itself, by their wording.

"What have we discussed?", "Summarize this chat." and "What did we decide about
the laser?" ask for what was said, not for what the documents say. The saved
turns answer them without a model. This module tells which kind of question a
message is, whether it means this chat or the whole project, and which topics
it names. The wordings are those of the language in ``kilin.languages``.

A question needs one of these signs:

- "we", "I" or "you" with a verb of talking or deciding in the past ("did we
  choose", "what I asked you"), or "what do you remember about",
- a word for the talk itself with "our", "my", "your" or "this" ("our
  decision", "this chat"),
- a fixed wording as a whole message, such as "What is still open?".

Questions about texts, results and other people stay ordinary ones: "What did
the authors decide?", "What did we say in the introduction?", "What did we
measure?". So does a message that also asks for something else.

Key Features
------------
- No model is called, and nothing is read but the message.
- What is not recognized is answered as any other question.

Module Structure
----------------
- ``about_chat``

    Tell what a message asks about the conversation, or None.

- ``ChatQuestion``

    The kind of question, what it covers, and its topic.

- ``topic_words``

    The words of a text that name a topic.

Examples
--------
>>> from kilin.about_chat import about_chat
>>> about_chat("What did we decide about the laser?").topic
'laser'
>>> about_chat("What have we discussed in this project?").where
'project'
>>> about_chat("What does the paper say about the laser?") is None
True

"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final

from kilin.languages import MESSAGES

__all__ = [
    "COVERED", "DECIDED", "OPEN", "REMEMBERED", "SUMMARY", "TOPIC",
    "OTHER_CHATS", "PROJECT", "THIS_CHAT",
    "ChatQuestion", "about_chat", "topic_words",
]

_WORDS: Final = MESSAGES.about_chat

COVERED: Final[str] = "covered"
DECIDED: Final[str] = "decided"
OPEN: Final[str] = "open"
REMEMBERED: Final[str] = "remembered"
SUMMARY: Final[str] = "summary"
TOPIC: Final[str] = "topic"
# Which turns a question means.
THIS_CHAT: Final[str] = "chat"
OTHER_CHATS: Final[str] = "other_chats"
PROJECT: Final[str] = "project"

# A longer message is a text to work on, or a request with details.
_MOST_SENTENCES: Final[int] = 3
_MOST_CHARACTERS: Final[int] = 500

_QUOTED: Final[re.Pattern[str]] = re.compile(
    r"\"[^\"]*\"|\u201c[^\u201d]*\u201d|\u201e[^\u201c\u201d]*[\u201c\u201d]"
    r"|\u00ab[^\u00bb]*\u00bb"
    r"|(?<!\w)['\u2018][^'\u2019]*(?:\w['\u2019]\w[^'\u2019]*)*"
    r"['\u2019](?!\w)")
# A word of a topic. Names and numbers such as "load_constants", "20-fold",
# "Node.js", "C++", "2.5", "1,200" and "\u00b0C" are one.
_WORD: Final[re.Pattern[str]] = re.compile(
    r"\u00b0?[^\W_]+(?:(?:[-'.]|_+|(?<=\d),(?=\d))[^\W_]+)*(?:\+\+|#)?")
# Signs that belong to a word, as in "85%", "$5", "-80" and "pre-".
_SIGNS: Final[str] = r"[-\u2212#$%~+<>=\u00b0\u00b1\u20ac\u00a3\u2264\u2265]*"
_SENTENCE: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z\u00c0-\u00de0-9\"'\u201c(\[])")


@dataclass(frozen=True, slots=True)
class ChatQuestion:
    """What a message asks about the conversation.

    Attributes
    ----------
    kind: str
        ``topic`` for what was said about something; ``covered``, ``open``
        and ``summary`` for all that was discussed, what is not answered and
        a summary; ``decided`` for the decisions, and ``remembered`` for what
        KíLín was asked to remember.
    where: str
        ``chat`` for the chat in which it is asked, ``project`` if it names
        the project or several chats, and ``other_chats`` if it names those.
    topic: str
        Words that name the topic, for the kind ``topic``; otherwise empty.
    phrase: str
        The topic in the words of the question, such as "temperature of the
        samples".
    topics: tuple[str, ...]
        The same one by one, if the question names several topics, as in "the
        laser or the camera". Otherwise empty.
    formatted: bool
        Whether it wants a length or a form, such as "in two sentences".
    remembers: bool
        For the kinds ``topic`` and ``remembered``: whether it asks what KíLín
        remembers, and not only what was said or which rules it follows.

    """

    kind: str
    where: str = THIS_CHAT
    topic: str = ""
    phrase: str = ""
    topics: tuple[str, ...] = ()
    formatted: bool = False
    remembers: bool = False


def topic_words(text: str) -> list[str]:
    """Return the words of a question that say what it is about.

    Parameters
    ----------
    text: str
        Question, or a part of one.

    Returns
    -------
    list[str]
        Words in their order, without those that only frame the question.

    """

    text = _WORDS.FORMAT.sub(" ", text)
    text = _WORDS.IN_THE_TALK.sub(" ", text)
    text = _WORDS.AS_WELL.sub(" ", _WORDS.SHORT_FORM.sub("", text))
    return [
        word for word in _WORD.findall(text)
        if word.lower() not in _WORDS.FRAME
        and (len(word) > 1 or word.isdigit() or word.isupper())
    ]


def _place(word: str, text: str, begin: int) -> re.Match[str] | None:
    """Find a word of the topic in the question.

    Parameters
    ----------
    word: str
        One of the topic words.
    text: str
        Question.
    begin: int
        Where to begin, behind the word before.

    Returns
    -------
    re.Match[str] | None
        Its place with its signs, and with the single letter of "A/B" or
        "km/h". None if the question has it in another form.

    """

    return re.compile(
        rf"(?<!\w)(?:[^\W_]/)?{_SIGNS}{re.escape(word)}(?!\w)"
        rf"(?:/[a-z](?!\w))?{_SIGNS}").search(text, begin)


def _phrase(text: str, words: list[str]) -> str:
    """Name a topic as the question does.

    Parameters
    ----------
    text: str
        Question.
    words: list[str]
        Its topic words, in their order.

    Returns
    -------
    str
        The part of the question from the first to the last word. Parts with
        other words between them are separated by commas.

    """

    parts: list[str] = []
    begin = end = 0
    for word in words:
        found = _place(word, text, end)
        if found is None:
            return " ".join(words)
        if parts and _WORDS.BETWEEN.fullmatch(text, end, found.start()):
            parts.pop()
        else:
            begin = found.start()
        end = found.end()
        parts.append(text[begin:end])
    return ", ".join(parts)


def _topics(text: str, words: list[str]) -> tuple[str, ...]:
    """Divide what a question is about into its topics.

    Parameters
    ----------
    text: str
        Question.
    words: list[str]
        Its topic words, in their order.

    Returns
    -------
    tuple[str, ...]
        Each topic as the question names it, divided at "and", "or" and
        commas. Empty for a single one.

    """

    # "The laser in this chat, or the camera": where it was said is no topic.
    text = _WORDS.IN_THE_TALK.sub(" ", text)
    topics: list[list[str]] = []
    end = 0
    for word in words:
        found = _place(word, text, end)
        if found is None:
            return ()
        if not topics or _WORDS.DIVIDES.match(text, end):
            topics.append([])
        topics[-1].append(word)
        end = found.end()
    if len(topics) == 1:
        return ()
    return tuple(_phrase(text, topic) for topic in topics)


def _sentences(message: str) -> list[str]:
    """Split a message into sentences.

    Parameters
    ----------
    message: str
        Message of the user.

    Returns
    -------
    list[str]
        Sentences on one line each.

    """

    text = re.sub(r"\s+", " ", message.replace("\u2019", "'")).strip()
    return [part.strip() for part in _SENTENCE.split(text) if part.strip()]


def _not_answered(text: str) -> bool:
    """Tell whether a question without a topic asks for what is still open.

    Parameters
    ----------
    text: str
        Question without its beginning and end.

    Returns
    -------
    bool
        True for wordings such as "Which questions could you not answer?".

    """

    return any(pattern.search(text) for pattern in _WORDS.NOT_SETTLED)


def _without_verb(text: str, in_chat: bool) -> str | None:
    """Name the kind of a question that has no verb of talking or deciding.

    Parameters
    ----------
    text: str
        Question without a topic.
    in_chat: bool
        Whether it names the chat.

    Returns
    -------
    str | None
        Kind, or None for an ordinary question.

    """

    if _WORDS.STILL_TO_DO.search(text):
        return OPEN
    if in_chat and _WORDS.NAMES_THE_TALK.search(text):
        if _WORDS.IS_OPEN.search(text):
            return OPEN
        return DECIDED if _WORDS.DECISIONS.search(text) else COVERED
    if _WORDS.OUR_QUESTIONS.search(text) and _WORDS.NOT_ANSWERED.search(text):
        return OPEN
    return None


def _without_topic(
    text: str, verb: str, noun: str, named: bool,
) -> str | None:
    """Name the kind of a question about the talk that names no topic.

    Parameters
    ----------
    text: str
        Question about something said or decided.
    verb: str
        Its verb of talking or deciding, or empty.
    noun: str
        Its word for the talk or a decision, or empty.
    named: bool
        Whether it names the chat or other chats.

    Returns
    -------
    str | None
        Kind, or None if it is about the last answer only, as in "What did
        you say?".

    """

    if _WORDS.NOT_DONE.search(text) or _WORDS.STILL_TO_DO.search(text):
        return OPEN
    if _WORDS.CHOICES.search(text) or (
            _WORDS.DECIDES.fullmatch(verb)
            and not _WORDS.DISCUSSES.search(text)):
        return DECIDED
    if not verb and not _WORDS.TALK_NOUN.match(noun):
        return None
    if (_WORDS.SAYS.match(verb) and not named
            and not _WORDS.ASKS_FOR_ALL.search(text)
            and _WORDS.BY_YOU.search(text)):
        return None
    return COVERED


def _asked(text: str) -> tuple[str, list[str]] | None:
    """Tell what one sentence asks about the conversation.

    Parameters
    ----------
    text: str
        Question or request without its beginning, end and quoted words.

    Returns
    -------
    tuple[str, list[str]] | None
        Kind and topic words, or None for an ordinary question.

    """

    words = topic_words(text)
    if (
        _WORDS.REMEMBER.search(text) and _WORDS.REMEMBER_WHAT.search(text)
        and all(_WORDS.REMEMBER_WHAT.match(word) for word in words)
        and not _WORDS.DO_YOU_REMEMBER.search(text)
    ):
        return REMEMBERED, []
    if words and _WORDS.RECALLS.search(text):
        return TOPIC, words
    if not words and _not_answered(text):
        return OPEN, []
    past = next(filter(None, (
        item.search(text) for item in _WORDS.PAST)), None)
    noun = _WORDS.NOUN.search(text)
    in_chat = _WORDS.NAMES_CHAT.search(text) is not None
    in_others = _WORDS.NAMES_OTHERS.search(text) is not None
    if _WORDS.SUMMARY.search(text) and (in_chat or in_others or past or noun):
        if words and (_WORDS.IDEAS_ABOUT.search(text) or not in_chat):
            return TOPIC, words
        return SUMMARY, []
    if not words and _WORDS.DONE.search(text) and (
            in_chat or _WORDS.NAMES_PROJECT.search(text)
            or _WORDS.UNTIL_NOW.search(text)):
        return COVERED, []
    if _WORDS.STOPPED.search(text):
        return COVERED, []
    if not past and not noun:
        kind = None if words else _without_verb(text, in_chat)
        return None if kind is None else (kind, [])
    if not past and (not _WORDS.ASKS_FOR_NOUN.match(text)
                     or _WORDS.ASKS_FOR_ADVICE.match(text)):
        return None
    if words:
        return TOPIC, words
    kind = _without_topic(
        text, past["v"] if past else "",
        (noun["n"] or noun["n2"]) if noun else "", in_chat or in_others)
    return None if kind is None else (kind, [])


def about_chat(message: str) -> ChatQuestion | None:
    """Tell what a message asks about the conversation.

    Parameters
    ----------
    message: str
        Message of the user.

    Returns
    -------
    ChatQuestion | None
        First question of the message about the conversation. None for every
        other message, for a long one or one of more than three sentences,
        and for one that also asks for something else.

    Notes
    -----
    A recognized wording is not a proof that something was said. Whoever
    answers looks into the saved turns.

    """

    if len(message) > _MOST_CHARACTERS:
        return None
    parts = _sentences(message)
    if len(parts) > _MOST_SENTENCES:
        return None
    first: ChatQuestion | None = None
    formatted = any(_WORDS.FORMAT.search(part) for part in parts)
    for part in parts:
        whole = _WORDS.LEAD.sub("", part).rstrip("?!. ").strip()
        whole = _WORDS.WHETHER.sub(
            _WORDS.DID_WE, _WORDS.POLITE_END.sub("", whole))
        text = _QUOTED.sub('""', whole)
        asks = (part.rstrip("\"' ").endswith("?")
                or _WORDS.QUESTION.match(text) is not None)
        found = next(((kind, []) for kind, pattern in _WORDS.FIXED.items()
                      if pattern.match(text)), None)
        if (
            found is None and (asks or _WORDS.REQUEST.match(text))
            and not _WORDS.TEXT.search(text)
            and (not _WORDS.WRITES.match(text) or _WORDS.SUMMARY.search(text)
                 or _WORDS.LISTS_THE_TALK.search(text))
        ):
            found = _asked(text)
        if found is not None and text != whole:
            # What did we say about "drift"?
            words = topic_words(whole)
            found = (TOPIC, words) if words and found[0] in (
                TOPIC, COVERED, DECIDED, REMEMBERED) else None
        if found is None:
            if asks or _WORDS.ANOTHER_REQUEST.match(text):
                return None
        elif first is None:
            kind, words = found
            where = (OTHER_CHATS if _WORDS.ELSEWHERE.search(text) else
                     PROJECT if _WORDS.NAMES_PROJECT.search(text) else
                     THIS_CHAT)
            first = ChatQuestion(
                kind, where=where, topic=" ".join(words),
                phrase=_phrase(whole, words), topics=_topics(whole, words),
                formatted=formatted,
                remembers=kind in (TOPIC, REMEMBERED)
                and _WORDS.REMEMBERS.search(part) is not None)
    return first
