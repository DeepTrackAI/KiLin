"""Choose the earlier turns that concern a topic, without a model.

"What did we decide about the exposure?" is answered with the turns in which
the exposure came up. They are found by the words of the topic, by the
relations that the routing saved, and by the values that the user went on with.

Key Features
------------
- The user's own words count most, then KíLín's answers.
- A statement that goes on with such a turn belongs to it ("Then five."), and
  so does a later message with a value from its answer ("With 25 ms, how many
  frames do we get?").
- If this chat does not mention the topic, the other chats of the project are
  searched too.

Module Structure
----------------
- ``choose_turns``

    The turns of a chat or a project that concern a topic.

- ``is_about``

    Whether a text concerns a topic.

- ``answer_of``

    What KíLín answered, in full if it is short.

- ``passage_about``

    A long message shortened to its beginning and the part about the topic.

- ``says``

    Whether the words of a question stand in a turn.

- ``SavedTurn``, ``SavedChat``

    What the choice needs to know of a turn and of a chat.

Examples
--------
>>> from kilin.topic_turns import SavedChat, SavedTurn, choose_turns
>>> chat = SavedChat("", "Plan", (
...     SavedTurn(1, "a", "Which laser?", "The 532 nm laser."),
...     SavedTurn(2, "b", "How many samples?", "Twelve.")))
>>> [turn.number for _, turn in choose_turns(chat, list, "laser")]
[1]

"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from functools import cached_property
import re
from typing import Final

from kilin.about_chat import OTHER_CHATS, THIS_CHAT
from kilin.languages import MESSAGES

__all__ = [
    "SavedChat", "SavedTurn", "answer_of", "choose_turns", "is_about",
    "passage_about", "says",
]

_WORDS: Final = MESSAGES.chats

# Turns that one answer quotes, and characters of a message or an answer in
# it.
_MOST: Final[int] = 6
_LONGEST: Final[int] = 600
# Markdown that cannot stand below a quote: another quote, a title, a table and
# a block of code.
_BLOCK: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:>|#{1,6}\s|\||```|~~~)", re.M)
# A turn whose user names at least half of the topic's words.
_STRONG: Final[float] = 1.5
_GOES_ON: Final[float] = 1.4
_SAME_VALUE: Final[float] = 1.3
# "C++" and "C#" are names, and the "C" of "20 \u00b0C" is none.
_WORD: Final[re.Pattern[str]] = re.compile(
    r"(?<!\u00b0)[^\W_]+(?:[-.,][^\W_]+)*(?:\+\+|#)?")
_SENTENCE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+|\n+")
_VALUE: Final[re.Pattern[str]] = re.compile(
    r"\d+(?:[.,]\d+)?\s?(?:nm|\u00b5m|um|mm|cm|m|ms|s|min|h|mw|w|hz|khz|kb"
    r"|mb|gb|ml|l|mg|g|kg|\u00b0\s?c|k|%|x|\u00d7)(?![\w])", re.I)


@dataclass(frozen=True)
class SavedTurn:
    """One saved question with its answer.

    Attributes
    ----------
    number: int
        One-based position in its chat.
    turn_uuid: str
        Identity of the turn, which a branch keeps.
    question: str
        The user's message.
    answer: str
        KíLín's answer, without the numbers of its citations.
    result: str
        Sentence that was saved with the answer. Empty if it only repeats the
        question.
    complete: bool
        Whether the answer is complete.
    related: tuple[int, ...]
        Positions of the earlier turns that the routing related it to.
    timestamp: str
        UTC time at which it was saved.
    told: bool
        Whether the message tells something and asks for nothing.

    """

    number: int
    turn_uuid: str
    question: str
    answer: str = ""
    result: str = ""
    complete: bool = True
    related: tuple[int, ...] = ()
    timestamp: str = ""
    told: bool = False

    @cached_property
    def asked(self) -> frozenset[str]:
        """Collect the words of the message, once for all topics.

        Returns
        -------
        frozenset[str]
            The words in all their forms.

        """

        return _words(self.question)

    @cached_property
    def answered(self) -> frozenset[str]:
        """Collect the words of the answer, once for all topics.

        Returns
        -------
        frozenset[str]
            The words in all their forms. None of an incomplete answer.

        """

        return (_words(self.answer) | _words(self.result)
                if self.complete else frozenset())


@dataclass(frozen=True, slots=True)
class SavedChat:
    """One chat with the turns that can be quoted.

    Attributes
    ----------
    conversation_id: str
        Identity of the chat; empty for one that is not saved yet.
    name: str
        Its name.
    turns: tuple[SavedTurn, ...]
        Turns that can be quoted, in their order.
    left_out: tuple[str, ...]
        What else was said: messages and answers of the others, such as those
        that the user rejected, and incomplete answers.

    """

    conversation_id: str
    name: str
    turns: tuple[SavedTurn, ...] = ()
    left_out: tuple[str, ...] = ()


def _without_e(word: str) -> str:
    """Take the last "e" from a word if nothing else can be meant then.

    Parameters
    ----------
    word: str
        Word in small letters.

    Returns
    -------
    str
        "measur" for "measure", as in "measuring", and "box" for "boxe",
        which is left of "boxes". A short word such as "note" or "time" stays
        as it is, because "not" and "Tim" are others.

    """

    return word[:-1] if word.endswith("e") and (
        len(word) > 5 or len(word) > 3
        and word.endswith(("se", "xe", "oe", "che", "she"))) else word


def _stem(word: str) -> str:
    """Take the plural ending from a word.

    Parameters
    ----------
    word: str
        Word in any case.

    Returns
    -------
    str
        The same text for one and for several, as for "frame" and "frames".
        It need not be a word.

    """

    if len(word) > 2 and word.endswith("s") and word[:-1].isupper():
        # "GPUs". A "bus" is one thing, and "Cs" is an element.
        return word[:-1].lower()
    word = word.lower()
    if word.endswith(("ies", "ie")):
        # "studies", "movies" and "movie".
        return word[:word.rindex("i")] + "y"
    if (word.endswith("s") and len(word) > 3 and word not in _WORDS.ONE_WITH_S
            and not word.endswith(("ss", "us", "is"))):
        word = word[:-1]
    return _without_e(word)


def _forms(stem: str) -> tuple[str, ...]:
    """Return a word as it is and without the ending of another form.

    Parameters
    ----------
    stem: str
        Word without its plural ending.

    Returns
    -------
    tuple[str, ...]
        The word, and what is left without "ing", "ed" and the like, such as
        "heat" for "heating" and "code" for "coding". Two words with a common
        form are the same.

    """

    forms = [stem]
    if stem not in _WORDS.OWN_WORDS:
        for ending, left in _WORDS.ENDINGS.items():
            base = stem.removesuffix(ending)
            if left <= len(base) < len(stem):
                forms.append(base[:-1] + "y" if base.endswith("i")
                             else _without_e(base))
                if len(base) < 5:
                    forms.append(base + "e")
                if base[-1] == base[-2]:
                    # "cutting" and "cut", but also "calling" and "call".
                    forms.append(base[:-1])
    return tuple(forms)


def _words(text: str) -> frozenset[str]:
    """Collect the words of a text.

    Parameters
    ----------
    text: str
        Message or answer.

    Returns
    -------
    frozenset[str]
        Words without plural endings, in all their forms. Single small
        letters are left out.

    """

    stems = {_stem(word) for word in _WORD.findall(text)
             if len(word) > 1 or word.isdigit() or word.isupper()}
    return frozenset(form for stem in stems for form in _forms(stem))


def _topic_stems(topic: str) -> tuple[str, ...]:
    """Prepare the words of a topic for the search.

    Parameters
    ----------
    topic: str
        Words that name it, as ``about_chat`` returns them.

    Returns
    -------
    tuple[str, ...]
        Words without plural endings; without units and small words, and then
        without single digits, unless nothing else is left.

    """

    stems = tuple(_stem(word) for word in _WORD.findall(topic))
    stems = tuple(
        stem for stem in stems if not _WORDS.SMALL.fullmatch(stem)) or stems
    return tuple(
        stem for stem in stems if len(stem) > 1 or not stem.isdigit()) or stems


def _is_named(stem: str, words: Collection[str]) -> bool:
    """Tell whether a text has a word of a topic.

    Parameters
    ----------
    stem: str
        Word of the topic.
    words: Collection[str]
        Words of the text.

    Returns
    -------
    bool
        True for the word itself and for another form of it, as in "heating"
        and "heat". A longer one also counts with any other ending, as in
        "bleach" and "bleachers".

    """

    begin = stem[:max(5, len(stem) - 2)]
    return any(form in words for form in _forms(stem)) or (
        len(stem.removesuffix("e")) >= 4
        and any(word.startswith(begin) for word in words))


def _cut(text: str) -> str:
    """Cut the last word, which may be incomplete, from a part of a text.

    Parameters
    ----------
    text: str
        Part of a longer text.

    Returns
    -------
    str
        Complete words.

    """

    return text.rsplit(None, 1)[0].rstrip(" ,;:")


def _values(text: str) -> frozenset[str]:
    """Collect the numbers with a unit in a text.

    Parameters
    ----------
    text: str
        Message or answer.

    Returns
    -------
    frozenset[str]
        Values without spaces, such as ``532nm``.

    """

    return frozenset(
        value.replace(" ", "").lower() for value in _VALUE.findall(text))


def _share(stems: Sequence[str], words: frozenset[str]) -> float:
    """Measure how many words of a topic a text has.

    Parameters
    ----------
    stems: Sequence[str]
        Words of the topic.
    words: frozenset[str]
        Words of the text.

    Returns
    -------
    float
        Share from 0 to 1.

    """

    return sum(_is_named(stem, words) for stem in stems) / len(stems)


def _enough(stems: Sequence[str]) -> float:
    """Tell how many words of a topic a text must have.

    Parameters
    ----------
    stems: Sequence[str]
        Words of the topic.

    Returns
    -------
    float
        Share from 0 to 1.

    """

    return 0.34 if len(stems) >= 3 else 0.5


def _about(text: str, stems: Sequence[str]) -> str:
    """Take the sentences of an answer that name a topic.

    Parameters
    ----------
    text: str
        Answer to a question about the topic.
    stems: Sequence[str]
        Words of the topic.

    Returns
    -------
    str
        These sentences, or the whole answer if none of them names it, as in
        "At most 25 ms."

    """

    return " ".join(
        sentence for sentence in _SENTENCE.split(text)
        if _share(stems, _words(sentence)) >= _enough(stems)) or text


def _score(turn: SavedTurn, stems: Sequence[str]) -> float:
    """Tell how much a turn is about a topic.

    Parameters
    ----------
    turn: SavedTurn
        Turn of the chat.
    stems: Sequence[str]
        Words of the topic.

    Returns
    -------
    float
        Three times the share of the topic's words in the user's message plus
        the share in KíLín's answer, if it is complete. Zero if both have too
        few of them.

    """

    asked = _share(stems, turn.asked)
    answered = _share(stems, turn.answered)
    return (3 * asked + answered
            if max(asked, answered) >= _enough(stems) else 0.0)


def _names_all(turn: SavedTurn, stems: Sequence[str]) -> bool:
    """Tell whether a turn has every word of a topic.

    Parameters
    ----------
    turn: SavedTurn
        Turn of a chat.
    stems: Sequence[str]
        Words of the topic.

    Returns
    -------
    bool
        True if the user's message or KíLín's complete answer has them all.

    """

    return 1 in (_share(stems, turn.asked), _share(stems, turn.answered))


def _points(
    turns: Sequence[SavedTurn], stems: Sequence[str], *, every: bool,
) -> dict[int, float]:
    """Rate the turns of a chat that concern a topic.

    Parameters
    ----------
    turns: Sequence[SavedTurn]
        Turns that can be quoted, in their order.
    stems: Sequence[str]
        Words of the topic.
    every: bool
        Whether a question or its answer must have all of these words. For
        what the user only told, enough of them always count, as it can change
        a decision.

    Returns
    -------
    dict[int, float]
        Rating by position, higher for the user's own words. Turns that do
        not concern the topic are missing.

    """

    points = {turn.number: score for turn in turns
              if (score := _score(turn, stems)) > 0
              and (not every or turn.told or _names_all(turn, stems))}
    strong = {number for number, score in points.items() if score >= _STRONG}
    first = min(strong, default=None)
    values = frozenset().union(*(
        _values(_about(turn.answer, stems))
        for turn in turns if turn.number in strong))
    for turn in turns:
        if turn.number in points:
            continue
        if (strong.intersection(turn.related)
                and not turn.question.rstrip().endswith("?")):
            points[turn.number] = _GOES_ON
        elif (first is not None and turn.number > first
                and values & _values(turn.question)):
            points[turn.number] = _SAME_VALUE
    return points


def _best(
    chats: Sequence[SavedChat], topic: str,
    elsewhere: frozenset[str] = frozenset(),
) -> tuple[tuple[SavedChat, SavedTurn], ...]:
    """Choose the best turns of some chats.

    Parameters
    ----------
    chats: Sequence[SavedChat]
        Chats to search.
    topic: str
        Words that name the topic.
    elsewhere: frozenset[str], optional
        Turns that belong to a chat that is not among them. Defaults to none.

    Returns
    -------
    tuple[tuple[SavedChat, SavedTurn], ...]
        Six turns at most with their chats, oldest first. A turn that
        several chats share belongs to the first one.

    Notes
    -----
    If a turn has all words of the topic, a question with only some of them is
    about something else, such as the test of a pump for the topic "paint
    tests".

    """

    stems = _topic_stems(topic)
    if not stems:
        return ()
    every = any(
        _names_all(turn, stems) for chat in chats for turn in chat.turns
        if turn.turn_uuid not in elsewhere)
    found: dict[str, tuple[float, SavedChat, SavedTurn]] = {}
    for chat in chats:
        points = _points(chat.turns, stems, every=every)
        for turn in chat.turns:
            if turn.number in points and turn.turn_uuid not in elsewhere:
                found.setdefault(
                    turn.turn_uuid, (points[turn.number], chat, turn))
    best = sorted(
        found.values(), reverse=True,
        key=lambda item: (item[0], item[2].timestamp, item[2].number))[:_MOST]
    return tuple((chat, turn) for _, chat, turn in sorted(
        best, key=lambda item: (item[2].timestamp, item[2].number)))


def _mentions(chat: SavedChat, topic: str) -> bool:
    """Tell whether the user has mentioned a topic in a chat.

    Parameters
    ----------
    chat: SavedChat
        Chat with the turns that can be quoted.
    topic: str
        Words that name the topic.

    Returns
    -------
    bool
        True if a message of the user has at least half of these words.

    """

    stems = _topic_stems(topic)
    return bool(stems) and any(
        _score(turn, stems) >= _STRONG for turn in chat.turns)


def choose_turns(
    chat: SavedChat, others: Callable[[], Sequence[SavedChat]],
    topic: str, *, where: str = THIS_CHAT,
) -> tuple[tuple[SavedChat, SavedTurn], ...]:
    """Choose the turns that concern a topic.

    Parameters
    ----------
    chat: SavedChat
        The chat in which the question is asked.
    others: Callable[[], Sequence[SavedChat]]
        Reads the other chats of the project, oldest first. It is called only
        if they are needed.
    topic: str
        Words that name the topic, as ``about_chat`` returns them.
    where: str, optional
        ``chat`` searches the others only if the user has not mentioned the
        topic in this one; ``project`` searches them all, and
        ``other_chats`` the others. Defaults to ``chat``.

    Returns
    -------
    tuple[tuple[SavedChat, SavedTurn], ...]
        The best ones, six at most, with their chats, oldest first, each
        shared turn once. Empty if the topic does not come up.

    Notes
    -----
    Chats in which the user mentions the topic go before those in which only
    KíLín does.

    """

    if where == THIS_CHAT and _mentions(chat, topic):
        return _best((chat,), topic)
    there = tuple(others())
    shared: frozenset[str] = frozenset()
    if where == THIS_CHAT:
        shared = frozenset(turn.turn_uuid for turn in chat.turns)
        tries = ((there, True), ((chat,), False), (there, False))
    else:
        chats = there if where == OTHER_CHATS else (chat, *there)
        tries = ((chats, True), (chats, False))
    for chats, by_user in tries:
        found = _best(
            [item for item in chats if not by_user or _mentions(item, topic)],
            topic, shared if chats is there else frozenset())
        if found:
            return found
    return ()


def is_about(text: str, topic: str) -> bool:
    """Tell whether a text concerns a topic.

    Parameters
    ----------
    text: str
        Something that the user said.
    topic: str
        Words that name the topic, as ``about_chat`` returns them.

    Returns
    -------
    bool
        True if the text has enough words of the topic.

    """

    stems = _topic_stems(topic)
    return bool(stems) and _share(stems, _words(text)) >= _enough(stems)


def says(turn: SavedTurn, phrase: str) -> bool:
    """Tell whether words stand in a turn as a question has them.

    Parameters
    ----------
    turn: SavedTurn
        Turn of a chat.
    phrase: str
        Words of the question, such as "black and white paint".

    Returns
    -------
    bool
        True if the message or its answer has them in this order, in any
        case.

    """

    words = r"\s+".join(map(re.escape, phrase.split()))
    return re.search(
        rf"(?<!\w){words}", f"{turn.question}\n{turn.answer}", re.I
    ) is not None


def answer_of(turn: SavedTurn) -> str:
    """Return what KíLín answered, for the line below a quoted message.

    Parameters
    ----------
    turn: SavedTurn
        Turn with a complete answer.

    Returns
    -------
    str
        The answer, up to 600 characters. For a longer one, and for one with
        a table, a title or the like, the sentence that was saved with it.
        That is also all there is below something that the user told. Empty
        without such a sentence.

    """

    if turn.told or not turn.result:
        return turn.result
    return (turn.answer if len(turn.answer) <= _LONGEST
            and not _BLOCK.search(turn.answer) else turn.result)


def passage_about(text: str, topic: str) -> str:
    """Shorten a long message without losing what it says about a topic.

    Parameters
    ----------
    text: str
        Message of the user.
    topic: str
        Words that name the topic.

    Returns
    -------
    str
        The message, up to 600 characters; or its beginning, followed by the
        part that names the topic if the beginning does not. An ellipsis
        marks what is missing.

    """

    text = text.strip()
    if len(text) <= _LONGEST:
        return text
    stems = _topic_stems(topic)
    named = next((
        word.start() for word in _WORD.finditer(text)
        if any(_is_named(stem, _forms(_stem(word[0]))) for stem in stems)
    ), 0)
    if named < _LONGEST * 0.9:
        return _cut(text[:_LONGEST]) + " \u2026"
    half = _LONGEST // 2
    space = text.find(" ", max(half, named - half // 2), named)
    start = named if space < 0 else space + 1
    part = text[start:start + half]
    end = "" if start + half >= len(text) else " \u2026"
    return (f"{_cut(text[:half])} \u2026 "
            f"{_cut(part) if end else part}{end}")
