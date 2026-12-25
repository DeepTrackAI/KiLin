"""Remove source numbers behind what the user has settled.

An answer uses what the user asked KíLín to remember, and models like to give
it the number of a document: "You decided on twelve sites [1]." The number is
wrong if the document names ten. No model is asked, and all other words of
the answer stay as they are.

Key Features
------------
- Compare a cited statement with its passage and with the user's words: by
  its numbers and what they stand for, or by its words if it has none.
- Keep the citation of what a document says as well, and of what it says
  instead: "..., while the plan has ten [1]."
- Remove words that lead to a removed citation, such as "as noted in".
- Keep a citation that its sentence needs: "[7] states that ...".

Module Structure
----------------
- ``remove_settled_citations``

    The answer without citations for what comes from the user.

Notes
-----
In doubt a citation stays. A passage that has all words of the user's
statement, but says something else with them, is not recognized.

Examples
--------
>>> from pathlib import Path
>>> from types import SimpleNamespace
>>> from kilin._settled_citations import remove_settled_citations
>>> plan = SimpleNamespace(
...     citation=1, path=Path("plan.md"), symbol=None, section=None,
...     text="Ten sites are planned.")
>>> remove_settled_citations(
...     "You decided on twelve sites [1]. The plan has ten [1].", [plan],
...     ["We decided to survey twelve sites."])
('You decided on twelve sites. The plan has ten [1].', 1)

"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Sequence, Set
import re
from typing import Final, NamedTuple

from kilin._citation_matching import (
    _Passage, _SENTENCE_END, statement_terms,
)
from kilin._citation_text import _citation_spans
from kilin.languages import MESSAGES

__all__ = ["remove_settled_citations"]

_NUMBERS: Final = MESSAGES.number_words

# Words of the user that tell how something is remembered, not what, in the
# form of ``statement_terms``.
_REMEMBERED: Final[frozenset[str]] = frozenset((
    "agre", "alway", "chat", "decid", "follow", "forward", "future",
    "going", "keep", "later", "mind", "never", "note", "project", "remember",
    "settl", "today",
))
# The statement itself names the user: "as you told me", "the user decided".
_USER: Final[re.Pattern[str]] = re.compile(r"\b(?:user|you|your)\b", re.I)
# Where the part of a sentence begins that a citation behind it supports:
# "You decided on twelve sites, while the plan names ten [1]."
_CONTRAST: Final[re.Pattern[str]] = re.compile(
    r",?\s+(?=(?:while|whereas|but|although|though|however|instead of"
    r"|rather than|unlike|contrary to|in contrast to|(?:which |that )?"
    r"(?:contradict|overrid|overrul|replac|supersed)(?:es?|s|ing|e the)"
    r"|which (?:says?|specif(?:y|ies)|states?))\b)|;\s+", re.I)
# Between citations that stand together: "[1], [2], and [3]". The first and
# the last one of a range name others, too.
_BETWEEN: Final[re.Pattern[str]] = re.compile(
    r",?[ \t]*(?:and|or|to|&|[-\u2013\u2014])|[ ,;\t]*", re.I)
_RANGE: Final[re.Pattern[str]] = re.compile(
    r"\][ \t]*(?:to\b|[-\u2013\u2014])[ \t]*\[", re.I)
# A citation can be what its sentence is about: "[7] states that ...", "[7]
# is about ...". What it supports comes behind it.
_TELLS: Final[re.Pattern[str]] = re.compile(
    r"[*_]*[ \t]+(?:(?:also|only|specifically)[ \t]+)?(?:confirm|contain"
    r"|define|describe|explain|give|indicate|list|mention|name|note|outline"
    r"|provide|refer|reference|report|require|say|show|specif(?:ie|y)|state"
    r"|suggest)s?\b", re.I)
_IS: Final[re.Pattern[str]] = re.compile(
    r"[*_]*[ \t]+(?:also|are|can|did|do|does|had|has|have|is|may|was|were)\b",
    re.I)
# Words that go with a removed citation: "..., as noted in evidence [7].",
# "... according to [7].", '"..." is supported by [7].'
_GOES_ALONG: Final[re.Pattern[str]] = re.compile(
    r"(?:,?[ \t]+as(?:[ \t]+(?:[a-z]+ly[ \t]+)?[a-z]+(?:ed|en|wn))?"
    r"[ \t]+(?:in|by|on)"
    r"|,?[ \t]+(?:according to|as per|per|see)"
    r"|(?<=[\"\u201d])[ \t]+(?:is|are|was|were)(?:[ \t]+[a-z]+){0,2}"
    r"[ \t]+(?:by|from|in|on))"
    r"(?:[ \t]+(?:the[ \t]+)?(?:citations?|documents?|evidence|passages?"
    r"|sources?))?[ \t]*$", re.I)
# Words that lead to a citation, too, but belong to what stands before them.
# Without the citation the sentence would be broken.
_LEADS_TO: Final[re.Pattern[str]] = re.compile(
    r"(?<![^\s(])(?:about|and|are|as|at|be|between|but|by|from|in|into|is"
    r"|like|of|on|or|per|than|that|the|through|to|under|via|was|were|whereas"
    r"|while|with)[ \t]*$", re.I)
# What a removed citation leaves in brackets: "(see )", "(evidence , as you
# decided)".
_SOURCE: Final[str] = (
    r"(?:see|cf\.?|evidence|citations?|sources?|passages?"
    r"|ref(?:erence)?s?\.?)")
_EMPTY: Final[re.Pattern[str]] = re.compile(
    rf"[ \t]*\({_SOURCE}?[\s,;:]*\)", re.I)
_EMPTY_BEGIN: Final[re.Pattern[str]] = re.compile(
    rf"\({_SOURCE}?[ \t]*[,;:][ \t]*(?=\w)", re.I)

# Characters in front of a citation in which these are looked for.
_NEAR: Final[int] = 200
# The beginning of a sentence or of a part of it, or of a line.
_BEGINS: Final[re.Pattern[str]] = re.compile(
    r"(?:^|[.!?:;,(\n]|(?:^|\s)[-*\u2022])[ \t*_]*$")
_BEGINS_LINE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|\n)[ \t]*(?:(?:[-*\u2022]|\d+[.)])[ \t]+)?[*_(\"]*$")
_GOES_ON: Final[re.Pattern[str]] = re.compile(r"[^\w\n]*\w")
_ENDS: Final[re.Pattern[str]] = re.compile(
    r"[ \t*_\"'\u201d)]*(?:[.,;:!?\n]|$)")
# Marks around a citation: "**[7]**".
_MARKS: Final[re.Pattern[str]] = re.compile(r"[*_]+$")
# Where a sentence of a passage ends, and its words and numbers.
_ENDS_SENTENCE: Final[re.Pattern[str]] = re.compile(
    r"[.;:!?](?!\d)|\n{2,}")
_WORDS: Final[re.Pattern[str]] = re.compile(
    rf"{_NUMBERS.WORD.pattern}|[^\W_]+(?:[.,]\d+)*", re.I)

# "5" and "night" for "five clear nights": a number, and a word near it.
_Pairs = frozenset[tuple[str, str]]


class _Said(NamedTuple):
    """What a text says, in the form in which it is compared.

    Attributes
    ----------
    terms: frozenset[str]
        Its distinctive words and its numbers.
    sentences: frozenset[tuple[str, str]]
        Its numbers, each with every other term of its sentence.
    around: frozenset[tuple[str, str]]
        Its numbers, each with the three terms on either side: "0.5" and
        "ratio" for "the ratio is 0.50".
    counted: frozenset[tuple[str, str]]
        Its numbers, each with the next term, mostly what it counts.

    """

    terms: frozenset[str]
    sentences: _Pairs
    around: _Pairs
    counted: _Pairs


def _said(text: str) -> _Said:
    """Return what a text says, for a comparison.

    Parameters
    ----------
    text: str
        Part of an answer, words of the user, or a passage.

    Returns
    -------
    _Said
        Its terms, and what its numbers stand for.

    """

    sentences, around, counted = set(), set(), set()
    for sentence in _ENDS_SENTENCE.split(text):
        words = [terms for match in _WORDS.finditer(sentence)
                 if (terms := statement_terms(match[0]))]
        for place, word in enumerate(words):
            for number in _numbers(word):
                for pairs, near in (
                    (sentences, words),
                    (around, words[max(place - 3, 0):place + 4]),
                    (counted, words[place + 1:place + 2]),
                ):
                    pairs.update((number, term) for terms in near
                                 for term in terms if term != number)
    return _Said(statement_terms(text), frozenset(sentences),
                 frozenset(around), frozenset(counted))


def _of(number: str, pairs: Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
    """Return the pairs of one number.

    Parameters
    ----------
    number: str
        A number in digits.
    pairs: Iterable[tuple[str, str]]
        Numbers, each with a term near it.

    Returns
    -------
    set[tuple[str, str]]
        Those of this number.

    """

    return {pair for pair in pairs if pair[0] == number}


def _numbers(terms: Iterable[str]) -> set[str]:
    """Return the numbers among some terms.

    Parameters
    ----------
    terms: Iterable[str]
        Words, and numbers in digits.

    Returns
    -------
    set[str]
        The numbers.

    """

    return {term for term in terms if term[0].isdigit()}


def _by_chance(number: str, statement: _Said, entry: _Said) -> bool:
    """Tell whether a statement and the user's words share a number by chance.

    Parameters
    ----------
    number: str
        A number of both.
    statement: _Said
        Part of an answer in front of a citation.
    entry: _Said
        What the user has settled.

    Returns
    -------
    bool
        True if it stands for something else here than there, such as 6 in
        "wind above 6 m/s" and in "six of each kind". If it has no word near
        it, any word that both have in common is enough.

    """

    here, there = _of(number, statement.around), _of(number, entry.around)
    if here and there:
        return not here & there
    common = statement.terms & entry.terms
    return len(_numbers(common)) == len(common)


def _holds(passage: _Said | None, statement: _Said) -> bool:
    """Tell whether a passage says what stands in front of a contrast.

    "The tests are in Hall 2, but you decided on Hall 5 [7]." has a right
    citation, and tells itself what does not come from the passage.

    Parameters
    ----------
    passage: _Said | None
        The cited passage, if there is one.
    statement: _Said
        The first part of the sentence.

    Returns
    -------
    bool
        True if the passage has all its numbers and at least half of its
        terms.

    """

    return (
        passage is not None and bool(statement.terms)
        and _numbers(statement.terms) <= passage.terms
        and 2 * len(statement.terms & passage.terms) >= len(statement.terms))


def _says_it_too(
    passage: _Said, statement: _Said, own: Set[str],
    pairs: Set[tuple[str, str]], shared: int,
) -> bool:
    """Tell whether a passage says something as well as the user does.

    Parameters
    ----------
    passage: _Said
        Any passage.
    statement: _Said
        Part of an answer in front of a citation.
    own: Set[str]
        What the statement has from the user, but not from the passage that
        it cites: numbers, or words if there are none.
    pairs: Set[tuple[str, str]]
        What the numbers of that passage stand for only in the user's words.
    shared: int
        How many terms the statement has in common with them.

    Returns
    -------
    bool
        True if the passage has all of ``own``, with its numbers standing for
        the same, and as many terms of the statement.

    """

    if (not own <= passage.terms or not pairs <= passage.sentences
            or len(statement.terms & passage.terms) < shared):
        return False
    for number in _numbers(own):
        here, there = _of(number, statement.counted), _of(
            number, passage.counted)
        if here and there and not here & there:
            return False
    return True


def _from_user(
    statement: _Said, cited: _Said | None, settled: Sequence[_Said],
    passages: Collection[_Said], *, credited: bool,
) -> bool:
    """Tell whether a statement comes from the user and not from a passage.

    Parameters
    ----------
    statement: _Said
        Part of an answer in front of a citation.
    cited: _Said | None
        The cited passage. None if no passage has this number.
    settled: Sequence[_Said]
        What the user has settled.
    passages: Collection[_Said]
        All passages. What one of them says is not the user's alone, even if
        another one is cited for it.
    credited: bool
        Whether the statement itself names the user.

    Returns
    -------
    bool
        True if the user, but not the passage, has a number of the statement,
        or what this number stands for. Without such a number the statement
        has to repeat most of the user's words, with more words that only the
        user has than words that only the passage has. False if only the
        passage has another number of the statement.

    """

    cited = cited or _said("")
    for entry in settled:
        words = entry.terms - _REMEMBERED
        shared = statement.terms & words
        others = (statement.terms & cited.terms) - words
        if _numbers(others):
            continue
        own = {
            term for term in shared - cited.terms
            if credited or not term[0].isdigit()
            or not _by_chance(term, statement, entry)}
        # "The coffee of six weeks is the standard": the passage has six
        # weeks in one sentence, and the standard in another one.
        both = statement.around & entry.around
        pairs = {
            pair for pair in both - cited.sentences if pair[0] in cited.terms
            and (pair in statement.counted or len(_of(pair[0], both))
                 > len(_of(pair[0], statement.around & cited.sentences)))}
        numbers = _numbers(own)
        if numbers or pairs:
            own = numbers
            # Small numbers are everywhere: "three points", "for 3 days".
            if (max(map(len, numbers), default=1) == 1
                    and 2 * len(shared) < len(words)
                    and not statement.counted & entry.counted):
                continue
        elif len(own) <= len(others) or 3 * len(shared) < 2 * len(words):
            continue
        if credited or not any(
                _says_it_too(passage, statement, own, pairs, len(shared))
                for passage in passages):
            return True
    return False


def _cited_statements(
    answer: str,
) -> Iterator[tuple[str, str, list[tuple[int, int]]]]:
    """Find what each citation of an answer stands behind.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.

    Yields
    ------
    tuple[str, str, list[tuple[int, int]]]
        For citations that stand together: the last sentence before them, or
        its part since the citations before, and where each of them begins
        and ends. If the sentence has a contrast ("..., but"), what stands
        before it comes first and what stands behind it second. Otherwise the
        first text is empty.

    """

    groups: list[list[tuple[int, int]]] = []
    for span in _citation_spans(answer):
        if (groups and _BETWEEN.fullmatch(
                answer[groups[-1][-1][1]:span[0]].strip(" \t"))
                and not _TELLS.match(answer, span[1])
                and not _IS.match(answer, span[1])):
            groups[-1].append(span)
        else:
            groups.append([span])
    end, statement = 0, ""
    for group in groups:
        begin = max(answer.rfind("\n", 0, group[0][0]) + 1, end)
        text = answer[begin:group[0][0]]
        if not re.search(r"\w", text):
            # A citation on a line of its own belongs to the line before.
            before = answer[end:begin].rstrip()
            text = before[before.rfind("\n") + 1:]
        text = text.rstrip(" .!?*_)\"\u201d")
        ends = [match.end() for match in _SENTENCE_END.finditer(text)]
        parts = [part for part in _CONTRAST.split(
            text[ends[-1]:] if ends else text)
            if len(statement_terms(part)) > 1]
        statement = parts[-1] if parts else text or statement
        yield "; ".join(parts[:-1]), statement, group
        end = group[-1][1]


def _removable(answer: str, begin: int, end: int) -> tuple[int, int] | None:
    """Find what goes with citations if they are removed.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.
    begin: int
        Where the citations begin.
    end: int
        Where they end.

    Returns
    -------
    tuple[int, int] | None
        Where the text begins and ends that can go: the citations, marks
        around them, and words in front of them such as "as noted in". None
        if their sentence needs them.

    """

    before = answer[max(begin - _NEAR, 0):begin]
    # "[7] states ..." and "- [7] The survey has ..." are about what follows.
    if _TELLS.match(answer, end) or (
            _BEGINS_LINE.search(before) and _GOES_ON.match(answer, end)):
        return None
    marks = _MARKS.search(before)
    if marks and answer.startswith(marks[0], end):
        before = before[:marks.start()]
        begin, end = begin - len(marks[0]), end + len(marks[0])
    along = _GOES_ALONG.search(before)
    if (along and _ENDS.match(answer, end)
            and not _BEGINS.search(before[:along.start()])):
        return begin - len(along[0]), end
    if (_LEADS_TO.search(before)
            or _IS.match(answer, end) and _BEGINS.search(before)):
        return None
    return begin, end


def _rewritten(
    answer: str, group: Sequence[tuple[int, int]], kept: Sequence[str],
) -> str:
    """Write citations that stand together without the removed ones.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.
    group: Sequence[tuple[int, int]]
        Where each of them begins and ends.
    kept: Sequence[str]
        What is left of each of them, or an empty text.

    Returns
    -------
    str
        Those that are left, with what stood between them.

    """

    between = [answer[one[1]:other[0]]
               for one, other in zip(group, group[1:])]
    left = [number for number, text in enumerate(kept) if text]
    text = kept[left[0]] if left else ""
    for number in left[1:]:
        sign = between[number - 1]
        if number == left[-1] and between[-1].strip(" ,;\t"):
            # "[1], [2], and [3]" has an "and" in front of the last one.
            sign = between[-1] if len(left) > 2 else (
                " " + between[-1].lstrip(" ,;\t"))
        text += sign + kept[number]
    return text


def _without(answer: str, begin: int, end: int) -> str:
    """Remove citations, and what is left around them.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.
    begin: int
        Where the text begins that goes.
    end: int
        Where it ends.

    Returns
    -------
    str
        The answer without it. A line goes if it had nothing else, and so do
        empty brackets.

    """

    front, rest = answer[:begin].rstrip(" \t,"), answer[end:]
    if front.endswith("\n") and rest.lstrip(" \t")[:1] in ("", "\n"):
        front, rest = front.rstrip(), rest.lstrip(" \t")
    answer = front + rest
    opened = front.rfind("(")
    if opened >= 0:
        empty = _EMPTY.match(answer, len(answer[:opened].rstrip(" \t")))
        if empty:
            return answer[:empty.start()] + answer[empty.end():]
        if begins := _EMPTY_BEGIN.match(answer, opened):
            return f"{answer[:opened]}({answer[begins.end():]}"
    return answer


def remove_settled_citations(
    answer: str, evidence: Sequence[_Passage], settled: Sequence[str],
) -> tuple[str, int]:
    """Remove citations behind what the user has settled.

    "You decided to survey twelve sites [1]." is right, but its citation is
    not if the passage names ten.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.
    evidence: Sequence[_Passage]
        Passages shown for this answer.
    settled: Sequence[str]
        What the user asked to remember, except wishes about the answers.

    Returns
    -------
    tuple[str, int]
        The answer without the citations of passages that do not say what
        stands in front of them although the user did, and their number.

    """

    if not settled or not any(_citation_spans(answer)):
        return answer, 0
    entries = [_said(entry) for entry in settled]
    passages = {str(item.citation): _said(". ".join(filter(None, (
        item.path.as_posix(), item.section, item.symbol, item.text,
    )))) for item in evidence}
    changed: list[tuple[int, int, str]] = []
    count = 0
    for first, text, group in _cited_statements(answer):
        begin, end = group[0][0], group[-1][1]
        around = _removable(answer, begin, end)
        if around is None or _RANGE.search(answer, begin, end):
            continue
        earlier, statement = _said(first), _said(text)
        kept, removed = [], 0
        for place in group:
            citation = answer[slice(*place)]
            numbers = re.findall(r"\d+", citation)
            # "[1-3]" names more passages than it has numbers.
            left = [
                number for number in numbers
                if _holds(passages.get(number), earlier) or not _from_user(
                    statement, passages.get(number), entries,
                    passages.values(), credited=bool(_USER.search(text)))
            ] if re.fullmatch(r"\[[\d\s,;]+\]", citation) else numbers
            removed += len(numbers) - len(left)
            kept.append(citation if len(left) == len(numbers)
                        else f"[{', '.join(left)}]" if left else "")
        if removed:
            count += removed
            rest = _rewritten(answer, group, kept)
            changed.append((*((begin, end) if rest else around), rest))
    for begin, end, rest in reversed(changed):
        answer = (answer[:begin] + rest + answer[end:] if rest
                  else _without(answer, begin, end))
    return answer, count
