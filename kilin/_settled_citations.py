"""Remove sources behind what the user has settled.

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
- Remove what only looks like a source: "[user instruction]".

Module Structure
----------------
- ``remove_settled_citations``

    The answer without citations for what comes from the user.

- ``remove_user_marks``

    The answer without the user in square brackets.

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
from kilin._citation_text import (
    _PROSE_TOKEN, _citation_spans, _prose_blocks,
)
from kilin.languages import MESSAGES

__all__ = ["remove_settled_citations", "remove_user_marks"]

_NUMBERS: Final = MESSAGES.number_words
_WORDS: Final = MESSAGES.citations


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
# What stands between a statement and a mark behind it, and between a mark in
# front of a statement and its words.
_DASH: Final[re.Pattern[str]] = re.compile(
    r"(?<=\S)[ \t]+[\u2013\u2014][ \t]*$")
_BEFORE_WORDS: Final[re.Pattern[str]] = re.compile(r"[*_]*[ \t]*:?[*_ \t]*")
# Marks around a citation: "**[7]**".
_MARKS: Final[re.Pattern[str]] = re.compile(r"[*_]+$")
# Where a sentence of a passage ends, and its words and numbers.
_ENDS_SENTENCE: Final[re.Pattern[str]] = re.compile(
    r"[.;:!?](?!\d)|\n{2,}")
_TOKENS: Final[re.Pattern[str]] = re.compile(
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
        words = [terms for match in _TOKENS.finditer(sentence)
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
        words = entry.terms - _WORDS.REMEMBERED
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
        if (groups and _WORDS.BETWEEN.fullmatch(
                answer[groups[-1][-1][1]:span[0]].strip(" \t"))
                and not _WORDS.TELLS.match(answer, span[1])
                and not _WORDS.IS.match(answer, span[1])):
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
        parts = [part for part in _WORDS.CONTRAST.split(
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
    if _WORDS.TELLS.match(answer, end) or (
            _BEGINS_LINE.search(before) and _GOES_ON.match(answer, end)):
        return None
    marks = _MARKS.search(before)
    if marks and answer.startswith(marks[0], end):
        before = before[:marks.start()]
        begin, end = begin - len(marks[0]), end + len(marks[0])
    along = _WORDS.GOES_ALONG.search(before)
    if (along and _ENDS.match(answer, end)
            and not _BEGINS.search(before[:along.start()])):
        return begin - len(along[0]), end
    if (_WORDS.LEADS_TO.search(before)
            or _WORDS.IS.match(answer, end) and _BEGINS.search(before)):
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
        empty = _WORDS.EMPTY.match(answer, len(answer[:opened].rstrip(" \t")))
        if empty:
            return answer[:empty.start()] + answer[empty.end():]
        if begins := _WORDS.EMPTY_BEGIN.match(answer, opened):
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
        if around is None or _WORDS.RANGE.search(answer, begin, end):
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
                    passages.values(), credited=bool(_WORDS.USER.search(text)))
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


def _user_marks(answer: str) -> Iterator[re.Match[str]]:
    """Find the user in square brackets, except in code and links.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.

    Yields
    ------
    re.Match[str]
        Each mark, such as "[user instruction]", with its place in
        ``answer``.

    """

    kept = [(0, 0)]
    begin = 0
    for offset, block in _prose_blocks(answer):
        kept.append((begin, offset))
        begin = offset + len(block)
        kept += [(offset + token.start(), offset + token.end())
                 for token in _PROSE_TOKEN.finditer(block)
                 if token.group("citation") is None]
    kept.append((begin, len(answer)))
    for mark in _WORDS.USER_AS_SOURCE.finditer(answer):
        if not any(first < mark.end() and mark.start() < last
                   for first, last in kept):
            yield mark


def remove_user_marks(answer: str, known: Iterable[str]) -> tuple[str, int]:
    """Remove the user in square brackets, which looks like a source.

    Models write "The boat is in Vadstena [user instruction]." for what the
    user asked to remember, because everything else has a citation. It
    is no source that anybody can open.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.
    known: Iterable[str]
        Texts whose own brackets stay: the question, the passages, and what
        the user asked to remember.

    Returns
    -------
    tuple[str, int]
        The answer without these marks, and their number. If a sentence
        needs one ("based on [user instruction]"), only the brackets go.

    Examples
    --------
    >>> from kilin._settled_citations import remove_user_marks
    >>> remove_user_marks("The boat is in Vadstena [user instruction].", ())
    ('The boat is in Vadstena.', 1)

    """

    marks = list(_user_marks(answer))
    if not marks:
        return answer, 0
    texts = [text.casefold() for text in known]
    count = 0
    for mark in reversed(marks):
        begin, end = mark.span()
        words = mark[0][1:-1].strip()
        before = answer[max(begin - _NEAR, 0):begin]
        ends = _ENDS.match(answer, end)
        if (any(mark[0].casefold() in text for text in texts)
                # "Fill in the [user] field", and a cell of a table.
                or " " not in words and not ends
                or before.rstrip(" \t*_").endswith("|")):
            continue
        count += 1
        around = _removable(answer, begin, end)
        if around is not None:
            begin, end = around
            dash = _DASH.search(answer, 0, begin) if ends else None
            answer = _without(answer, dash.start() if dash else begin, end)
        elif (_BEGINS_LINE.search(before)
                and not _WORDS.TELLS.match(answer, end)
                and not _WORDS.IS.match(answer, end)):
            opened = _MARKS.search(before)
            if opened and answer.startswith(opened[0], end):
                begin, end = begin - len(opened[0]), end + len(opened[0])
            answer = answer[:begin] + answer[
                _BEFORE_WORDS.match(answer, end).end():]
        else:
            answer = answer[:begin] + words + answer[end:]
    return answer, count
