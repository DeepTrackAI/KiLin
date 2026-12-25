"""Find the passage of a statement by matching its words.

An answer can use the evidence it was given and cite none of it. Each of its
statements is then compared with the passages, and gets the number of the
passage that contains its words and numbers. No model is asked, and the words
of the answer stay as they are. The same comparison finds the right passage of
a reading note that cites the one next to it.

Key Features
------------
- Decide whether an answer lacks citations, and where they belong.
- Cite a passage only if it contains most of a statement, all its numbers
  included, and no other file fits almost as well.
- Leave code, tables, headings, questions and unmatched statements alone.
- Correct a cited passage only if it lacks the statement and another has it.
- Remove a list of all passages from the end of an answer. It does not tell
  which statement comes from which passage.
- Add no citation to a statement that the user has settled.

Module Structure
----------------
- ``remove_passage_list``

    The answer without a list of all passages at its end.

- ``citation_start``

    First character that may be cited, or None if nothing is to be added.

- ``add_missing_citations``

    The answer with citations, and which passages were cited.

- ``matching_passages``

    The passages of statements that already cite one.

- ``statement_terms``

    The words and numbers that two statements are compared by.

Notes
-----
A match shows where the words of a statement come from. It cannot tell
whether the statement is right: one that turns a finding around still repeats
its words. Paraphrases, and answers in another language than their evidence,
have few words in common with it and stay without citations.

Examples
--------
>>> from kilin._citation_matching import citation_start
>>> citation_start("The exposure was 37 ms.")
0
>>> citation_start("The exposure was 37 ms [2].") is None
True

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
import math
from pathlib import Path
import re
from typing import Final, Protocol
import unicodedata

from kilin._citation_text import _citation_spans, _prose_blocks
from kilin.answering import _content_terms
from kilin.tools._shared.report_numbers import _TENS, _UNITS, _WORD
from kilin.tools._shared.sentences import _ABBREVIATIONS

__all__ = [
    "add_missing_citations", "citation_start", "matching_passages",
    "remove_passage_list", "statement_terms",
]

# Words and numbers that a statement must have to be compared.
_MIN_TERMS: Final[int] = 3
# A passage of another file that matches almost as well, by up to this share,
# leaves open which file is meant.
_MARGIN: Final[float] = 0.2
# A passage holds a statement with at least this share of its words, and with
# all its numbers. Another passage must hold clearly more than the cited one.
_HOLDS: Final[float] = 0.5
_GAIN: Final[float] = 0.25
# Passages this close to the best one are equally good. Passages overlap.
_TIE: Final[float] = 0.05
# Passages that a list at the end of an answer must name. With fewer ones, all
# of them can really have been used.
_LIST_OF_ALL: Final[int] = 5
# What stands between the numbers of such a list, and before the first one.
_LIST_SIGNS: Final[str] = " \t\r\n,;.&*+-\u2022"
# "Every tenth file". "First" and "second" mostly stand for an order.
_ORDINALS: Final[dict[str, int]] = {
    word: number for number, word in enumerate((
        "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth", "eleventh", "twelfth"), 3)}
_ORDINAL: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{'|'.join(_ORDINALS)})\b", re.I)
# A word divided at the end of a line, as in the text of many PDFs.
_DIVIDED: Final[re.Pattern[str]] = re.compile(r"(\w)-[ \t]*\n\s*(\w)")

# The section that holds the citations of a manuscript draft. Writing intents
# ask for it, because the draft itself has to stay free of numbers.
_NOTES: Final[str] = "evidence notes"
_NOTES_HEADING: Final[re.Pattern[str]] = re.compile(
    rf"^[ \t*#_]*{_NOTES}\b[ \t*:_]*", re.I | re.M
)
# "37" in "37 ms", "37ms" and "37-ms", but not in "H37" or "0.37".
_NUMBER: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w.,])\d+(?:[.,]\d+)*"
)
_LIST_MARKER: Final[re.Pattern[str]] = re.compile(
    r"[ \t]*(?:>[ \t]*)*(?:[-*+\u2022]|\d+[.)])[ \t]+"
)
_INDENTED: Final[re.Pattern[str]] = re.compile(r" {4}| {0,3}\t")
# Periods in here end no sentence.
_CODE_OR_FORMULA: Final[re.Pattern[str]] = re.compile(
    r"(`+)[^`]+\1|\$[^$\n]+\$"
)
# What can close a sentence after its punctuation: quotes, brackets, markup.
_CLOSING: Final[str] = r"[\"'\u201d\u2019)\]*_]*"
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(
    "".join(rf"(?<!\b{word})" for word in _ABBREVIATIONS)
    + rf"[.!?]+{_CLOSING}(?=\s)"
)
_PUNCTUATION: Final[re.Pattern[str]] = re.compile(
    rf"(?P<mark>[.!?]+)(?P<closing>{_CLOSING})$"
)


class _Passage(Protocol):
    """Fields of an evidence item that are compared or cited.

    Attributes
    ----------
    citation: int
        Number shown for the passage.
    path: pathlib.Path
        Relative source path.
    symbol: str | None
        Function, class or section name, when known.
    section: str | None
        Section of the source, when known.
    text: str
        Text of the passage.

    """

    citation: int
    path: Path
    symbol: str | None
    section: str | None
    text: str


def remove_passage_list(answer: str, evidence: Sequence[_Passage]) -> str:
    """Remove a list of all passages from the end of an answer.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.
    evidence: Sequence[_Passage]
        Passages shown for this answer.

    Returns
    -------
    str
        The answer without the lines at its end that hold nothing but the
        numbers of all passages. Unchanged if there are no such lines, if
        they name only some of the passages, or if there are few passages.

    Notes
    -----
    A list below a title such as "References:" stays, so that no title is left
    without its list.

    """

    if len(evidence) < _LIST_OF_ALL:
        return answer
    spans = list(_citation_spans(answer))
    text = answer
    for begin, end in spans:
        text = text[:begin] + " " * (end - begin) + text[end:]
    # The first line without any words after the last one with some.
    start = text.find("\n", len(text.rstrip(_LIST_SIGNS)))
    kept = answer[:max(start, 0)].rstrip()
    listed = {
        number for begin, end in spans if begin >= start
        for number in re.findall(r"\d+", answer[begin:end])
    }
    if (_PUNCTUATION.search(kept)
            and {str(item.citation) for item in evidence} <= listed):
        return kept
    return answer


def statement_terms(text: str) -> frozenset[str]:
    """Return the words and numbers that two statements are compared by.

    Parameters
    ----------
    text: str
        Statement or passage.

    Returns
    -------
    frozenset[str]
        Distinctive words without their usual endings, and all numbers in
        digits, also those written as words, such as "tenth". "One", "first"
        and "second" are not among them: they mostly stand for something
        else ("the one without ash").

    """

    text = unicodedata.normalize("NFKC", text)
    numbers = _numbers(text)
    for match in _WORD.finditer(text):
        if match[0].lower() != "one":
            numbers.add(str(
                _UNITS[match["unit"].lower()] if match["unit"]
                else _TENS[match["tens"].lower()]
                + _UNITS.get((match["ones"] or "").lower(), 0)))
    numbers.update(str(_ORDINALS[match[0].lower()])
                   for match in _ORDINAL.finditer(text))
    words = _content_terms(re.sub(r"[_-]", " ", _ORDINAL.sub(
        " ", _WORD.sub(" ", text))))
    return frozenset(
        re.sub(r"(?<=\w\w\w)(?:ing|ed|es|s)$", "", word.lower())
        for word in words
        if not word[0].isdigit()
    ) | numbers


def citation_start(answer: str, instructions: str = "") -> int | None:
    """Find where an answer lacks citations.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.
    instructions: str, optional
        Instructions the answer had to follow. If they ask for evidence
        notes, citations belong in that section only.

    Returns
    -------
    int | None
        Offset of the first character that may be cited. None if the answer
        already has a citation or placeholder, is empty, or lacks the
        evidence notes that its instructions ask for.

    """

    if not answer.strip() or any(_citation_spans(answer)):
        return None
    headings = list(_NOTES_HEADING.finditer(answer))
    if headings:
        return headings[-1].end()
    return None if _NOTES in instructions.lower() else 0


def add_missing_citations(
    answer: str, evidence: Sequence[_Passage], *, start: int = 0,
    min_match: float = 0.5, settled: Sequence[str] = (),
) -> tuple[str, tuple[tuple[int, float], ...]]:
    """Cite the passages whose words an answer repeats.

    Parameters
    ----------
    answer: str
        Final answer text without citations.
    evidence: Sequence[_Passage]
        Passages shown for this answer.
    start: int, optional
        Offset of the first character that may be cited.
    min_match: float, optional
        Share of a statement's distinctive words and numbers that a passage
        must contain, above 0 and up to 1. Rare words count more.
    settled: Sequence[str], optional
        What the user has settled. A statement that has as many words in
        common with one of these as with any passage stays without a
        citation. Defaults to an empty tuple.

    Returns
    -------
    tuple[str, tuple[tuple[int, float], ...]]
        The answer, changed only by added citations, and the number and
        match of each of them in reading order.

    Notes
    -----
    A statement that names one of the files is compared with that file only.
    Statements that follow each other in a paragraph and repeat the same
    passage share one citation, after the last of them.

    """

    passages = [
        _terms(" ".join(filter(None, (
            item.path.as_posix(), item.section, item.symbol, item.text,
        ))))
        for item in evidence
    ]
    found = Counter(term for terms in passages for term in terms)
    own = [_terms(entry) for entry in settled]
    # (place, paragraph, position in it, citation, match)
    places: list[tuple[int, int, int, int, float]] = []
    for begin, end, paragraph, position in _statements(answer, start):
        statement = answer[begin:end]
        terms, numbers = _terms(statement), _numbers(statement)
        if len(terms) < _MIN_TERMS:
            continue
        shared = max((len(terms & entry) for entry in own), default=0)
        if shared and shared >= max(
                (len(terms & passage) for passage in passages), default=0):
            continue
        named = _named_files(statement, evidence)
        total = _weight(terms, found, len(passages))
        matches = [
            _weight(terms & passage, found, len(passages)) / total
            if not named or item.path in named else 0.0
            for item, passage in zip(evidence, passages)
        ]
        match = max(matches, default=0.0)
        if match < min_match:
            continue
        # The first of equal ones: evidence is in order of relevance.
        best = matches.index(match)
        rival = max((
            other for other, item in zip(matches, evidence)
            if item.path != evidence[best].path
        ), default=0.0)
        if numbers - passages[best] or rival > match * (1 - _MARGIN):
            continue
        citation = evidence[best].citation
        if places and places[-1][1:4] == (paragraph, position - 1, citation):
            places.pop()
        places.append((
            begin + _place(statement), paragraph, position, citation, match,
        ))
    for place, *_, citation, _ in reversed(places):
        answer = f"{answer[:place]} [{citation}]{answer[place:]}"
    return answer, tuple((item[3], item[4]) for item in places)


def matching_passages(
    statements: Sequence[tuple[str, int]], passages: Mapping[int, str],
) -> list[int]:
    """Find the passages that cited statements come from.

    Parameters
    ----------
    statements: Sequence[tuple[str, int]]
        Statements without their citations, each with the number of the
        passage it cites.
    passages: Mapping[int, str]
        Text of every passage that could be cited, by its number.

    Returns
    -------
    list[int]
        For each statement, the number of its passage. This is the cited
        one, unless that passage lacks a number of the statement or half of
        its distinctive words, and another passage has them.

    Notes
    -----
    Among passages that match equally well, the one nearest to the cited
    passage is chosen. A paraphrase has few words in common with its
    passage; another passage about the same thing can then match better.

    """

    terms = {
        number: _terms(text) | _terms(_DIVIDED.sub(r"\1\2", text))
        for number, text in passages.items()
    }
    found = Counter(term for own in terms.values() for term in own)
    result = []
    for statement, cited in statements:
        words, numbers = _terms(statement), _numbers(statement)
        result.append(cited)
        if len(words) < _MIN_TERMS or cited not in terms:
            continue
        total = _weight(words, found, len(terms))
        match = {
            number: _weight(words & own, found, len(terms)) / total
            for number, own in terms.items()
        }
        if numbers <= terms[cited] and match[cited] >= _HOLDS:
            continue
        better = [
            number for number, share in match.items()
            if share >= max(_HOLDS, match[cited] + _GAIN)
            and numbers <= terms[number]
        ]
        if better:
            best = max(match[number] for number in better)
            result[-1] = min(
                (n for n in better if match[n] >= best - _TIE),
                key=lambda n, cited=cited: (abs(n - cited), n < cited),
            )
    return result


def _weight(terms: set[str], found: Counter[str], passages: int) -> float:
    """Sum up how much terms tell the passages apart.

    Parameters
    ----------
    terms: set[str]
        Terms of a statement.
    found: collections.Counter[str]
        How many passages contain each term.
    passages: int
        Number of passages.

    Returns
    -------
    float
        Total weight. A term that is in no passage counts like one that is
        in a single passage.

    """

    return math.fsum(
        0.2 + math.log((passages + 1) / (max(found[term], 1) + 0.5))
        for term in terms
    )


def _numbers(text: str) -> set[str]:
    """Return the numbers of a text in one notation.

    Parameters
    ----------
    text: str
        Text to analyze.

    Returns
    -------
    set[str]
        Numbers without thousands separators and trailing zeros: ``34003``
        for 34,003 and ``0.5`` for 0.50.

    """

    numbers = set()
    for match in _NUMBER.findall(text):
        number = match.replace(",", "")
        if number.count(".") == 1:
            number = number.rstrip("0").rstrip(".")
        numbers.add(number)
    return numbers


def _terms(text: str) -> set[str]:
    """Return what a statement and a passage are compared by.

    Parameters
    ----------
    text: str
        Text to analyze.

    Returns
    -------
    set[str]
        Distinctive words, names and numbers.

    """

    # PDF text writes "fi" as one character.
    return _content_terms(unicodedata.normalize("NFKC", text)) | _numbers(text)


def _named_files(
    statement: str, evidence: Sequence[_Passage]
) -> set[Path]:
    """Find the files of the evidence that a statement names.

    Parameters
    ----------
    statement: str
        One statement of the answer.
    evidence: Sequence[_Passage]
        Passages shown for this answer.

    Returns
    -------
    set[pathlib.Path]
        Paths whose file name occurs in the statement.

    """

    text = statement.replace("\\_", "_").lower()
    return {
        item.path for item in evidence if re.search(
            rf"(?<![\w.]){re.escape(item.path.name.lower())}(?!\w)", text
        )
    }


def _statements(
    answer: str, start: int
) -> Iterator[tuple[int, int, int, int]]:
    """Find the sentences and list items that can take a citation.

    Parameters
    ----------
    answer: str
        Final answer text.
    start: int
        Offset of the first character that may be cited.

    Yields
    ------
    tuple[int, int, int, int]
        Start and exclusive end of a statement, the number of its paragraph,
        and its position in the paragraph.

    Notes
    -----
    A paragraph needs punctuation at the end of a statement, a list item does
    not. This leaves out headings and code without a fence.

    """

    for paragraph, (begin, end, item) in enumerate(_paragraphs(answer)):
        text = answer[begin:end]
        for position, (left, right) in enumerate(_sentences(text)):
            if begin + left < start:
                continue
            punctuation = _PUNCTUATION.search(text[left:right])
            if punctuation is None:
                # "Limitations:" and "**Limitations:**" announce a list.
                if not item or text[left:right].rstrip("*_").endswith(":"):
                    continue
            elif "?" in punctuation["mark"]:
                continue
            yield begin + left, begin + right, paragraph, position


def _paragraphs(answer: str) -> Iterator[tuple[int, int, bool]]:
    """Find the paragraphs and list items outside code, tables and headings.

    Parameters
    ----------
    answer: str
        Final answer text in Markdown.

    Yields
    ------
    tuple[int, int, bool]
        Start and exclusive end of the text, and whether it is a list item.

    """

    for offset, block in _prose_blocks(answer):
        begin, end, item, code = -1, -1, False, False
        for line in [*block.splitlines(keepends=True), "\n"]:
            text = line.strip()
            marker = _LIST_MARKER.match(line)
            outside = text.startswith(("#", "|")) or not any(
                char.isalnum() for char in text
            )
            if (marker or outside) and begin >= 0:
                if not code:
                    yield begin, end, item
                begin = -1
            if not outside:
                if begin < 0:
                    item, code = marker is not None, False
                    begin = offset + (
                        marker.end() if marker else line.index(text[0])
                    )
                # Four spaces make a code block, except in a list.
                code = code or not item and bool(_INDENTED.match(line))
                end = offset + len(line.rstrip())
            offset += len(line)


def _sentences(text: str) -> Iterator[tuple[int, int]]:
    """Split a paragraph into sentences.

    Parameters
    ----------
    text: str
        One paragraph or list item.

    Yields
    ------
    tuple[int, int]
        Start and exclusive end of each sentence, without outer spaces.

    """

    masked = _CODE_OR_FORMULA.sub(lambda match: "x" * len(match[0]), text)
    begin = 0
    for match in _SENTENCE_END.finditer(masked):
        rest = masked[match.end():]
        following = len(rest) - len(rest.lstrip())
        if rest[following:following + 1].islower():
            continue
        yield begin, match.end()
        begin = match.end() + following
    if begin < len(text):
        yield begin, len(text)


def _place(statement: str) -> int:
    """Find where the citation of a statement goes.

    Parameters
    ----------
    statement: str
        One statement of the answer.

    Returns
    -------
    int
        Offset in front of the final punctuation, or the end of a statement
        that ends with a quotation or without punctuation.

    """

    punctuation = _PUNCTUATION.search(statement)
    if punctuation is None or re.search(
        r"[\"'\u201d\u2019]", punctuation["closing"]
    ):
        return len(statement)
    return punctuation.start()
