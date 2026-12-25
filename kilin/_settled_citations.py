"""Remove source numbers behind what the user has settled.

An answer uses what the user asked KíLín to remember, and models like to give
it the number of a document: "You decided on twelve sites [1]." The number is
wrong if the document names ten. No model is asked, and all other words of
the answer stay as they are.

Key Features
------------
- Compare a cited statement with its passage and with the user's words: by
  its numbers and what they count, or by its words if it has none.
- Keep the citation of what a document says instead: "..., while the plan has
  ten [1]."

Module Structure
----------------
- ``remove_settled_citations``

    The answer without citations for what comes from the user.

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

from collections.abc import Iterator, Sequence
import re
from typing import Final, TypeAlias

from kilin._citation_matching import (
    _Passage, _SENTENCE_END, statement_terms,
)
from kilin._citation_text import _citation_spans
from kilin.tools._shared.report_numbers import _WORD

__all__ = ["remove_settled_citations"]

# Where the part of a sentence begins that a citation behind it supports:
# "You decided on twelve sites, while the plan names ten [1]."
_CLAUSE: Final[re.Pattern[str]] = re.compile(
    r",?\s+(?=(?:while|whereas|but|although|though|however)\b)|;\s+", re.I)
# What a removed citation can leave behind: "(see )", "(evidence , )".
_EMPTY: Final[re.Pattern[str]] = re.compile(
    r"[ \t]*\((?:see|cf\.?|evidence|citations?|sources?|passages?"
    r"|ref(?:erence)?s?\.?)?[\s,;:]*\)", re.I)
# Words of the user that tell how something is remembered, not what, in the
# form of ``statement_terms``.
_REMEMBERED: Final[frozenset[str]] = frozenset((
    "agre", "alway", "chat", "decid", "follow", "forward", "future",
    "going", "keep", "later", "mind", "never", "note", "project", "remember",
    "settl", "today",
))


def _counted(text: str, *, closely: bool) -> frozenset[tuple[str, str]]:
    """Return what the numbers of a text count.

    Parameters
    ----------
    text: str
        Statement or passage.
    closely: bool
        Whether to look at the next three words only, and not at the whole
        sentence of the number.

    Returns
    -------
    frozenset[tuple[str, str]]
        Each number with each of these words: "5" and "night" for "on five
        clear nights".

    """

    counted = set()
    for sentence in re.split(r"[.;:!?](?!\d)|\n{2,}", text):
        words = re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+", sentence)
        around = statement_terms(sentence)
        for place, word in enumerate(words):
            if not word[0].isdigit() and not _WORD.fullmatch(word):
                continue
            near = statement_terms(" ".join(
                words[place + 1:place + 4])) if closely else around
            counted.update((number, term) for term in near
                           for number in statement_terms(word))
    return frozenset(counted)


# The terms of a text and what its numbers count.
_Said: TypeAlias = tuple[frozenset[str], frozenset[tuple[str, str]]]


def _cited_statements(
    answer: str,
) -> Iterator[tuple[str, list[tuple[int, int]]]]:
    """Find what each citation of an answer stands behind.

    Parameters
    ----------
    answer: str
        Final answer text, without thinking.

    Yields
    ------
    tuple[str, list[tuple[int, int]]]
        The last sentence before some citations, or its part since other
        ones, and where the citations begin and end. Citations next to each
        other belong together.

    """

    groups: list[list[tuple[int, int]]] = []
    for span in _citation_spans(answer):
        if groups and not answer[groups[-1][-1][1]:span[0]].strip(" ,;\t"):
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
        parts = [part for part in _CLAUSE.split(text[ends[-1]:] if ends
                                                else text)
                 if len(statement_terms(part)) > 1]
        statement = parts[-1] if parts else text or statement
        yield statement, group
        end = group[-1][1]


def _said(text: str, *, passage: bool = False) -> _Said:
    """Return what a text says, for a comparison.

    Parameters
    ----------
    text: str
        Statement or passage.
    passage: bool, optional
        Whether it is a passage, which may say the same with more words.
        Defaults to False.

    Returns
    -------
    tuple[frozenset[str], frozenset[tuple[str, str]]]
        Its terms and what its numbers count.

    """

    return statement_terms(text), _counted(text, closely=not passage)


def _from_user(
    statement: _Said, settled: Sequence[_Said], passage: _Said,
) -> bool:
    """Tell whether a statement comes from the user and not from a passage.

    Parameters
    ----------
    statement: tuple[frozenset[str], frozenset[tuple[str, str]]]
        Part of an answer in front of a citation.
    settled: Sequence[tuple[frozenset[str], frozenset[tuple[str, str]]]]
        What the user has settled.
    passage: tuple[frozenset[str], frozenset[tuple[str, str]]]
        The cited passage.

    Returns
    -------
    bool
        True if a number, or what it counts, is in an entry but not in the
        passage, and no other number is in the passage only. Without such a
        number the words decide in the same way: more of them have to be in
        the entry only.

    """

    terms, there = statement[0], passage[0]
    for entry, counted in settled:
        entry -= _REMEMBERED
        own, other = (terms & entry) - there, (terms & there) - entry
        if (any(term[0].isdigit() for term in own)
                or (statement[1] & counted) - passage[1]):
            if not any(term[0].isdigit() for term in other):
                return True
        elif len(own) > len(other):
            return True
    return False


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
        stands in front of them although an entry does, and their number.

    """

    if not settled:
        return answer, 0
    entries = [_said(entry) for entry in settled]
    cited = {number for begin, end in _citation_spans(answer)
             for number in re.findall(r"\d+", answer[begin:end])}
    passages = {str(item.citation): _said(" ".join(filter(None, (
        item.path.as_posix(), item.section, item.symbol, item.text,
    ))), passage=True) for item in evidence if str(item.citation) in cited}
    removed: list[tuple[int, int, str]] = []
    count = 0
    for text, group in _cited_statements(answer):
        statement = _said(text)
        for begin, end in group:
            numbers = re.findall(r"\d+", answer[begin:end])
            kept = [
                number for number in numbers
                if number not in passages
                or not _from_user(statement, entries, passages[number])
            ]
            # "[1-3]" names more passages than it has numbers.
            if len(kept) < len(numbers) and re.fullmatch(
                    r"\[[\d\s,]+\]", answer[begin:end]):
                removed.append((begin, end, ", ".join(kept)))
                count += len(numbers) - len(kept)
    for begin, end, kept in reversed(removed):
        if kept:
            answer = f"{answer[:begin]}[{kept}]{answer[end:]}"
            continue
        front, rest = answer[:begin].rstrip(" \t,"), answer[end:]
        if front.endswith("\n") and rest.lstrip(" \t")[:1] in ("", "\n"):
            # The line had nothing else.
            front, rest = front.rstrip(), rest.lstrip(" \t")
        opened = front.rfind("(")
        answer = front + rest
        if opened >= 0:
            empty = _EMPTY.match(answer, len(answer[:opened].rstrip(" \t")))
            if empty:
                answer = answer[:empty.start()] + answer[empty.end():]
    return answer, count
