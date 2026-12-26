"""Validate numbered source-passage citations in document-tool replies.

Citation groups can contain individual numbers, comma-separated numbers,
and bounded ranges. This service validates them before expansion, so a
malformed or arbitrarily large range cannot exhaust memory or silently
become evidence. It does not assess whether a cited passage supports a claim.

Key Features
------------

- **Bounded parsing**

    Resolve numbers and short ranges within the available passage count.

- **Explicit validation**

    Keep valid numbers and report invalid numbers or malformed range parts.

- **Links for worded citations**

    Turn "citation 4" into "citation [4]" if an answer has no other citation.

Module Structure
----------------

- ``CitationReport``

    Valid passage references and two kinds of invalid references.

- ``inspect_citations``

    Check citation groups against a supplied passage count.

- ``link_worded_citations``

    Put brackets around the passage numbers that an answer gives in words.

Examples
--------
>>> from kilin.tools._shared.citations import inspect_citations
>>> result = inspect_citations("Evidence [1, 3-5]", 3)
>>> result.valid, result.invalid_groups
(frozenset({1}), ('3-5',))
>>> from kilin.tools._shared.citations import link_worded_citations
>>> link_worded_citations("It is 14 days. Citation: 10", {4, 10})
('It is 14 days. Citation: [10]', 1)

"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import re
from typing import Final

__all__ = [
    "CitationReport", "inspect_citations", "link_worded_citations",
]

# Bound expansion independently of the document size. Long ranges should
# be stated explicitly, rather than accidentally allocating huge sets.
MAX_CITATION_RANGE: Final[int] = 100
# Avoid integer-conversion limits and enormous diagnostic strings.
_MAX_NUMBER_DIGITS: Final[int] = 15
_MAX_REPORTED_PART: Final[int] = 80
_GROUP: Final[re.Pattern[str]] = re.compile(r"\[([^\[\]\r\n]*)\]")
_NUMBER: Final[re.Pattern[str]] = re.compile(r"\d+")
_RANGE: Final[re.Pattern[str]] = re.compile(
    r"(\d+)\s*[-–]\s*(\d+)"
)
# Code (group 1), or "citation 4", "Citation: 10", "citation numbers 2 and 3".
# Reading notes use this word for the location of a passage.
_WORDED: Final[re.Pattern[str]] = re.compile(
    r"(`+)[\s\S]*?\1"
    r"|\b(citations?(?:[ \t]+numbers?)?[*_ \t]*:?[*_ \t]*)"
    r"(\d+(?:[ \t]*(?:,?[ \t]*(?:and|&)|[,–-])[ \t]*\d+)*)"
    r"(?![\w%]|[ \t]+%|[.,]\d)",
    re.IGNORECASE,
)
_AND: Final[re.Pattern[str]] = re.compile(
    r"[ \t]*,?[ \t]*(?:and|&)[ \t]*", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class CitationReport:
    """References checked against a finite passage list.

    Attributes
    ----------
    valid: frozenset[int]
        Existing one-based passage numbers.
    invalid_numbers: tuple[int, ...]
        Missing individual passage numbers, in first-seen order.
    invalid_groups: tuple[str, ...]
        Malformed, oversized, or out-of-range citation parts. Each item
        is bounded in length for safe diagnostics.

    """

    valid: frozenset[int]
    invalid_numbers: tuple[int, ...]
    invalid_groups: tuple[str, ...]


def inspect_citations(text: str, passages: int) -> CitationReport:
    """Check passage citation groups without unbounded range expansion.

    Parameters
    ----------
    text: str
        Generated text containing citations such as ``[2, 4-6]``.
    passages: int
        Available one-based passage count, including zero for no passages.

    Returns
    -------
    CitationReport
        Valid numbers, invalid individual numbers, and invalid parts.
        A mixed group keeps its independent valid numbers. Unrelated
        brackets such as ``[ref]`` are ignored.

    Raises
    ------
    ValueError
        If ``passages`` is negative or not an integer.

    """

    if type(passages) is not int or passages < 0:
        raise ValueError("passages must be a nonnegative integer.")

    valid: set[int] = set()
    invalid_numbers: dict[int, None] = {}
    invalid_groups: dict[str, None] = {}
    for match in _GROUP.finditer(text):
        group = match.group(1).strip()
        if not re.match(r"^\d", group):
            continue
        for raw in group.split(","):
            piece = raw.strip()
            single = _NUMBER.fullmatch(piece)
            pair = _RANGE.fullmatch(piece)
            if single is None and pair is None:
                _record_invalid(invalid_groups, piece)
                continue
            numbers = (piece,) if single else pair.groups()
            if any(len(number) > _MAX_NUMBER_DIGITS for number in numbers):
                _record_invalid(invalid_groups, piece)
                continue
            first = int(numbers[0])
            if single:
                if 1 <= first <= passages:
                    valid.add(first)
                else:
                    invalid_numbers[first] = None
                continue
            last = int(numbers[1])
            if (
                first < 1 or last < first or last > passages
                or last - first + 1 > MAX_CITATION_RANGE
            ):
                _record_invalid(invalid_groups, piece)
                continue
            valid.update(range(first, last + 1))
    return CitationReport(
        frozenset(valid), tuple(invalid_numbers), tuple(invalid_groups)
    )


def link_worded_citations(
    answer: str, available: Collection[int]
) -> tuple[str, int]:
    """Put brackets around passage numbers after the word "citation".

    Reading notes give the location of a passage as "citation 4: paper.md |
    Lines 1-6". An answer that copies this, or only its words, instead of
    writing ``[4]`` has no link to its evidence.

    Parameters
    ----------
    answer: str
        Final answer, possibly with thinking in front.
    available: Collection[int]
        Passage numbers that the answering model was given.

    Returns
    -------
    tuple[str, int]
        The answer, changed only by added brackets, and the number of
        places that got them.

    Notes
    -----
    An answer with a number in brackets stays as it is, because "citation
    12" may then be a reference of the paper. Numbers that the model was
    not given stay too, and so does code. No other word is read: "passage 5"
    can be the age of a cell culture, and "source 2" a lamp.

    """

    thinking, tag, text = answer.rpartition("</think>")
    if re.search(r"\[\s*\d", text):
        return answer, 0
    numbers = frozenset(available)
    linked = 0

    def bracket(match: re.Match[str]) -> str:
        """Return a match with its numbers in brackets, if all are known.

        Parameters
        ----------
        match: re.Match[str]
            Code or a worded citation.

        Returns
        -------
        str
            The replacement, or the unchanged text.

        """

        nonlocal linked
        if match[1]:
            return match[0]
        group = _AND.sub(", ", match[3])
        report = inspect_citations(f"[{group}]", max(numbers, default=0))
        if (report.invalid_numbers or report.invalid_groups
                or not report.valid <= numbers):
            return match[0]
        linked += 1
        return f"{match[2]}[{group}]"

    text = _WORDED.sub(bracket, text)
    return thinking + tag + text, linked


def _record_invalid(target: dict[str, None], value: str) -> None:
    """Store a bounded diagnostic for an invalid citation part.

    Parameters
    ----------
    target: dict[str, None]
        Ordered set of malformed or invalid citation parts.
    value: str
        Part to report.

    """

    value = value or "(empty)"
    if len(value) > _MAX_REPORTED_PART:
        value = value[:_MAX_REPORTED_PART] + "..."
    target[value] = None
