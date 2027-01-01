"""Isolate historical citations from current documentary evidence.

Key Features
------------
- Remove turn-local citation labels from model-facing assistant history.
- Read which passages an answer cites.
- Detect unresolved source placeholders without modifying an answer.
- Preserve ordinary Markdown code, links, and unrelated bracketed text.

Module Structure
----------------
- ``remove_history_citations``

    Project historical assistant text without its documentary citations.

- ``cited_numbers``

    Return the numbers of the passages that an answer cites.

- ``count_citation_placeholders``

    Count unresolved prose citation placeholders in a generated answer.

Examples
--------
>>> from kilin._citation_text import remove_history_citations
>>> remove_history_citations("The sample measured 37 ms [2].")
'The sample measured 37 ms.'

"""

from __future__ import annotations

from collections.abc import Iterator
import re
from typing import Final

from kilin.languages import MESSAGES

__all__ = [
    "cited_numbers", "count_citation_placeholders",
    "remove_history_citations",
]

_WORDS: Final = MESSAGES.citations
_COMMON: Final = MESSAGES.common_words

_NUMBERS = r"\d+(?:[ \t]*(?:,|[-\u2013\u2014])[ \t]*\d+)*"
_WORDED = (
    rf"{_WORDS.SOURCE_WORD}[ \t]*:?[ \t]*(?:\d+(?:[ \t]*"
    rf"(?:,|{_COMMON.AND}|&|[-\u2013\u2014])[ \t]*"
    rf"(?:{_WORDS.SOURCE_WORD}[ \t]*)?\d+)*)?"
)
_CITATION_PATTERN = rf"\[[ \t]*(?:{_NUMBERS}|{_WORDED})[ \t]*\]"
_CITATION = re.compile(_CITATION_PATTERN, re.I)
# As a model is told to write them: "[2]" or "[1, 3]".
_PLAIN_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_PLACEHOLDER = re.compile(
    rf"\[[ \t]*{_WORDS.SOURCE_WORD}[ \t]*:?[ \t]*\]", re.I)
# Where a block of code begins or ends, also inside of a list. A line that has
# more backticks behind the first ones is text with code in it.
_FENCE_LINE = re.compile(
    r"^[ \t]*(`{3,}(?![^\n]*`)|~{3,})([^\n]*)", re.M)
# Code in a line of text. A backtick without a partner begins none.
_CODE_IN_LINE = re.compile(r"(?<!`)(`+)(?!`)[^\n]+?(?<!`)\1(?!`)")
_LABEL = r"(?:[^\[\]\\\n]|\\[^\n]|\[[^\[\]\n]*\])*"
_DESTINATION = r"(?:[^()\\\n]|\\[^\n]|\([^()\n]*\))*"
_DEFINITION = re.compile(rf"^ {{0,3}}\[({_LABEL})\]:[^\n]*", re.M)
# Code and links take precedence over citation-like bracket groups.
_PROSE_TOKEN = re.compile(
    rf"^ {{0,3}}\[{_LABEL}\]:[^\n]*"
    r"|\\[^\n]"
    r"|(?<!`)(?P<ticks>`+)(?!`)[\s\S]*?(?<!`)(?P=ticks)(?!`)"
    rf"|!?\[{_LABEL}\]\({_DESTINATION}\)"
    rf"|(?P<reference>!?\[(?P<label>{_LABEL})\]\[(?P<ref>{_LABEL})\])"
    rf"|(?P<citation>{_CITATION_PATTERN})",
    re.M | re.I,
)


def _prose_blocks(text: str) -> Iterator[tuple[int, str]]:
    """Yield the offsets and text outside ordinary Markdown code fences.

    Parameters
    ----------
    text: str
        Markdown text that may contain backtick or tilde fences.

    Yields
    ------
    tuple[int, str]
        Original offset and one non-fenced text block.

    """

    start = 0
    fence = ""
    for match in _FENCE_LINE.finditer(text):
        marker, tail = match.groups()
        if not fence:
            yield start, text[start:match.start()]
            fence = marker
        elif (marker[0] == fence[0] and len(marker) >= len(fence)
              and not tail.strip()):
            fence = ""
            start = match.end()
    if not fence:
        yield start, text[start:]


def _prose_parts(text: str) -> Iterator[tuple[int, int]]:
    """Find the parts of a text that are no code.

    Parameters
    ----------
    text: str
        Markdown text with blocks of code, and code in its lines.

    Yields
    ------
    tuple[int, int]
        Start and exclusive end of each part.

    """

    for offset, block in _prose_blocks(text):
        start = offset
        for code in _CODE_IN_LINE.finditer(block):
            yield start, offset + code.start()
            start = offset + code.end()
        yield start, offset + len(block)


def _citation_spans(text: str) -> Iterator[tuple[int, int]]:
    """Find citation-like groups outside protected Markdown syntax.

    Parameters
    ----------
    text: str
        Markdown text to inspect without modifying its original offsets.

    Yields
    ------
    tuple[int, int]
        Start and exclusive end of each prose citation group.

    Notes
    -----
    Plain bracketed numbers are ambiguous with citation syntax. Literal
    numeric expressions should use inline code or escaped brackets. This
    recognizes common Markdown constructs, not a complete Markdown grammar.

    """

    blocks = tuple(_prose_blocks(text))
    definitions = {
        " ".join(label.casefold().split())
        for _, block in blocks for label in _DEFINITION.findall(block)
    }
    for offset, block in blocks:
        for match in _PROSE_TOKEN.finditer(block):
            token = match.group()
            if match.group("citation"):
                label = " ".join(token[1:-1].casefold().split())
                if label not in definitions:
                    yield offset + match.start(), offset + match.end()
            elif match.group("reference"):
                # Adjacent citations are not reference links unless a
                # reference definition establishes that interpretation.
                label, target = match.group("label", "ref")
                if (token.startswith("!") or
                        " ".join(target.casefold().split()) in definitions):
                    continue
                if (_CITATION.fullmatch(f"[{label}]") and
                        _CITATION.fullmatch(f"[{target}]")):
                    for group in _CITATION.finditer(token):
                        start = offset + match.start()
                        yield start + group.start(), start + group.end()


def remove_history_citations(text: str) -> str:
    """Remove historical citation groups and unresolved placeholders.

    Parameters
    ----------
    text: str
        Previous assistant text, not the current documentary evidence.

    Returns
    -------
    str
        Model-facing text without historical prose citations. The original
        saved answer and its evidence remain untouched.

    """

    if "[" not in text:
        return text
    parts: list[str] = []
    previous = 0
    for start, end in _citation_spans(text):
        prefix = text[previous:start].rstrip(" \t")
        if (prefix and prefix[-1].isalnum() and end < len(text)
                and text[end].isalnum()):
            prefix += " "
        parts.append(prefix)
        previous = end
    parts.append(text[previous:])
    return "".join(parts)


def cited_numbers(text: str) -> tuple[int | str, ...]:
    """Return the numbers of the passages that an answer cites.

    Parameters
    ----------
    text: str
        Answer without thinking text.

    Returns
    -------
    tuple[int | str, ...]
        The numbers of plain citations such as ``[2]`` and ``[1, 3]``, each
        once, in the order of the text. In code they are none: ``rows[0]`` is
        an index. A number of more than 15 digits stays text, because Python
        limits the conversion of enormous ones; no passage has such a number.

    """

    found: dict[int | str, None] = {}
    for start, end in _prose_parts(text):
        for group in _PLAIN_CITATION.finditer(text, start, end):
            for number in re.findall(r"\d+", group[1]):
                digits = number.lstrip("0") or "0"
                found[digits if len(digits) > 15 else int(digits)] = None
    return tuple(found)


def count_citation_placeholders(text: str) -> int:
    """Count unresolved prose citation placeholders such as ``[source]``.

    Parameters
    ----------
    text: str
        Visible answer text, after any thinking text is excluded.

    Returns
    -------
    int
        Number of placeholder occurrences, not distinct spellings.
        Numbered or worded numbered citations are not placeholders.

    """

    if "[" not in text:
        return 0
    return sum(
        _PLACEHOLDER.fullmatch(text[start:end]) is not None
        for start, end in _citation_spans(text)
    )
