"""Partition Markdown text at ATX-style heading lines.

Heading lines beginning with one to six hash characters define successive
flat sections. The text before the first heading is preserved separately.
Headings inside backtick or tilde code fences are ignored. This lightweight
implementation does not parse nested Markdown structure or setext headings.

Key Features
------------

- **Heading sections**

    Attach recognized heading text to section provenance.

- **Original coordinates**

    Keep inclusive source-file line ranges and original section text.

Module Structure
----------------

- ``extract_source_units``

    Return natural units from one Markdown source file.

- ``markdown_headings``

    The ATX headings outside code fences, with their level.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".md"])
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

"""

from __future__ import annotations

import re
from typing import Final

from kilin.sources.sources import SourceFile, SourceUnit, _marked_units

__all__ = [
    "extract_source_units",
    "markdown_headings",
]

MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Hashes that close a heading stand after a space, unlike the one of "C#".
_CLOSING_HASHES = re.compile(r"(?:^|\s+)#+$")
_FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")
# Word files and web pages become Markdown text: the blank line between two
# blocks, the mark between two cells of a table row, and how a line begins that
# would start a heading or a code fence.
_BLOCK_SEPARATOR: Final[str] = "\n\n"
_CELL_SEPARATOR: Final[str] = " | "
_MARKUP: Final[re.Pattern[str]] = re.compile(r"^(?:#|```|~~~)")


def _plain_line(line: str) -> str:
    """Escape a line of text that would start a heading or a code fence.

    Parameters
    ----------
    line: str
        One line of a paragraph or a table.

    Returns
    -------
    str
        The line, with a backslash in front if it begins with ``#`` or a
        fence.

    """

    return f"\\{line}" if _MARKUP.match(line) else line


def _markdown_headings(lines: list[str]) -> list[tuple[int, str]]:
    """Find ATX headings outside backtick and tilde code fences.

    Parameters
    ----------
    lines: list[str]
        Markdown source lines, retaining line endings where available.

    Returns
    -------
    list[tuple[int, str]]
        One-based line numbers and normalized heading titles.

    Notes
    -----
    Fences may be indented by up to three spaces. A closing fence must use
    the opening character at least as many times, with only trailing spaces.
    Backtick fence info strings cannot contain backticks. A heading is one
    to six hashes at the start of a line, a space and a title. More hashes
    can close it after another space; they do not belong to the title.

    """

    headings: list[tuple[int, str]] = []
    fence: str | None = None
    for line_number, source_line in enumerate(lines, start=1):
        line = source_line.rstrip("\r\n")
        if fence is not None:
            closing = _FENCE_CLOSE.match(line)
            if (
                closing is not None
                and closing.group(1)[0] == fence[0]
                and len(closing.group(1)) >= len(fence)
            ):
                fence = None
            continue

        opening = _FENCE_OPEN.match(line)
        if opening is not None:
            marker = opening.group(1)
            if marker[0] != "`" or "`" not in opening.group(2):
                fence = marker
                continue

        match = MARKDOWN_HEADING.match(line)
        if match is not None:
            title = _CLOSING_HASHES.sub("", match.group(2)).strip()
            headings.append((line_number, title))

    return headings


def markdown_headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """Return the ATX headings of Markdown text, with their level.

    Parameters
    ----------
    lines: list[str]
        Markdown source lines.

    Returns
    -------
    list[tuple[int, int, str]]
        One-based line, level (the number of ``#``, 1 to 6) and title of
        each heading outside code fences, in order.

    """

    return [
        (number, len(match.group(1)), title)
        for number, title in _markdown_headings(lines)
        if (match := MARKDOWN_HEADING.match(lines[number - 1].rstrip("\r\n")))
    ]


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return natural units from one Markdown source file.

    Parameters
    ----------
    source_file: SourceFile
        Source file converted to text.

    Returns
    -------
    list[SourceUnit]
        Natural units in source order.

    """

    lines = source_file.text.splitlines(keepends=True)
    return _marked_units(source_file.path, lines, [
        (line, {"kind": "markdown_section", "section": title})
        for line, title in _markdown_headings(lines)
    ], {"kind": "markdown_preamble"})
