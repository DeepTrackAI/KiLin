"""Find the tables in the text of a source.

In the text of a source, a table is a paragraph with a line for each row and
" | " between its cells. The parts of KíLín that only have the text, such as
the tools, find the rows with this module.

Key Features
------------

- **Rows with their header**

    Each row has the header of its columns and the heading of its group,
    because a tool can show it without the rows above.

- **Only from the text**

    Nothing is saved beside the text. What looks like a table in it is one,
    also in a file that KíLín does not write itself, such as Markdown.

Module Structure
----------------

- ``find_tables``, ``TextTable`` and ``TableRow``

    The tables in a text, with their rows and headers.

Examples
--------
>>> from kilin.sources._tables import find_tables
>>> table, = find_tables("Month | Mean\\nMay | 7.9\\nJune |")
>>> [(row.text, row.header) for row in table.rows[1:]]
[('May | 7.9', 'Month | Mean'), ('June |', 'Month | Mean')]

"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import accumulate
import re
from typing import Final

__all__ = ["TableRow", "TextTable", "find_tables"]

_SEPARATOR: Final[str] = " | "
# How a row begins or ends with an empty cell, in a line without spaces at
# its ends.
_EMPTY_FIRST: Final[str] = "| "
_EMPTY_LAST: Final[str] = " |"
# The line below the header of a Markdown table has only these signs:
# "| --- | :-: |".
_MARKDOWN_RULE: Final[frozenset[str]] = frozenset("|:- \t\n")
_DIGIT: Final[re.Pattern[str]] = re.compile(r"\d")
_MAX_HEADER_ROWS: Final[int] = 3
# Two lines with one " | " each are more often a formula such as "P(x | y)".
_FEWEST_CELLS: Final[int] = 6
# The end of the caption that is repeated above a further part of a table.
_SHORTENED: Final[str] = " …"


@dataclass(frozen=True, slots=True)
class TableRow:
    """A row of a table in a text.

    Attributes
    ----------
    start: int
        Place of its line in the text.
    text: str
        Its cells, as they stand there.
    header: str
        The header of the table on one line, with the heading of the group to
        which the row belongs. Empty for the header itself, and if the text
        does not show which row is the header.

    """

    start: int
    text: str
    header: str


@dataclass(frozen=True, slots=True)
class TextTable:
    """A table in a text, or the part of one that stands there.

    Attributes
    ----------
    start: int
        Place of its first line in the text. For a further part of a long
        table, this is the line with the start of the caption.
    end: int
        Place after its last line.
    rows: tuple[TableRow, ...]
        Its rows, those of the header first.

    """

    start: int
    end: int
    rows: tuple[TableRow, ...]


def find_tables(text: str) -> list[TextTable]:
    """Find the tables in the text of a source.

    Parameters
    ----------
    text: str
        The text, or a passage of it.

    Returns
    -------
    list[TextTable]
        The tables in their order. A table has at least two rows with the same
        number of cells, six cells in all, and nothing below them in their
        paragraph. One line alone can also be the head of a page: "Nature |
        Vol 123".

    """

    found: list[TextTable] = []
    if "|" not in text:
        return found
    for start, end in _paragraphs(text):
        lines = text[start:end].splitlines(keepends=True)
        first, rows = _markdown_rows(lines) or _own_rows(lines)
        if len(rows) < 2:
            continue
        if first == 1 and lines[0].rstrip().endswith(_SHORTENED):
            first = 0
        places = [*accumulate(map(len, lines), initial=start)]
        found.append(TextTable(places[first], end, tuple(
            TableRow(places[index], lines[index].strip(), header)
            for index, header in rows
        )))
    return found


def _markdown_rows(
    lines: Sequence[str],
) -> tuple[int, list[tuple[int, str]]] | None:
    """Find the rows of a Markdown table in a paragraph.

    Parameters
    ----------
    lines: Sequence[str]
        The lines of the paragraph.

    Returns
    -------
    tuple[int, list[tuple[int, str]]] | None
        Position of the first line of the table, and position and header of
        each row. A passage can begin inside of a table; then the header is
        not known. None if this is no Markdown table.

    """

    first = next(
        (index for index, line in enumerate(lines) if "|" in line), len(lines)
    )
    rule = "".join(lines[first + 1:first + 2])
    if "|" in rule and "-" in rule and _MARKDOWN_RULE.issuperset(rule):
        header = lines[first].strip()
        return first, [(first, ""), *(
            (index, header) for index in range(first + 2, len(lines))
        )]
    if all(
        line.startswith("|") and line.rstrip().endswith("|") for line in lines
    ):
        return 0, [(index, "") for index in range(len(lines))]
    return None


def _own_rows(lines: Sequence[str]) -> tuple[int, list[tuple[int, str]]]:
    """Find the rows of a table as KíLín writes it in a paragraph.

    Parameters
    ----------
    lines: Sequence[str]
        The lines of the paragraph.

    Returns
    -------
    tuple[int, list[tuple[int, str]]]
        Position of the first line of the table, and position and header of
        each row. No rows if this is no table.

    """

    table = [_cells(line) for line in lines]
    first = len(table)
    while first and len(table[first - 1]) == len(table[-1]) > 1:
        first -= 1
    rows = table[first:]
    if len(rows) < 2 or len(rows) * len(rows[0]) < _FEWEST_CELLS:
        return first, []
    count = _header_rows(rows)
    header = " / ".join(line.strip() for line in lines[first:first + count])
    if len(rows[0]) == 2 and (
        _DIGIT.search(rows[0][1])
        or not any(_DIGIT.search(cells[1]) for cells in rows[1:])
    ):
        # Its first row can already be a name and its value.
        count, header = 0, ""
    found = [(first + index, "") for index in range(count)]
    group = ""
    for index, cells in enumerate(rows[count:], start=first + count):
        if _is_group_heading(cells):
            found.append((index, header))
            group = cells[0]
        else:
            found.append((index, " / ".join(filter(None, (header, group)))))
    return first, found


def _cells(line: str) -> list[str]:
    """Divide a line of text into the cells of a row.

    Parameters
    ----------
    line: str
        One line.

    Returns
    -------
    list[str]
        The cells; only one if this is no row. KíLín writes one space on both
        sides of a "|". Authors who are listed with it can have two.

    """

    text = line.strip()
    if text.startswith(_EMPTY_FIRST):
        text = f" {text}"
    if text.endswith(_EMPTY_LAST):
        text = f"{text} "
    cells = text.split(_SEPARATOR)
    return cells if all(cell == cell.strip() for cell in cells) else [text]


def _header_rows(rows: Sequence[Sequence[str]]) -> int:
    """Count the rows of a table that are its header.

    Parameters
    ----------
    rows: Sequence[Sequence[str]]
        The cells of its first rows.

    Returns
    -------
    int
        The number of rows above the first one that mostly has numbers, at
        most three; 1 if there is no such row.

    """

    count = 1
    for number, cells in enumerate(rows[1:_MAX_HEADER_ROWS + 1], start=1):
        values = [cell for cell in cells[1:] if cell]
        numbers = sum(bool(_DIGIT.search(value)) for value in values)
        if values and numbers >= len(values) / 2:
            count = number
            break
    # The heading of the first group stands below the header.
    while count > 1 and _is_group_heading(rows[count - 1]):
        count -= 1
    return count


def _is_group_heading(cells: Sequence[str]) -> bool:
    """Tell whether a row only names the rows below it, such as "Women".

    Parameters
    ----------
    cells: Sequence[str]
        The cells of the row.

    Returns
    -------
    bool
        True if only the first cell has text.

    """

    return bool(cells[0]) and not any(cells[1:])


def _paragraphs(text: str) -> Iterator[tuple[int, int]]:
    """Find the lines of a text that have no blank line between them.

    Parameters
    ----------
    text: str
        Text of a unit or a passage.

    Yields
    ------
    tuple[int, int]
        Start and end of a paragraph, with the end of its last line.

    """

    start = place = 0
    inside = False
    for line in text.splitlines(keepends=True):
        if bool(line.strip()) != inside:
            if inside:
                yield start, place
            start, inside = place, not inside
        place += len(line)
    if inside:
        yield start, place
