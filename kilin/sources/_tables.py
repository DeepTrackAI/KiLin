"""Write tables as text, and find them again in it.

In the text of a source, a table is a paragraph with a line for each row and
" | " between its cells. The readers for PDFs, Word files and web pages write
their tables with this module. The parts of KíLín that only have the text,
such as the tools, find the rows with it.

Key Features
------------

- **All cells of a row**

    An empty cell stays, so that each value stands below its header.

- **The header in every passage**

    A long table is written in parts that fit into a passage. Each part begins
    with the header, because a passage is read without the ones before it.

- **Only from the text**

    Nothing is saved beside the text. What looks like a table in it is one,
    also in a file that KíLín does not write itself, such as Markdown.

Module Structure
----------------

- ``table_text``

    Write a table.

- ``find_tables``, ``TextTable`` and ``TableRow``

    The tables in a text, with their rows and headers.

- ``with_table_parts``

    Divide a unit at its tables, so that a passage has whole parts of them.

Notes
-----
A cell can have a "|" itself, such as "P(A|B)". Only " | " with spaces is the
end of a cell, so in a cell it is written without them.

Examples
--------
>>> from kilin.sources._tables import find_tables, table_text
>>> text = table_text([["Month", "Mean"], ["May", "7.9"], ["June", ""]])
>>> text.splitlines()
['Month | Mean', 'May | 7.9', 'June |']
>>> [(row.text, row.header) for row in find_tables(text)[0].rows[1:]]
[('May | 7.9', 'Month | Mean'), ('June |', 'Month | Mean')]

"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
import re
from typing import Final

from kilin.languages import DOCUMENTS
from kilin.sources.sources import SourceUnit

__all__ = [
    "TableRow", "TextTable", "find_tables", "table_text", "with_table_parts",
]

_WORDS: Final = DOCUMENTS.papers

_SEPARATOR: Final[str] = " | "
# How a row begins or ends with an empty cell, in a line without spaces at
# its ends.
_EMPTY_FIRST: Final[str] = "| "
_EMPTY_LAST: Final[str] = " |"
# A sign inside of a cell, with the spaces that would make it the end of one.
_BAR: Final[re.Pattern[str]] = re.compile(r"\s*\|\s+|\s+\|")
# The line below the header of a Markdown table has only these signs:
# "| --- | :-: |".
_MARKDOWN_RULE: Final[frozenset[str]] = frozenset("|:- \t\n")
_DIGIT: Final[re.Pattern[str]] = re.compile(r"\d")
_MAX_HEADER_ROWS: Final[int] = 3
# Two lines with one " | " each are more often a formula such as "P(x | y)".
_FEWEST_CELLS: Final[int] = 6
# The end of the caption that is repeated above a further part of a table.
_SHORTENED: Final[str] = " …"
_TITLE_CHARACTERS: Final[int] = 90
# The size of a text in tokens, estimated as many models count: each digit and
# sign is one token, and so are five letters.
_TOKEN: Final[re.Pattern[str]] = re.compile(r"\d|[^\w\s]|[^\W\d_]{1,5}|_")
# A passage has 700 tokens at most. A part of a table stays below that, with
# room for its caption and for a wrong estimate.
_PART_TOKENS: Final[int] = 600
_CAPTION_TOKENS: Final[int] = 200
# The rows of one group stay together if they fill at most this part of it.
_GROUP_SHARE: Final[float] = 0.4
# A paragraph right above a table that is shorter is taken for its caption, and
# one right below it for its note.
_ABOVE_TOKENS: Final[int] = 260
_NOTE_TOKENS: Final[int] = 200
_SHORT_NOTE_TOKENS: Final[int] = 15
# A shorter text, such as a page number, is no part of its own.
_SMALLEST_PART: Final[int] = 40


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


def table_text(rows: Sequence[Sequence[str]], title: str = "") -> str:
    """Write a table row by row.

    Parameters
    ----------
    rows: Sequence[Sequence[str]]
        The cells of each row, the header first.
    title: str, optional
        The caption of the table, which the caller writes itself. Defaults to
        none.

    Returns
    -------
    str
        A line for each row that has text. A long table has parts with a blank
        line between them; each further part begins with the start of the
        title, the header, and the heading of the group to which its rows
        belong.

    """

    width = max(map(len, rows), default=0)
    table = [
        [_BAR.sub("|", " ".join(cell.split())) for cell in cells]
        + [""] * (width - len(cells))
        for cells in rows if "".join(cells).strip()
    ]
    lines = [_SEPARATOR.join(cells).rstrip() for cells in table]
    header = lines[:_header_rows(table)]
    above = [_shortened(title), *header] if title.strip() else header
    parts = [list(header)]
    repeated, group = len(header), ""
    size = _tokens(*header) + min(_tokens(title), _CAPTION_TOKENS)
    for cells, line in zip(table[len(header):], lines[len(header):]):
        added = _tokens(line)
        if len(parts[-1]) > repeated and size + added > _PART_TOKENS:
            moved = _rows_to_move(parts[-1], repeated, line)
            again = [group] if group and group != [*moved, line][0] else []
            repeated = len(above) + len(again)
            parts.append([*above, *again, *moved])
            size = _tokens(*parts[-1])
        parts[-1].append(line)
        size += added
        if _is_group_heading(cells):
            group = line
    return "\n\n".join("\n".join(part) for part in parts) + "\n"


def _shortened(title: str) -> str:
    """Return the start of a caption, for a further part of its table.

    Parameters
    ----------
    title: str
        The caption.

    Returns
    -------
    str
        Its first words with "…" behind them, also if these are all.

    """

    words = " ".join(title.split())
    if len(words) > _TITLE_CHARACTERS:
        words = words[:_TITLE_CHARACTERS + 1].rsplit(" ", 1)[0]
    return words[:_TITLE_CHARACTERS] + _SHORTENED


def _rows_to_move(part: list[str], repeated: int, line: str) -> list[str]:
    """Take rows out of a full part that belong to the next row.

    Parameters
    ----------
    part: list[str]
        The rows of the part. Those to move are removed from it.
    repeated: int
        How many of its first lines also stand in other parts.
    line: str
        The row that does not fit into the part.

    Returns
    -------
    list[str]
        The last row with a name and those after it, if the next row has no
        name in its first cell. Nothing if they are many.

    """

    if not line.startswith(_EMPTY_LAST):
        return []
    named = next((
        index for index in range(len(part) - 1, repeated, -1)
        if not part[index].startswith(_EMPTY_LAST)
    ), None)
    if named is None or (
        _tokens(*part[named:]) >= _GROUP_SHARE * _PART_TOKENS
    ):
        return []
    moved = part[named:]
    del part[named:]
    return moved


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


def with_table_parts(unit: SourceUnit) -> SourceUnit:
    """Divide a unit that has tables into parts for passages.

    Parameters
    ----------
    unit: SourceUnit
        A page of a PDF, or a section of a Word file or a web page.

    Returns
    -------
    SourceUnit
        The unit. If it has a table, its ``children`` are a table with its
        caption and its note, each further part of a long table, and the text
        between them. The chunker uses them if the unit is too long.

    """

    starts = [start for start, _ in _parts(unit.text)]
    if len(starts) < 2:
        return unit
    children = []
    line = unit.start_line
    # A part goes up to the next one. If the empty line between them belonged
    # to none, the tools would not join a sentence that goes on after it.
    for start, end in pairwise([0, *starts[1:], len(unit.text)]):
        text = unit.text[start:end]
        lines = len(text.splitlines())
        children.append(replace(
            unit, text=text, start_line=line, end_line=line + lines - 1,
        ))
        line += lines
    return replace(unit, children=tuple(children))


def _parts(text: str) -> list[tuple[int, int]]:
    """Divide a text at its tables.

    Parameters
    ----------
    text: str
        Text of a unit.

    Returns
    -------
    list[tuple[int, int]]
        Start and end of each part. Empty without a table.

    """

    tables = {table.end: table for table in find_tables(text)}
    parts: list[tuple[int, int]] = []
    # Paragraphs since the last table, without its note.
    between: list[tuple[int, int]] = []
    below_table = False
    for start, end in _paragraphs(text):
        table = tables.get(end)
        if table is None:
            if below_table and _is_note(text, parts[-1][0], start, end):
                parts[-1] = (parts[-1][0], end)
            else:
                between.append((start, end))
            below_table = False
            continue
        if (
            between and table.start == table.rows[0].start
            and _tokens(text[slice(*between[-1])]) < _ABOVE_TOKENS
        ):
            # The caption. A further part begins with its start instead.
            start = between.pop()[0]
        if between:
            parts.append((between[0][0], between[-1][1]))
        parts.append((start, end))
        between = []
        below_table = True
    if parts and between:
        parts.append((between[0][0], between[-1][1]))
    return _without_small_parts(text, parts)


def _is_note(text: str, table: int, start: int, end: int) -> bool:
    """Tell whether a paragraph right below a table is its note.

    Parameters
    ----------
    text: str
        Text of a unit.
    table: int
        Start of the part with the table.
    start: int
        Start of the paragraph.
    end: int
        Its end.

    Returns
    -------
    bool
        True for a short text, unless it is only a few words such as a page
        number, the caption of the next table, or too much for the passage
        of the table.

    """

    note = text[start:end]
    size = _tokens(note)
    return (
        size <= _NOTE_TOKENS
        and (size > _SHORT_NOTE_TOKENS or note.rstrip().endswith((".", ")")))
        and not _WORDS.TABLE_CAPTION.match(note)
        and _tokens(text[table:end]) <= _PART_TOKENS
    )


def _without_small_parts(
    text: str, parts: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Join small parts, such as a page number, with the one beside them.

    Parameters
    ----------
    text: str
        Text of a unit.
    parts: list[tuple[int, int]]
        Start and end of each part.

    Returns
    -------
    list[tuple[int, int]]
        The parts. A small one belongs to the part before it if both fit into
        a passage, and otherwise to the next one.

    """

    index = 0
    while len(parts) > 1 and index < len(parts):
        start, end = parts[index]
        if _tokens(text[start:end]) >= _SMALLEST_PART:
            index += 1
            continue
        last = index == len(parts) - 1
        if index and (
            last or _tokens(text[parts[index - 1][0]:end]) <= _PART_TOKENS
        ):
            parts[index - 1] = (parts[index - 1][0], end)
        else:
            parts[index + 1] = (start, parts[index + 1][1])
        del parts[index]
    return parts


def _tokens(*texts: str) -> int:
    """Estimate the size of texts in tokens.

    Parameters
    ----------
    *texts: str
        Texts, such as the rows of a table.

    Returns
    -------
    int
        The number of tokens.

    """

    return sum(len(_TOKEN.findall(text)) for text in texts)
