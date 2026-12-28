"""Read the rows of a table on a page of a PDF.

``_pdf_tables`` says where a table can stand, and this module reads it there:
the header as one row, and each row as one line, also if its cells have several
lines of print.

Key Features
------------

- **Nothing in doubt**

    Text that is no table, or a table whose columns or rows are not clear, is
    refused. Its text then stays as it is.

- **Headings over several columns**

    A heading that belongs to several columns stands in each of them.

- **Rows of several lines**

    Printed lines, the distance of the lines and empty cells tell whether a
    line of print begins a new row.

Module Structure
----------------

- ``read_table``, ``TableOnPage`` and ``UnclearTableError``

    A table, or the reason why there is none.

- ``cell_text`` and ``words_text``

    Words of a page as text.

- ``is_number``

    Whether a cell is a short number.

Examples
--------
>>> from kilin.sources.extensions._pdf_table_rows import cell_text
>>> cell_text([])
''

"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
import re
from statistics import median
from typing import Final, NamedTuple

from kilin.sources.extensions._pdf_columns import (
    Columns, Line, base, find_strips, pieces, print_lines, span,
)
from kilin.sources.extensions._pdf_print import (
    Box, PrintedPage, Rule, Word, area_ends,
)

__all__ = [
    "MixedCellsError", "TableOnPage", "UnclearTableError", "cell_text",
    "is_number", "read_table", "words_text",
]

# Numbers as they stand in cells: "−0.35", "<0.001**".
_NUMBER: Final[re.Pattern[str]] = re.compile(r"[-−–+<>=(±~]*\d")
_DECIMAL: Final[re.Pattern[str]] = re.compile(
    r"[-−–<>]?\d*[.·]\d+[*%†‡§]*$"
)
_IN_BRACKETS: Final[re.Pattern[str]] = re.compile(r"\([^()]*\d[^()]*\)")
_LONGEST_NUMBER: Final[int] = 24
_DIGITS_OF_NUMBER: Final[float] = 0.3
# A word or a range that goes on in the next line without a space.
_DIVIDED: Final[re.Pattern[str]] = re.compile(r"\S[-–]$")
# The text of a cell goes on in the next line if it ends or begins so.
_OPEN_ENDS: Final[tuple[str, ...]] = ("–", "-", "−", "±", ",", "(", "to")
# "[11C]PiB" is a name, not the interval of a value.
_BEGINS_INSIDE: Final[re.Pattern[str]] = re.compile(
    r"[(±]|\[(?![^\]]*\]\w)"
)
# A name also goes on with a whole line in brackets, or with a small letter, if
# less than this part of the names in the table begins so. Other texts of the
# line have to stand below a few words then.
_IN_ONE_BRACKET: Final[re.Pattern[str]] = re.compile(r"\([^()]{3,}\)$")
_SMALL_LETTERS: Final[re.Pattern[str]] = re.compile(r"[a-z]{3}")
_MOST_SMALL: Final[float] = 0.25
_FEW_WORDS: Final[int] = 3

# What is no table. The parts are those of its words, lines and width.
_FEWEST_WORDS: Final[int] = 6
_MOST_LETTERS: Final[float] = 0.5
_MOST_FORMULAS: Final[float] = 0.05
_FEWEST_LINES_OF_TEXT: Final[int] = 5
_LONG_PIECE: Final[float] = 0.3
_FULL_LINE: Final[float] = 0.7
_MOST_FULL_LINES: Final[float] = 0.4
_FILLED_ROWS: Final[float] = 0.45
_MOST_DOUBLED: Final[float] = 0.05

# A word belongs to a table if its middle is at most this far outside, in
# points.
_BESIDE: Final[float] = 4
_ABOVE: Final[float] = 1
# A printed line or a shaded area divides a table if it has this part of its
# width. An area that is higher than half of the table is its background.
_WHOLE_WIDTH: Final[float] = 0.85
_BACKGROUND: Final[float] = 0.5
# A line at these heights over the foot of the letters goes through them.
_THROUGH_LETTERS: Final[tuple[float, float]] = (0.05, 0.6)
_MOST_HEADER_LINES: Final[int] = 9
_MORE_HEADER_LINES: Final[int] = 4
# Lines of the header can stand up to these points above the first line.
_HIGHEST_HEADER: Final[float] = 60
_HEADER_DISTANCE: Final[float] = 2.4
_NOTE_DISTANCE: Final[float] = 1.6

# Smaller letters are raised or lowered.
_SMALL: Final[float] = 0.85
# Words with less space between them, as a part of their size, are written
# together.
_NO_SPACE: Final[float] = 0.12
_ONE_OVER_THE_OTHER: Final[float] = 0.35
_ANOTHER_NUMBER: Final[float] = 0.3
_ONE_CELL: Final[float] = 0.55
_ONE_HEADING: Final[float] = 0.9

# Two lines are far apart if their distance is this much larger than that of
# lines inside of a cell. The second number is in points.
_FAR: Final[tuple[float, float]] = (1.22, 0.5)
_USUAL_DISTANCE: Final[float] = 0.2
_INDENTED: Final[float] = 0.5

# A short line below a heading shows its columns. It is shorter than this part
# of the table; the other numbers are points.
_SHORT_RULE: Final[float] = 0.85
_BESIDE_RULE: Final[float] = 6
_SHORTER_THAN_HEADING: Final[float] = 8
_SHORTEST_HEADING_RULE: Final[float] = 12
_BELOW_RULE: Final[float] = 0.4
# A heading that has its middle over several columns.
_MIDDLE: Final[tuple[float, float]] = (6, 0.12)
_SAME_MIDDLE: Final[float] = 3
_SAME_START: Final[float] = 2

Cells = list[Line]


class UnclearTableError(Exception):
    """Say why a part of a page is not read as a table."""


class MixedCellsError(UnclearTableError):
    """Say that the cells of a table cannot be told apart."""


@dataclass(frozen=True, slots=True)
class TableOnPage:
    """A table that was read.

    Attributes
    ----------
    rows: list[list[str]]
        The text of its cells, the header first.
    words: frozenset[Word]
        The words of the page that belong to it.
    size: int
        How many cells stand beside another one. Of two ways to read the same
        place, the one with more is better.
    is_complete: bool
        Whether it begins with a line without numbers, such as a header, and
        most of its rows have numbers.

    """

    rows: list[list[str]]
    words: frozenset[Word]
    size: int
    is_complete: bool


class _TableLine(NamedTuple):
    """A line of print in a table.

    Attributes
    ----------
    words: list[Word]
        Its words.
    cells: list[list[Word]]
        The words in each column.
    one_text: bool
        Whether it is one text over several columns, such as a heading.
    part: int
        Number of the part of the table between two printed lines.

    """

    words: Line
    cells: Cells
    one_text: bool
    part: int

    def filled(self) -> int:
        """Count the cells with text.

        Returns
        -------
        int
            Their number.

        """

        return sum(map(bool, self.cells))


def words_text(words: Iterable[Word]) -> str:
    """Write words with a space where the print has one.

    Parameters
    ----------
    words: Iterable[Word]
        Words of a line.

    Returns
    -------
    str
        Their text. Of a raised and a lowered number over each other, the
        raised one comes first.

    """

    line = list(words)
    largest = max((word.size for word in line), default=0)
    for index in range(len(line) - 1):
        one, other = line[index:index + 2]
        width = min(one.x1 - one.x0, other.x1 - other.x0)
        if (
            max(one.size, other.size) < _SMALL * largest
            and min(one.x1, other.x1) - max(one.x0, other.x0)
            > _ONE_OVER_THE_OTHER * width
            and _NUMBER.match(one.text) and _NUMBER.match(other.text)
        ):
            if other.base > one.base:
                one, other = other, one
            end = max(one.x1, other.x1)
            line[index:index + 2] = [
                one._replace(x1=min(one.x0, other.x0)),
                other._replace(x0=end, x1=end),
            ]
    text = "".join(word.text for word in line[:1])
    for one, other in pairwise(line):
        if other.x0 - one.x1 > _NO_SPACE * max(one.size, other.size):
            text += " "
        text += other.text
    return text


def cell_text(lines: Iterable[str]) -> str:
    """Write the text of a cell or a heading on one line.

    Parameters
    ----------
    lines: Iterable[str]
        Its lines of print.

    Returns
    -------
    str
        The text. No space is added after a "-" or "–" that ends a line, as in
        "dose-response" or "0.1–0.3".

    """

    text = ""
    for line in filter(None, lines):
        gap = "" if not text or _DIVIDED.search(text) else " "
        text = f"{text}{gap}{line}"
    return text


def is_number(words: Iterable[Word]) -> bool:
    """Tell whether a cell is a short number, such as "69.4 (9.0)".

    Parameters
    ----------
    words: Iterable[Word]
        The words of the cell.

    Returns
    -------
    bool
        True if a good part of its few characters are digits.

    """

    text = "".join(word.text for word in words)
    digits = sum(character.isdigit() for character in text)
    return (
        0 < len(text) <= _LONGEST_NUMBER
        and digits >= _DIGITS_OF_NUMBER * len(text)
    )


def read_table(
    page: PrintedPage, frame: Box, words: Sequence[Word],
    roof: float | None = None,
) -> TableOnPage:
    """Read the table that stands in a frame.

    Parameters
    ----------
    page: PrintedPage
        The page.
    frame: Box
        Where the table stands.
    words: Sequence[Word]
        The words of the page without those of the caption.
    roof: float | None, optional
        If the frame stands below its caption, the lower end of the caption:
        the header can stand between them. Defaults to None.

    Returns
    -------
    TableOnPage
        The rows and the words of the table.

    Raises
    ------
    UnclearTableError
        If this is no table, or its columns or rows are not clear.

    """

    nearby = [
        word for word in words
        if frame.x0 - _BESIDE <= (word.x0 + word.x1) / 2 <= frame.x1 + _BESIDE
    ]
    inside = [
        word for word in nearby
        if frame.y0 - _ABOVE <= word.middle <= frame.y1 + _ABOVE
    ]
    if len(inside) < _FEWEST_WORDS:
        raise UnclearTableError("few words")
    size = median(word.size for word in inside)
    lines = print_lines(inside)
    _check_text(inside, lines, frame.x1 - frame.x0)
    _check_sides(inside, words)
    above = [] if roof is None else [
        word for word in nearby if frame.y1 + _ABOVE < word.middle
        < min(frame.y1 + _HIGHEST_HEADER, roof)
    ]
    # Lines of a wider table above this one can be a part of the frame.
    start = min(word.x0 for word in [*inside, *above])
    end = max(word.x1 for word in [*inside, *above])
    if end - start < _WHOLE_WIDTH * (frame.x1 - frame.x0):
        frame = frame._replace(x0=start - _BESIDE, x1=end + _BESIDE)

    parts = _parts(page, frame, lines, size)
    titled = len(parts) > 1 and len(parts[0]) <= min(
        _MOST_HEADER_LINES, sum(map(len, parts[1:])) + _MORE_HEADER_LINES
    ) and not _are_rows(parts[0])
    rows = [line for part in parts[titled:] for line in part]
    bounds = (frame.x0, frame.x1)
    strips = find_strips(
        rows, parts[0] if len(parts) > 1 else [], bounds, size,
        page.uprights, (frame.y0, frame.y1),
    )
    if not strips:
        raise UnclearTableError("no columns")
    columns = Columns(strips, bounds, size, rows)
    header = _header_above(columns, print_lines(above), frame.y1)
    drawn = bool(header)
    if not header and titled:
        header, parts = parts[0], parts[1:]
        drawn = any(
            base(parts[0][0]) < rule.y < base(header[-1]) and rule.x1 - rule.x0
            > _WHOLE_WIDTH * (frame.x1 - frame.x0) and rule.x0 < start + size
            for rule in page.rules
        )
    if not drawn:
        # No line stands below the header, or only the edge of a shaded area,
        # which can also go through it, or a line without the first column,
        # below the headings of groups.
        header, parts = _whole_header(columns, header, parts)
    body = _without_notes(_useful_parts([
        _TableLine(line, *columns.cells(line), number)
        for number, part in enumerate(parts) for line in part
    ]), columns)
    if len(body) < (1 if header and columns.count > 2 else 2):
        raise UnclearTableError("few rows")

    table = _Rows(body, columns).texts()
    filled = [sum(map(bool, row)) for row in table]
    fewest = 1 if len(filled) == 1 and filled[0] > 2 else 2
    if sum(cells >= 2 for cells in filled) < max(
        fewest, _FILLED_ROWS * len(filled)
    ):
        raise UnclearTableError("few cells")
    if header:
        floor = base(body[0].words) + 0.5 * size
        table.insert(0, _Header(header, columns, page.pieces, floor).texts())
    beside = [
        *(sum(map(bool, columns.cells(line)[0])) for line in header),
        *(line.filled() for line in body),
    ]
    first = columns.cells(header[0])[0] if header else body[0].cells
    with_numbers = sum(any(map(is_number, line.cells)) for line in body)
    return TableOnPage(
        table,
        frozenset(word for line in header for word in line).union(
            word for line in body for word in line.words
        ),
        sum(max(0, cells - 1) for cells in beside),
        not any(map(is_number, first)) and with_numbers > 0.5 * len(body),
    )


def _check_text(words: Sequence[Word], lines: Sequence[Line],
                width: float) -> None:
    """Refuse text that is certainly no table.

    Parameters
    ----------
    words: Sequence[Word]
        The words in the frame.
    lines: Sequence[list[Word]]
        The same as lines of print.
    width: float
        Width of the frame.

    Raises
    ------
    UnclearTableError
        For text that is printed upwards, formulas and running text.

    """

    letters = sum(
        len(word.text) == 1 and word.text.isalpha() for word in words
    )
    if letters > _MOST_LETTERS * len(words):
        raise UnclearTableError("turned text")
    if sum(map(_has_words_over_each_other, lines)) > max(
        2, _MOST_FORMULAS * len(lines)
    ):
        raise MixedCellsError("formulas")
    full = 0
    for line in lines:
        # A line of running text in two columns has two long pieces.
        widths: dict[int, list[Word]] = {}
        for word in line:
            widths.setdefault(word.line, []).append(word)
        long = [span(piece)[1] - span(piece)[0] for piece in widths.values()]
        full += min(long) > _LONG_PIECE * width and (
            sum(long) > _FULL_LINE * width
        )
    if len(lines) >= _FEWEST_LINES_OF_TEXT and (
        full > _MOST_FULL_LINES * len(lines)
    ):
        raise UnclearTableError("running text")


def _check_sides(inside: Sequence[Word], words: Iterable[Word]) -> None:
    """Refuse a frame whose side goes through a cell.

    Parameters
    ----------
    inside: Sequence[Word]
        The words in the frame.
    words: Iterable[Word]
        All words around it.

    Raises
    ------
    UnclearTableError
        If the next word of a cell is outside.

    """

    lines = {(word.line, word.place): word for word in words}
    for word in inside:
        del lines[word.line, word.place]
    for word in inside:
        for step in (-1, 1):
            other = lines.get((word.line, word.place + step))
            if other is not None and max(
                word.x0 - other.x1, other.x0 - word.x1
            ) < _ONE_CELL * word.size:
                raise UnclearTableError("cut at the side")


def _has_words_over_each_other(line: Line) -> bool:
    """Tell whether words of a line stand over each other, as in formulas.

    Parameters
    ----------
    line: list[Word]
        A line of print.

    Returns
    -------
    bool
        True if they do. A raised sign over a lowered one does not count.

    """

    largest = max(word.size for word in line)
    return any(
        min(one.x1, other.x1) - other.x0
        > _ONE_OVER_THE_OTHER * min(one.x1 - one.x0, other.x1 - other.x0)
        and max(one.size, other.size) >= _SMALL * largest
        for one, other in pairwise(line)
    )


def _parts(
    page: PrintedPage, frame: Box, lines: Sequence[Line], size: float,
) -> list[list[Line]]:
    """Divide the lines of a table at the printed lines between them.

    Parameters
    ----------
    page: PrintedPage
        The page.
    frame: Box
        Where the table stands.
    lines: Sequence[list[Word]]
        Its lines of print.
    size: float
        Usual size of its letters.

    Returns
    -------
    list[list[list[Word]]]
        The lines between two printed lines, or between the edges of shaded
        rows, that go over the whole width.

    """

    width, height = frame.x1 - frame.x0, frame.y1 - frame.y0

    def is_wide(start: float, end: float) -> bool:
        """Tell whether something goes over the whole width.

        Parameters
        ----------
        start: float
            Its left end.
        end: float
            Its right end.

        Returns
        -------
        bool
            True if almost all of the table is below it.

        """

        inside = min(end, frame.x1) - max(start, frame.x0)
        return inside >= _WHOLE_WIDTH * width

    ends = area_ends(
        area for area in page.areas
        if area.y1 - area.y0 < _BACKGROUND * height
    )
    heights = {
        round(rule.y, 1) for rule in [*page.rules, *ends]
        if is_wide(rule.x0, rule.x1)
    }
    low, high = (part * size for part in _THROUGH_LETTERS)
    borders = [
        border for border in heights
        if frame.y0 + 2 < border < frame.y1 - 2 and not any(
            base(line) + low < border < base(line) + high for line in lines
        )
    ]
    parts: list[list[Line]] = [[]]
    last = None
    for line in lines:
        above = sum(border > base(line) + 1 for border in borders)
        if last is not None and above != last:
            parts.append([])
        parts[-1].append(line)
        last = above
    return parts


def _are_rows(lines: Sequence[Line]) -> bool:
    """Tell whether the first part of a table has rows instead of a header.

    Parameters
    ----------
    lines: Sequence[list[Word]]
        Its lines of print.

    Returns
    -------
    bool
        True if most of its lines, and more than one, have several decimals.

    """

    rows = sum(
        sum(bool(_DECIMAL.match(word.text)) for word in line) > 1
        for line in lines
    )
    return rows > max(1, 0.5 * len(lines))


def _header_above(
    columns: Columns, lines: Sequence[Line], top: float,
) -> list[Line]:
    """Find the lines of a header between a caption and the first line.

    Parameters
    ----------
    columns: Columns
        The columns of the table.
    lines: Sequence[list[Word]]
        The lines of print between them.
    top: float
        Height of the first printed line.

    Returns
    -------
    list[list[Word]]
        The lines of the header. None if no line has text in two columns.

    """

    header: list[Line] = []
    for line in reversed(lines):
        cells, one_text = columns.cells(line)
        filled = [column for column, words in enumerate(cells) if words]
        far = _HEADER_DISTANCE * max(columns.size, line[0].size)
        if base(line) - top > far or one_text or filled in ([], [0]):
            break
        header.insert(0, line)
        top = base(line)
    if any(sum(map(bool, columns.cells(line)[0])) > 1 for line in header):
        return header
    return []


def _whole_header(
    columns: Columns, header: list[Line], parts: list[list[Line]],
) -> tuple[list[Line], list[list[Line]]]:
    """Add the lines to a header that belong to it, but stand below its end.

    Parameters
    ----------
    columns: Columns
        The columns of the table.
    header: list[list[Word]]
        The lines of the header that were found.
    parts: list[list[list[Word]]]
        The other lines of the table, in parts.

    Returns
    -------
    tuple[list[list[Word]], list[list[list[Word]]]]
        The header and the parts. The same as before if it is not clear where
        the header ends.

    """

    cells = [
        columns.cells(line)[0] for part in [header, *parts] for line in part
    ]
    numbers = [
        any(is_number(cell) and not any(
            character.isalpha() for word in cell for character in word.text
        ) for cell in line[1:]) for line in cells
    ]
    full = [
        has_number for line, has_number in zip(cells, numbers)
        if sum(map(bool, line)) > 0.5 * columns.count
    ]
    if sum(full) <= 0.5 * len(full):
        return header, parts
    end = numbers.index(True)
    # The first rows can have a heading of their own.
    while end and not any(cells[end - 1][1:]):
        end -= 1
    # Each line above the last one has no text where the last one has a
    # heading. Otherwise the last one can be a row.
    if not 1 < end <= _MOST_HEADER_LINES or not all(
        any(
            below and not above
            for below, above in zip(cells[end - 1][1:], line[1:])
        ) for line in cells[:end - 1]
    ):
        return header, parts
    more = max(0, end - len(header))
    return [*header, *parts[0][:more]], [parts[0][more:], *parts[1:]]


def _useful_parts(lines: list[_TableLine]) -> list[_TableLine]:
    """Put all lines in one part if each of them has a part of its own.

    Parameters
    ----------
    lines: list[_TableLine]
        All lines below the header.

    Returns
    -------
    list[_TableLine]
        The lines. A printed line or a shaded area for each line of print does
        not divide the rows if many of these lines have no name.

    """

    parts = len({line.part for line in lines})
    unnamed = sum(not line.cells[0] for line in lines)
    if parts > max(2, 0.8 * len(lines)) and unnamed > 0.3 * len(lines):
        return [line._replace(part=0) for line in lines]
    return lines


def _without_notes(
    lines: list[_TableLine], columns: Columns,
) -> list[_TableLine]:
    """Leave out the notes that stand below a table in the same frame.

    Parameters
    ----------
    lines: list[_TableLine]
        All lines below the header.
    columns: Columns
        The columns of the table.

    Returns
    -------
    list[_TableLine]
        The lines up to the last one with text in two columns. Running text
        below a printed line is left out too.

    """

    is_text = [
        line.one_text or _is_running_text(line.words, columns)
        for line in lines
    ]
    end = max((
        index for index, line in enumerate(lines, start=1)
        if not line.one_text and line.filled() > 1
    ), default=0)
    while end > 1 and is_text[end - 1] and any(
        line.part != lines[end - 1].part for line in lines[:end]
    ):
        end -= 1
    # The last cells can have more lines of print. A note is further away.
    nearest = min((
        base(line.words) - base(below.words)
        for line, below in pairwise(lines[:end])
    ), default=0)
    while (
        0 < end < len(lines) and not is_text[end]
        and lines[end].part == lines[end - 1].part
        and base(lines[end - 1].words) - base(lines[end].words)
        < max(1.05 * nearest, _NOTE_DISTANCE * columns.size)
    ):
        end += 1
    return lines[:end]


def _is_running_text(line: Line, columns: Columns) -> bool:
    """Tell whether a line is running text, such as a note.

    Parameters
    ----------
    line: list[Word]
        A line of print.
    columns: Columns
        The columns of the table.

    Returns
    -------
    bool
        True if most of its words go over several columns, from the left edge
        or after the sign of a note, and few are numbers.

    """

    parts = pieces(line)
    over = [columns.crosses(part) and len(part) > 3 for part in parts]
    words = sum(len(part) for part, wide in zip(parts, over) if wide)
    numbers = sum(bool(_NUMBER.match(word.text)) for word in line)
    return (
        words > 0.6 * len(line)
        and (over[0] or len(words_text(parts[0])) <= 2)
        and numbers < 0.25 * len(line)
    )


class _Rows:
    """Join the lines of print that belong to one row of a table."""

    def __init__(self, lines: list[_TableLine], columns: Columns) -> None:
        """Look at how the rows of a table are set.

        Parameters
        ----------
        lines: list[_TableLine]
            The lines below the header.
        columns: Columns
            The columns of the table.

        """

        self.columns = columns
        parts: dict[int, list[_TableLine]] = {}
        for line in lines:
            parts.setdefault(line.part, []).append(line)
        # Whether the names begin with capital letters.
        names = [line.cells[0] for line in lines if line.cells[0]]
        self.capitals = sum(map(_is_small, names)) < _MOST_SMALL * len(names)
        # Parts with several rows: more than one line with a name and a number
        # that does not stand in brackets.
        self.several = {
            number for number, part in parts.items() if sum(
                bool(line.cells[0])
                and not (self.capitals and _is_small(line.cells[0]))
                and any(
                    is_number(cell)
                    and not _BEGINS_INSIDE.match(words_text(cell))
                    for cell in line.cells[1:]
                ) for line in part
            ) > 1
        }
        # Whether a printed line stands between the rows.
        self.ruled = (
            len(parts) >= 3 and len(self.several) <= 0.25 * len(parts)
        )
        self.lines = lines
        heights = [base(line.words) for line in lines]
        self.distances = [one - other for one, other in pairwise(heights)]
        in_order = sorted(self.distances)
        usual = in_order[
            int(_USUAL_DISTANCE * len(in_order))
        ] if in_order else 0
        self.far = _FAR[0] * usual + _FAR[1]
        self.apart = self._stand_apart()
        # Whether the later lines of a name begin further to the right.
        self.hanging = any(
            one.cells[0] and other.cells[0] and one.part == other.part
            and not self._is_far(index)
            and self._is_indented(other, one.cells[0][0].x0)
            and not any(other.cells[1:])
            for index, (one, other) in enumerate(pairwise(lines), start=1)
        )

    def _stand_apart(self) -> bool:
        """Tell whether the rows stand apart from each other.

        Returns
        -------
        bool
            True if most lines with a name stand further from the line above
            than those of one cell, or if the lines that do so have more cells
            than all others.

        """

        inside = [
            index for index in range(1, len(self.lines))
            if self.lines[index].part == self.lines[index - 1].part
        ]
        far = {index for index in inside if self._is_far(index)}
        named = {index for index in inside if self.lines[index].cells[0]}
        most = max((
            self.lines[index].filled() for index in inside if index not in far
        ), default=0)
        return len(far & named) >= max(2, 0.5 * len(named)) or (
            len(far) >= 2
            and all(self.lines[index].filled() > most for index in far)
        )

    def _is_far(self, index: int) -> bool:
        """Tell whether a line stands further away than those of one cell.

        Parameters
        ----------
        index: int
            Position of the line.

        Returns
        -------
        bool
            True if the distance to the line above is large.

        """

        return self.distances[index - 1] > self.far

    def _is_indented(self, line: _TableLine, left: float) -> bool:
        """Tell whether the name in a line begins further to the right.

        Parameters
        ----------
        line: _TableLine
            The line.
        left: float
            Where the name of the row begins.

        Returns
        -------
        bool
            True if it has a name, which does.

        """

        name = line.cells[0]
        return bool(name) and (
            name[0].x0 > left + _INDENTED * self.columns.size
        )

    def _reads_on(self, line: _TableLine, before: Cells) -> bool:
        """Tell whether the texts of a line read on from those above it.

        Parameters
        ----------
        line: _TableLine
            The line.
        before: list[list[Word]]
            The cells of the row above it.

        Returns
        -------
        bool
            True if it has only a name, which stands in brackets, or if all of
            its texts begin with a small letter, unlike the names of this
            table. Texts beside a name have to stand below a few words then.

        """

        only_name = not any(line.cells[1:])
        if only_name and _IN_ONE_BRACKET.match(words_text(line.cells[0])):
            return True
        return self.capitals and all(
            _is_small(cell) and (only_name or len(above) >= _FEW_WORDS)
            for cell, above in zip(line.cells, before) if cell
        )

    def texts(self) -> list[list[str]]:
        """Return the rows as text.

        Returns
        -------
        list[list[str]]
            The cells of each row.

        Raises
        ------
        UnclearTableError
            If cells have several numbers, so that rows were joined.

        """

        # For each row, the lines of print of each cell.
        rows: list[list[Cells]] = []
        # The cells of the last row, and where its name begins.
        before: Cells = []
        left = 0.0
        for index, line in enumerate(self.lines):
            if before and self._goes_on(index, before, left):
                for cell, words in zip(rows[-1], line.cells):
                    if words:
                        cell.append(words)
                before = [
                    [*old, *new] for old, new in zip(before, line.cells)
                ]
            else:
                rows.append([[words] if words else [] for words in line.cells])
                before = line.cells
                left = line.cells[0][0].x0 if line.cells[0] else float("inf")
        numbers = [
            cell for row in rows for cell in row[1:]
            if any(_DECIMAL.match(word.text) for line in cell for word in line)
        ]
        if sum(map(_has_several_numbers, numbers)) > max(
            1, _MOST_DOUBLED * len(numbers)
        ):
            raise MixedCellsError("several numbers in a cell")
        return [
            [cell_text(map(words_text, cell)) for cell in row] for row in rows
        ]

    def _goes_on(self, index: int, before: Cells, left: float) -> bool:
        """Tell whether a line goes on with the row above it.

        Parameters
        ----------
        index: int
            Position of the line.
        before: list[list[Word]]
            The cells of this row so far.
        left: float
            Where its name begins.

        Returns
        -------
        bool
            True if it is another line of print of the same row.

        """

        line, above = self.lines[index], self.lines[index - 1]
        if line.part != above.part or line.one_text or above.one_text:
            return False
        name = line.cells[0]
        both = [
            column for column, (new, old) in enumerate(zip(line.cells, before))
            if new and old
        ]
        numbers = [
            column for column in both if column
            and is_number(line.cells[column]) and is_number(before[column])
        ]
        # How the numbers begin that do not go on with a value above them.
        begins = [
            line.cells[column][0].text[0] for column in numbers
            if _is_whole(before[column])
            and not _BEGINS_INSIDE.match(words_text(line.cells[column]))
        ]
        if self.ruled and line.part not in self.several:
            # A printed line ends each row. Without it, only a new name that
            # stands apart, or new numbers in most cells begin another one. A
            # "–" is a minus, or stands inside of a range such as "0.1–0.3".
            return not (name and self._is_far(index)) and not (
                len(begins) - begins.count("–") >= 2
                and len(begins) > 0.5 * sum(column > 0 for column in both)
            )
        # Numbers below texts, such as "N" and "–", are those of another row.
        below_texts = sum(
            is_number(line.cells[column]) and not is_number(before[column])
            and not _BEGINS_INSIDE.match(words_text(line.cells[column]))
            for column in both if column
        )
        if self._is_far(index) or not both or begins or below_texts > 1:
            return False
        indented = self._is_indented(line, left)
        fresh = any(
            new and not old for new, old in zip(line.cells, before)
        )
        if not fresh and (not name or before[0] and (
            indented or not _is_whole(before[0])
            or self._reads_on(line, before)
        )):
            return True
        return (
            self.apart and not (name and not before[0])
            and not (
                self.hanging and name and not indented and len(both) > 1
            )
        )


def _is_whole(words: Line) -> bool:
    """Tell whether the text of a cell does not go on in the next line.

    Parameters
    ----------
    words: list[Word]
        A line of print of the cell.

    Returns
    -------
    bool
        False for a text such as "0.02 (0.01–".

    """

    text = "".join(word.text for word in words)
    return (
        text.count("(") <= text.count(")")
        and text.count("[") <= text.count("]")
        and not text.endswith(_OPEN_ENDS)
    )


def _is_small(words: Line) -> bool:
    """Tell whether a text begins with a word in small letters.

    Parameters
    ----------
    words: list[Word]
        The text.

    Returns
    -------
    bool
        True for "years", but not for "p = 0.05".

    """

    return bool(_SMALL_LETTERS.match(words[0].text))


def _has_several_numbers(cell: Cells) -> bool:
    """Tell whether a cell has two decimal numbers one after the other.

    Parameters
    ----------
    cell: list[list[Word]]
        Its lines of print.

    Returns
    -------
    bool
        True if they stand below each other, or with more than a usual space
        between them.

    """

    largest = max(word.size for line in cell for word in line)
    last: Word | None = None
    for line in cell:
        below = True
        for word in line:
            if _IN_BRACKETS.match(word.text) or (
                word.size < _SMALL * largest and _NUMBER.match(word.text)
            ):
                continue
            if (
                last is not None and _DECIMAL.match(last.text)
                and _DECIMAL.match(word.text)
                and (below or word.x0 - last.x1 > _ANOTHER_NUMBER * word.size)
            ):
                return True
            last, below = word, False
    return False


class _Header:
    """Join the lines of a header to one text for each column."""

    def __init__(
        self, lines: Sequence[Line], columns: Columns, rules: Sequence[Rule],
        floor: float,
    ) -> None:
        """Divide the lines of a header into headings.

        Parameters
        ----------
        lines: Sequence[list[Word]]
            Its lines of print.
        columns: Columns
            The columns of the table.
        rules: Sequence[Rule]
            The horizontal lines of the page.
        floor: float
            Height of the upper end of the first row below the header.

        """

        self.lines = lines
        self.columns = columns
        # The short lines that can stand below a heading, from the top.
        self.rules = [
            rule for rule in rules if rule.y > floor
            and _SHORTEST_HEADING_RULE < rule.x1 - rule.x0
            < _SHORT_RULE * columns.width
        ]
        # For each line, its headings with their columns.
        self.headings = [
            [heading for part in pieces(line, _ONE_HEADING)
             for heading in columns.headings(part, columns.height(line))]
            for line in lines
        ]

    def texts(self) -> list[str]:
        """Return the heading of each column.

        Returns
        -------
        list[str]
            Its texts from all lines. A text over several columns belongs to
            all of them.

        """

        texts: list[list[str]] = []
        # Whether a line of the print shows the columns of the text.
        shown: list[list[bool]] = []
        for line in self.lines:
            texts.append([""] * self.columns.count)
            shown.append([False] * self.columns.count)
            height = self.columns.height(line)
            for part in pieces(line, _ONE_HEADING):
                headings = self.columns.headings(part, height)
                wide = self._between_walls(part, height) if (
                    len(headings) == 1
                ) else []
                if len(wide) < 2:
                    wide = self._above_rule(part, base(line))
                if len(wide) > 1:
                    headings = [(part, column) for column in wide]
                for words, column in headings:
                    texts[-1][column] = " ".join(
                        filter(None, (texts[-1][column], words_text(words)))
                    )
                    shown[-1][column] = len(wide) > 1
        self._widen(texts, shown)
        return [cell_text(column) for column in zip(*texts)]

    def _between_walls(self, words: Line, height: float) -> list[int]:
        """Find the columns of a heading that stands between vertical lines.

        Parameters
        ----------
        words: list[Word]
            The heading.
        height: float
            Its height.

        Returns
        -------
        list[int]
            The columns between the nearest vertical lines at its height, if
            all of them have such a line further below. None otherwise.

        """

        columns = self.columns
        edges = columns.edges
        middle = sum(span(words)) / 2
        walls = [edges[0], *(
            edge for index, edge in enumerate(edges[1:-1])
            if columns.has_wall(index, height)
        ), edges[-1]]
        left = max(edge for edge in walls if edge < middle)
        right = min(edge for edge in walls if edge >= middle)
        if left == edges[0] and right == edges[-1] or not all(
            columns.strips[index].printed is not None
            and not columns.has_wall(index, height)
            for index, edge in enumerate(edges[1:-1]) if left < edge < right
        ):
            return []
        return [
            column for column in range(columns.count)
            if left - 1 <= edges[column] and edges[column + 1] <= right + 1
        ]

    def _above_rule(self, words: Line, foot: float) -> list[int]:
        """Find the columns of a heading with a short line below it.

        Parameters
        ----------
        words: list[Word]
            The heading.
        foot: float
            Height of the line on which its letters stand.

        Returns
        -------
        list[int]
            The columns above which the line goes. None without a line.

        """

        start, end = span(words)
        middle = (start + end) / 2
        rule = next((
            rule for rule in self.rules if rule.y < foot + 1
            and rule.x0 - _BESIDE_RULE <= middle <= rule.x1 + _BESIDE_RULE
            and rule.x1 - rule.x0 > end - start - _SHORTER_THAN_HEADING
        ), None)
        if rule is None:
            return []
        edges = self.columns.edges
        return [
            column for column, (left, right) in enumerate(pairwise(edges))
            if min(rule.x1, right) - max(rule.x0, left)
            > _BELOW_RULE * min(right - left, rule.x1 - rule.x0)
        ]

    def _widen(
        self, texts: list[list[str]], shown: list[list[bool]],
    ) -> None:
        """Give a heading with its middle over several columns to all of them.

        Parameters
        ----------
        texts: list[list[str]]
            For each line, the text of each column. It is changed.
        shown: list[list[bool]]
            Whether a printed line already shows the columns of this text. It
            is changed too.

        """

        count = self.columns.count
        for index, headings in enumerate(self.headings[:-1]):
            row = texts[index]
            below = [any(column) for column in zip(*texts[index + 1:])]
            taken = [column for _, column in headings]
            for words, column in headings:
                if (
                    shown[index][column] or taken.count(column) > 1
                    or self.columns.fits(words, column)
                    or self._goes_on_below(index, words, column)
                ):
                    continue
                middle = sum(span(words)) / 2
                best: tuple[float, range] | None = None
                for first in range(column + 1):
                    for last in range(column, count):
                        group = range(first, last + 1)
                        ends = (
                            self.columns.extents[first],
                            self.columns.extents[last],
                        )
                        if (
                            first == last or None in ends
                            or not all(below[other] for other in group)
                            or any(row[other] for other in group
                                   if other != column)
                        ):
                            continue
                        start, end = ends[0][0], ends[1][1]
                        off = abs((start + end) / 2 - middle)
                        if off < min(
                            _MIDDLE[0], _MIDDLE[1] * (end - start)
                        ) and (best is None or off < best[0]):
                            best = off, group
                if best is not None:
                    for other in best[1]:
                        row[other] = row[column]
                        shown[index][other] = True

    def _goes_on_below(self, index: int, words: Line, column: int) -> bool:
        """Tell whether a heading has another line of print below it.

        Parameters
        ----------
        index: int
            Position of the line of the heading.
        words: list[Word]
            The heading.
        column: int
            Its column.

        Returns
        -------
        bool
            True if the next text of this column has the same middle, or both
            begin at the same place. Then this one either does not go beyond
            its column, or the cells of the column begin there too.

        """

        below = next((
            other for line in self.headings[index + 1:]
            for other, place in line if place == column
        ), None)
        if below is None:
            return False
        start, end = span(words)
        other_start, other_end = span(below)
        left = self.columns.marks[column][0]
        return abs(
            (other_start + other_end) / 2 - (start + end) / 2
        ) < _SAME_MIDDLE or (
            left is not None and abs(start - left) < _SAME_START
            and abs(other_start - left) < _SAME_START
        ) or (
            abs(start - other_start) < _SAME_START
            and end <= self.columns.edges[column + 1]
        )
