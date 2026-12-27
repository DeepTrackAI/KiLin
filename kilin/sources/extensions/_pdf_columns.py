"""Find the lines of print and the columns of a table on a page of a PDF.

``_pdf_table_rows`` reads a table with this module. A column is what stands
between two strips. A strip is a printed line, or a place that is free of words
in almost all lines of the table.

Key Features
------------

- **Lines of print**

    Words that stand on the same line, also with other fonts, and with raised
    or lowered signs.

- **Columns with and without printed lines**

    Many tables have no vertical lines. There, the free strips between the
    words show the columns.

- **Headings over several columns**

    A heading of the header is divided only where a column begins.

Module Structure
----------------

- ``print_lines``, ``pieces``, ``span`` and ``base``

    Words of a page as lines, and what stands close together in them.

- ``Columns``

    The columns of a table, and in which of them words stand.

- ``find_strips``

    The strips between the columns.

Examples
--------
>>> from kilin.sources.extensions._pdf_columns import print_lines
>>> print_lines([])
[]

"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from statistics import median
from typing import Final, NamedTuple

from kilin.sources.extensions._pdf_print import Upright, Word

__all__ = [
    "Columns", "Strip", "base", "find_strips", "free_strips", "pieces",
    "print_lines", "span",
]

# Distances are parts of the size of the letters where nothing else is said.
# Words that are closer than this belong to one cell.
_ONE_CELL: Final[float] = 0.55
# A word is on the same line of print if its height differs less than this.
_SAME_LINE: Final[float] = 0.3
# A smaller word is raised or lowered, within these heights, if it stands close
# to another one.
_SMALL: Final[float] = 0.85
_LOWEST: Final[float] = -0.35
_HIGHEST: Final[float] = 0.6
_OVERLAP: Final[float] = -0.2
_CLOSE: Final[float] = 0.4
# Lines that are closer than this are one, if no word stands over another.
_ONE_LINE: Final[float] = 0.55
# The page is looked at in steps of half a point to find the free strips.
_STEP: Final[float] = 0.5
_NARROWEST_STRIP: Final[float] = 0.1
# In a strip, few lines have words, and few have a usual space.
_MOST_WORDS: Final[float] = 0.12
_MOST_SPACES: Final[float] = 0.35
_SURE_LINES: Final[int] = 5
_SURE_LINES_WITH_HEADING: Final[int] = 3
# A vertical line divides columns if it goes along this part of the table. The
# next numbers are points.
_LONG_UPRIGHT: Final[float] = 0.6
_FROM_THE_EDGE: Final[float] = 8
_NARROWEST_PART: Final[float] = 20
_MARGIN: Final[float] = 9
_SAME_PLACE: Final[float] = 2
# Most cells of a column begin, end or are centered at one place.
_NEAR_MEDIAN: Final[float] = 1.5
_MOST_CELLS: Final[float] = 0.6
# A strip lies in a space between two words if it does not go more than these
# points into them, in a row and in the header.
_THROUGH: Final[float] = 2.5
_THROUGH_HEADER: Final[float] = 3
# How wide the space has to be, in a row and in the header.
_WIDE_IN_CELL: Final[float] = 0.42
_USUAL_SPACE: Final[float] = 0.2
_WIDE_SPACE: Final[float] = 0.45

Line = list[Word]


def span(words: Iterable[Word]) -> tuple[float, float]:
    """Return where words begin and end.

    Parameters
    ----------
    words: Iterable[Word]
        Words of one line.

    Returns
    -------
    tuple[float, float]
        Left and right end.

    """

    words = list(words)
    return min(word.x0 for word in words), max(word.x1 for word in words)


def base(line: Line) -> float:
    """Return the height of the line on which the letters stand.

    Parameters
    ----------
    line: list[Word]
        A line of print.

    Returns
    -------
    float
        The median of its large words.

    """

    largest = max(word.size for word in line)
    return median(
        word.base for word in line if word.size >= _SMALL * largest
    )


def print_lines(words: Iterable[Word]) -> list[Line]:
    """Put words together that stand on the same line of print.

    Parameters
    ----------
    words: Iterable[Word]
        Words of a page.

    Returns
    -------
    list[list[Word]]
        The lines from the top, each from the left. A raised or lowered sign
        belongs to the word beside it.

    """

    found: list[tuple[float, float, Line]] = []
    for word in sorted(
        words, key=lambda word: (-round(word.size), -round(word.base), word.x0)
    ):
        near = [
            (abs(word.base - height), index)
            for index, (height, size, line) in enumerate(found)
            if _on_line(word, height, size, line)
        ]
        if near:
            found[min(near)[1]][2].append(word)
        else:
            found.append((word.base, word.size, [word]))
    found.sort(key=lambda item: -item[0])
    index = 0
    while index + 1 < len(found):
        # Closer than half of the size of the letters: another font, or a
        # label in the middle of two lines.
        (upper, size, line), (lower, other, below) = found[index:index + 2]
        if upper - lower < _ONE_LINE * max(size, other) and not any(
            min(left.x1, right.x1) - max(left.x0, right.x0) > 0.5
            for left in line for right in below
        ):
            line.extend(below)
            del found[index + 1]
        else:
            index += 1
    return [sorted(line, key=lambda word: word.x0) for _, _, line in found]


def _on_line(word: Word, height: float, size: float, line: Line) -> bool:
    """Tell whether a word belongs to a line of print.

    Parameters
    ----------
    word: Word
        A word that is not larger than those of the line.
    height: float
        Height of the line.
    size: float
        Size of its letters.
    line: list[Word]
        Its words so far.

    Returns
    -------
    bool
        True if it stands at the same height, or is a raised or lowered sign
        right beside one of the words.

    """

    distance = word.base - height
    if abs(distance) <= _SAME_LINE * max(size, word.size):
        return True
    return (
        word.size < _SMALL * size
        and _LOWEST * size <= distance <= _HIGHEST * size
        and any(
            _OVERLAP * size <= gap <= _CLOSE * size
            for other in line
            for gap in (word.x0 - other.x1, other.x0 - word.x1)
        )
    )


def pieces(line: Line, join: float = _ONE_CELL) -> list[Line]:
    """Divide a line of print at its wide spaces.

    Parameters
    ----------
    line: list[Word]
        The line, from the left.
    join: float, optional
        Words that are closer than this part of their size stay together.
        Defaults to what is usual for the words of a cell.

    Returns
    -------
    list[list[Word]]
        The words of each piece.

    """

    found: list[Line] = []
    for word in line:
        if found and word.x0 - max(other.x1 for other in found[-1]) < (
            join * max(word.size, found[-1][-1].size)
        ):
            found[-1].append(word)
        else:
            found.append([word])
    return found


class Strip(NamedTuple):
    """What divides two columns.

    Attributes
    ----------
    x0, x1: float
        Its left and right end. A printed line has both at the same place.
    printed: tuple[tuple[float, float], ...] | None
        For a printed line, the lower and upper end of its pieces. None for a
        strip that is only free of words.

    """

    x0: float
    x1: float
    printed: tuple[tuple[float, float], ...] | None = None


def find_strips(
    lines: Sequence[Line], header: Sequence[Line], bounds: tuple[float, float],
    size: float, uprights: Iterable[Upright], heights: tuple[float, float],
) -> list[Strip]:
    """Find what divides the columns of a table.

    Parameters
    ----------
    lines: Sequence[list[Word]]
        The lines of print below the header.
    header: Sequence[list[Word]]
        Those of the header.
    bounds: tuple[float, float]
        Left and right end of the table.
    size: float
        Usual size of its letters.
    uprights: Iterable[Upright]
        The vertical lines of the page.
    heights: tuple[float, float]
        Lower and upper end of the table.

    Returns
    -------
    list[Strip]
        Long vertical lines, and in what they leave, the strips that are free
        of words.

    """

    left, right = bounds
    low, high = heights
    walls = [
        Strip(upright.x, upright.x, upright.pieces) for upright in uprights
        if left + _FROM_THE_EDGE < upright.x < right - _FROM_THE_EDGE
        and sum(
            max(0, min(end, high) - max(start, low))
            for start, end in upright.pieces
        ) >= _LONG_UPRIGHT * (high - low)
    ]
    strips = list(walls)
    ends = [left, *(wall.x0 for wall in walls), right]
    for start, end in zip(ends, ends[1:]):
        if end - start <= _NARROWEST_PART:
            continue

        def inside(
            some: Iterable[Line], start: float = start, end: float = end,
        ) -> list[Line]:
            """Return what lines have between two vertical lines.

            Parameters
            ----------
            some: Iterable[list[Word]]
                Lines of print.
            start: float, optional
                Left end. Defaults to that of this part.
            end: float, optional
                Right end. Defaults to that of this part.

            Returns
            -------
            list[list[Word]]
                Their words there, without empty lines.

            """

            parts = (
                [word for word in line
                 if start <= (word.x0 + word.x1) / 2 <= end]
                for line in some
            )
            return [part for part in parts if part]

        here = inside(lines)
        free = free_strips(here, inside(header), start, end, size)
        if walls:
            # Between printed lines, a strip has to divide most lines.
            free = [
                strip for strip in free if sum(
                    _divides(strip, line) for line in here
                ) >= max(2, _MOST_CELLS * len(here))
            ]
        strips += free
    return strips


def _divides(strip: Strip, line: Line) -> bool:
    """Tell whether a line has a wide space at a strip.

    Parameters
    ----------
    strip: Strip
        A strip that is free of words.
    line: list[Word]
        A line of print.

    Returns
    -------
    bool
        True if pieces of the line end before the strip and begin behind it.

    """

    spans = [span(piece) for piece in pieces(line)]
    return any(
        one[1] - 1 <= strip.x0 and strip.x1 <= other[0] + 1
        for one, other in zip(spans, spans[1:])
    )


def free_strips(
    lines: Sequence[Line], header: Sequence[Line], left: float, right: float,
    size: float,
) -> list[Strip]:
    """Find the strips that are free of words in almost all lines.

    Parameters
    ----------
    lines: Sequence[list[Word]]
        The lines of print below the header.
    header: Sequence[list[Word]]
        Those of the header.
    left: float
        Left end of the part of the table that is looked at.
    right: float
        Its right end.
    size: float
        Usual size of the letters.

    Returns
    -------
    list[Strip]
        The strips from the left.

    Notes
    -----
    In most lines that have words near it, a strip lies in a wide space between
    two words. Lines with one text only, such as headings, notes and the later
    lines of a long cell, tell nothing. A cell that stands free in its line is
    never a part of a strip.

    """

    count = int((right - left) / _STEP) + 1

    def at(place: float) -> int:
        """Return the step of a place.

        Parameters
        ----------
        place: float
            Distance from the left end of the page.

        Returns
        -------
        int
            The step, from 0 to the number of steps.

        """

        return min(count, max(0, int((place - left) / _STEP)))

    # For each step, the number of lines with a wide space there, with a usual
    # space, with words at the ends of the line, with a cell that stands free,
    # and of lines of the header with a wide space.
    wide, usual, words, free_cells, named = ([0] * count for _ in range(5))

    def note(
        counts: list[int], before: tuple[float, float],
        after: tuple[float, float],
    ) -> None:
        """Count the space between two texts.

        Parameters
        ----------
        counts: list[int]
            Where to count.
        before: tuple[float, float]
            Ends of the text on the left.
        after: tuple[float, float]
            Ends of the text on the right.

        """

        for step in range(at(before[1]) + 1, at(after[0])):
            counts[step] += 1

    for line in header:
        spans = [span(piece) for piece in pieces(line)]
        for one, other in zip(spans, spans[1:]):
            note(named, one, other)
    cells: list[tuple[float, float]] = []
    for line in lines:
        parts = pieces(line)
        if len(parts) < 2:
            continue
        spans = [span(piece) for piece in parts]
        cells += spans
        for one, other in zip(spans, spans[1:]):
            note(wide, one, other)
        for index, piece in enumerate(parts):
            for one, other in zip(piece, piece[1:]):
                note(usual, (one.x0, one.x1), (other.x0, other.x1))
            counts = free_cells if 0 < index < len(parts) - 1 else words
            for word in piece:
                for step in range(at(word.x0), min(count, at(word.x1) + 1)):
                    counts[step] += 1

    def is_free(step: int) -> bool:
        """Tell whether a step belongs to a strip.

        Parameters
        ----------
        step: int
            The step.

        Returns
        -------
        bool
            True if enough lines have a wide space there, and only few have
            words or a usual space.

        """

        if free_cells[step] or not (
            wide[step] >= 2 or wide[step] and named[step]
        ):
            return False
        near = wide[step] + usual[step] + words[step]
        exception = near >= _SURE_LINES or (
            named[step] and near >= _SURE_LINES_WITH_HEADING
        )
        return (
            words[step] <= max(int(exception), _MOST_WORDS * near)
            and usual[step] <= _MOST_SPACES * near
        )

    strips: list[Strip] = []
    start: int | None = None
    for step in range(count + 1):
        free = step < count and is_free(step)
        if free and start is None:
            start = step
        elif not free and start is not None:
            strip = Strip(left + start * _STEP, left + (step - 1) * _STEP)
            if strip.x1 - strip.x0 >= _NARROWEST_STRIP * size:
                strips.append(strip)
            start = None
    index = 0
    while index + 1 < len(strips):
        # Strips with no cell between them are one.
        one, other = strips[index:index + 2]
        if any(
            start > one.x0 - 1 and end < other.x1 + 1 for start, end in cells
        ):
            index += 1
        else:
            strips[index:index + 2] = [
                max(one, other, key=lambda strip: strip.x1 - strip.x0)
            ]
    return strips


class Columns:
    """The columns of a table."""

    def __init__(
        self, strips: Iterable[Strip], bounds: tuple[float, float],
        size: float, lines: Iterable[Line],
    ) -> None:
        """Divide a table at its strips.

        Parameters
        ----------
        strips: Iterable[Strip]
            What divides the columns.
        bounds: tuple[float, float]
            Left and right end of the table.
        size: float
            Usual size of its letters.
        lines: Iterable[list[Word]]
            The lines of print below the header, which show where the cells of
            each column stand.

        """

        self.strips = sorted(strips, key=lambda strip: strip.x0)
        self.size = size
        self.width = bounds[1] - bounds[0]
        self.edges = [
            bounds[0] - _MARGIN,
            *((strip.x0 + strip.x1) / 2 for strip in self.strips),
            bounds[1] + _MARGIN,
        ]
        self.count = len(self.strips) + 1
        cells: list[list[tuple[float, float]]] = [
            [] for _ in range(self.count)
        ]
        for line in lines:
            for column, words in enumerate(self.cells(line)[0]):
                if words:
                    cells[column].append(span(words))
        # Where the cells of each column begin and end.
        self.extents = [
            (median(start for start, _ in spans),
             median(end for _, end in spans)) if spans else None
            for spans in cells
        ]
        # Where most of them begin, end, and have their middle, if they agree.
        self.marks = [
            [_most(map(key, spans)) for key in (
                lambda ends: ends[0], lambda ends: ends[1],
                lambda ends: sum(ends) / 2,
            )]
            for spans in cells
        ]

    def fits(self, words: Line, column: int) -> bool:
        """Tell whether a heading stands as the cells of a column do.

        Parameters
        ----------
        words: list[Word]
            The heading.
        column: int
            The column.

        Returns
        -------
        bool
            True if it begins, ends or has its middle at the same place.

        """

        start, end = span(words)
        return any(
            mark is not None and abs(place - mark) < _SAME_PLACE
            for place, mark in zip(
                (start, end, (start + end) / 2), self.marks[column]
            )
        )

    def column(self, words: Line) -> int:
        """Return the column that has most of some words.

        Parameters
        ----------
        words: list[Word]
            Words that stand close together.

        Returns
        -------
        int
            The column, counted from 0.

        """

        start, end = span(words)
        return max(range(self.count), key=lambda column: (
            min(end, self.edges[column + 1]) - max(start, self.edges[column]),
            -column,
        ))

    def crosses(self, words: Line) -> bool:
        """Tell whether words stand in more than one column.

        Parameters
        ----------
        words: list[Word]
            Words that stand close together.

        Returns
        -------
        bool
            True if they go over a strip.

        """

        start, end = span(words)
        return any(
            start < strip.x0 - 1 and end > strip.x1 + 1
            for strip in self.strips
        )

    def has_wall(self, index: int, height: float) -> bool:
        """Tell whether a strip is a printed line at a height.

        Parameters
        ----------
        index: int
            Position of the strip.
        height: float
            The height.

        Returns
        -------
        bool
            True if one of its printed pieces is there.

        """

        return any(
            low < height < high
            for low, high in self.strips[index].printed or ()
        )

    def height(self, line: Line) -> float:
        """Return the height of a line of print, for ``has_wall``.

        Parameters
        ----------
        line: list[Word]
            The line.

        Returns
        -------
        float
            The middle of its small letters.

        """

        return base(line) + _SAME_LINE * self.size

    def cells(self, line: Line) -> tuple[list[Line], bool]:
        """Divide a line of print into the cells of a row.

        Parameters
        ----------
        line: list[Word]
            The line.

        Returns
        -------
        tuple[list[list[Word]], bool]
            The words in each column, and whether the line is one text that
            goes over several columns. That stands in the first one.

        """

        cells: list[Line] = [[] for _ in range(self.count)]
        parts = pieces(line)
        height = self.height(line)
        if len(parts) == 1 and self.crosses(line) and not any(
            self.has_wall(index, height)
            and line[0].x0 < strip.x0 < line[-1].x1
            for index, strip in enumerate(self.strips)
        ):
            cells[0] = list(line)
            return cells, True
        for piece in parts:
            part = [piece[0]]
            for before, after in zip(piece, piece[1:]):
                gap = after.x0 - before.x1
                if any(
                    before.x1 - _THROUGH <= strip.x1
                    and after.x0 + _THROUGH >= strip.x0
                    and (self.has_wall(index, height)
                         or gap > _WIDE_IN_CELL * self.size)
                    for index, strip in enumerate(self.strips)
                ) and self.column([before]) != self.column([after]):
                    cells[self.column(part)] += part
                    part = [after]
                else:
                    part.append(after)
            cells[
                self._first_column(part) if self.crosses(part)
                else self.column(part)
            ] += part
        return cells, False

    def _first_column(self, words: Line) -> int:
        """Return the column in which words begin.

        Parameters
        ----------
        words: list[Word]
            Words that go over several columns.

        Returns
        -------
        int
            The column.

        """

        return sum(words[0].x0 > strip.x0 for strip in self.strips)

    def headings(
        self, words: Line, height: float,
    ) -> list[tuple[Line, int]]:
        """Divide a part of the header where a column begins.

        Parameters
        ----------
        words: list[Word]
            Words of the header that stand close together.
        height: float
            Their height, for ``has_wall``.

        Returns
        -------
        list[tuple[list[Word], int]]
            Words with their column. They are divided at a printed line; at a
            wide space if each part stands above the cells of a column then;
            and at a usual space if each part stands as these cells do.

        """

        tight = self._divided(words, height, _USUAL_SPACE)
        if len(tight) > 1 and all(
            self.fits(part, column) for part, column in tight
        ):
            return tight
        parts = self._divided(words, height, _WIDE_SPACE)
        if not all(
            self._stands_above(part, column) for part, column in parts
        ):
            parts = self._divided(words, height, float("inf"))
        return parts if len(parts) > 1 else [(words, self.column(words))]

    def _stands_above(self, words: Line, column: int) -> bool:
        """Tell whether a heading stands above the cells of a column.

        Parameters
        ----------
        words: list[Word]
            The heading.
        column: int
            The column.

        Returns
        -------
        bool
            True if a part of it does, or if the column has no cells.

        """

        cells = self.extents[column]
        start, end = span(words)
        return cells is None or start < cells[1] and end > cells[0]

    def _divided(
        self, words: Line, height: float, least: float,
    ) -> list[tuple[Line, int]]:
        """Divide words at the strips where they have a space.

        Parameters
        ----------
        words: list[Word]
            Words that stand close together.
        height: float
            Their height, for ``has_wall``.
        least: float
            The least width of the space, as a part of the size.

        Returns
        -------
        list[tuple[list[Word], int]]
            Words with their column.

        """

        parts: list[tuple[Line, int]] = []
        part, column = [words[0]], None
        for before, after in zip(words, words[1:]):
            middle = (before.x1 + after.x0) / 2
            strip = next((
                index for index, strip in enumerate(self.strips)
                if strip.x0 - _THROUGH_HEADER <= middle
                <= strip.x1 + _THROUGH_HEADER
                and (self.has_wall(index, height) or strip.printed is None
                     and after.x0 - before.x1 > least * self.size)
            ), None)
            if strip is None:
                part.append(after)
                continue
            parts.append((part, strip if column is None else column))
            part, column = [after], strip + 1
        parts.append((part, 0 if column is None else column))
        return parts


def _most(places: Iterable[float]) -> float | None:
    """Return the place that most cells have.

    Parameters
    ----------
    places: Iterable[float]
        Where the cells of a column begin, for instance.

    Returns
    -------
    float | None
        The median, if most places are near it. None otherwise.

    """

    places = list(places)
    if not places:
        return None
    middle = median(places)
    near = sum(abs(place - middle) < _NEAR_MEDIAN for place in places)
    return middle if near >= _MOST_CELLS * len(places) else None
