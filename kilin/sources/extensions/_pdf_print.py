"""Collect what is printed on a page of a PDF: words, lines and shaded areas.

A PDF does not say what a table is. It only has letters and lines with their
places. ``_pdf_tables`` finds the tables from what this module collects.

Key Features
------------

- **Words with their line**

    A word has the height of the line on which its letters stand, so that a
    raised or lowered sign can be told from another line.

- **Lines as a reader sees them**

    TeX and Word print one line in many ways: in pieces, as a thin rectangle
    or a small picture, or twice. All of these are one line here.

Module Structure
----------------

- ``printed_page`` and ``PrintedPage``

    What a page has.

- ``Word``, ``TextLine``, ``Rule``, ``Upright`` and ``Box``

    Its parts. All places are in points from the lower left corner.

- ``joined_spans`` and ``area_ends``

    Pieces that belong together, and the ends of shaded areas as lines.

Examples
--------
>>> from kilin.sources.extensions._pdf_layout import read_pages
>>> from kilin.sources.extensions._pdf_print import printed_page
>>> words = [printed_page(page).words() for page in read_pages("paper.pdf")]

"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Final, NamedTuple

from pdfminer.layout import (
    LTChar, LTCurve, LTFigure, LTImage, LTItem, LTPage, LTTextBox,
    LTTextBoxVertical, LTTextLine,
)

__all__ = [
    "Box", "PrintedPage", "Rule", "TextLine", "Upright", "Word", "area_ends",
    "joined_spans", "printed_page",
]

# Thinner than this is a line, in points. A line is longer than the others.
_THIN: Final[float] = 2.5
_SHORTEST_RULE: Final[float] = 2.5
_SHORTEST_UPRIGHT: Final[float] = 4
# A thicker line is a shaded area. An area is at least as wide as the last one.
_THICK: Final[float] = 4
_NARROWEST_AREA: Final[float] = 15
# Ghostscript draws a line of TeX as a picture with one or two dots.
_DOTS: Final[int] = 2
# More lines than this are a drawing, such as a map.
_MOST_LINES: Final[int] = 8000
_MOST_AREAS: Final[int] = 2000
# Pieces of one line can have a gap, and a little difference in their height.
_GAP: Final[float] = 4
_TOUCHING: Final[float] = 1
_SAME_HEIGHT: Final[float] = 1.2
# Two lines that are closer than this are a double line.
_DOUBLE: Final[float] = 4.5
_SHORTEST_DOUBLE: Final[float] = 40
_SAME_END: Final[float] = 7
# TeX places a root sign below its line, by this part of its size.
_ROOT: Final[str] = "√"
_ROOT_DEPTH: Final[float] = 0.8


class Box(NamedTuple):
    """A rectangle on a page.

    Attributes
    ----------
    x0, y0, x1, y1: float
        Its left, lower, right and upper end.

    """

    x0: float
    y0: float
    x1: float
    y1: float


class Word(NamedTuple):
    """A word with its place on the page.

    Attributes
    ----------
    x0, y0, x1, y1: float
        Its left, lower, right and upper end.
    text: str
        Its letters.
    base: float
        Height of the line on which its largest letters stand.
    size: float
        Size of its largest letters.
    line: int
        Number of its line of text on the page.
    place: int
        Its position in this line.

    """

    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    base: float
    size: float
    line: int
    place: int

    @property
    def middle(self) -> float:
        """Return the height of its middle.

        Returns
        -------
        float
            Half way between its lower and upper end.

        """

        return (self.y0 + self.y1) / 2


class TextLine(NamedTuple):
    """A line of text as ``pdfminer.six`` finds it.

    It can be a part of what a reader sees as one line, for instance one cell
    of a table.

    Attributes
    ----------
    number: int
        Its number on the page.
    box: Box
        Its place.
    text: str
        Its text, with the end of the line.
    words: tuple[Word, ...]
        Its words. Text that is printed upwards has none.

    """

    number: int
    box: Box
    text: str
    words: tuple[Word, ...]


class Rule(NamedTuple):
    """A printed line from the left to the right.

    Attributes
    ----------
    y: float
        Its height.
    x0, x1: float
        Its ends.

    """

    y: float
    x0: float
    x1: float


class Upright(NamedTuple):
    """A printed line from below to above.

    Attributes
    ----------
    x: float
        Its place.
    pieces: tuple[tuple[float, float], ...]
        Lower and upper end of each of its pieces.

    """

    x: float
    pieces: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class PrintedPage:
    """What is printed on a page.

    Attributes
    ----------
    bounds: Box
        The page.
    text_boxes: tuple[tuple[TextLine, ...], ...]
        The lines of its text boxes, in reading order.
    rules: tuple[Rule, ...]
        Its horizontal lines, from the top. A double line is one line, and so
        are pieces with a small gap between them.
    pieces: tuple[Rule, ...]
        The same lines, with each piece that does not touch another one for
        itself.
    uprights: tuple[Upright, ...]
        Its vertical lines, from the left.
    areas: tuple[Box, ...]
        Its shaded areas and frames. Areas that touch beside each other are
        one.

    """

    bounds: Box
    text_boxes: tuple[tuple[TextLine, ...], ...]
    rules: tuple[Rule, ...]
    pieces: tuple[Rule, ...]
    uprights: tuple[Upright, ...]
    areas: tuple[Box, ...]

    def words(self) -> list[Word]:
        """Return all words of the page.

        Returns
        -------
        list[Word]
            The words in reading order.

        """

        return [
            word for lines in self.text_boxes for line in lines
            for word in line.words
        ]


def printed_page(page: LTPage) -> PrintedPage:
    """Collect what is printed on a page.

    Parameters
    ----------
    page: LTPage
        Page of ``_pdf_layout.read_pages``.

    Returns
    -------
    PrintedPage
        Its words, lines and shaded areas.

    """

    text_boxes = []
    number = 0
    for item in page:
        if isinstance(item, LTTextBox):
            turned = isinstance(item, LTTextBoxVertical)
            lines = []
            for line in item:
                words = () if turned else tuple(_words(line, number))
                lines.append(
                    TextLine(number, Box(*line.bbox), line.get_text(), words)
                )
                number += 1
            text_boxes.append(tuple(lines))
    thin, areas = _drawn(page)
    return PrintedPage(
        Box(*page.bbox), tuple(text_boxes), _rules(thin, _GAP),
        _rules(thin, _TOUCHING), _uprights(thin), _joined_areas(areas),
    )


def _words(line: LTTextLine, number: int) -> Iterator[Word]:
    """Divide a line of text into its words.

    Parameters
    ----------
    line: LTTextLine
        A line with its letters.
    number: int
        Number of the line on the page.

    Yields
    ------
    Word
        A word; it ends at a space that the PDF has or that ``pdfminer.six``
        finds between two letters.

    """

    letters: list[LTChar] = []
    place = 0
    for letter in [*line, None]:
        if isinstance(letter, LTChar) and letter.get_text().strip():
            letters.append(letter)
            continue
        if not letters:
            continue
        # The first of the largest letters tells the size and the line.
        largest = letters[0]
        for other in letters:
            if other.size > round(largest.size, 1) + 0.3:
                largest = other
        text = "".join(other.get_text() for other in letters)
        size = round(largest.size, 1)
        base = round(largest.matrix[5], 2)
        yield Word(
            min(other.x0 for other in letters),
            min(other.y0 for other in letters),
            max(other.x1 for other in letters),
            max(other.y1 for other in letters),
            text, base - _ROOT_DEPTH * size if text == _ROOT else base, size,
            number, place,
        )
        letters = []
        place += 1


def _drawn(page: LTPage) -> tuple[list[Box], list[Box]]:
    """Find the lines and the shaded areas that are drawn on a page.

    Parameters
    ----------
    page: LTPage
        The page.

    Returns
    -------
    tuple[list[Box], list[Box]]
        Thin boxes, which are lines, and areas.

    """

    thin: list[Box] = []
    areas: list[Box] = []

    def look_at(items: Iterable[LTItem]) -> None:
        """Go through the items of the page or of a figure on it.

        Parameters
        ----------
        items: Iterable[LTItem]
            The items.

        """

        for item in items:
            if isinstance(item, LTFigure):
                look_at(item)
                continue
            if not isinstance(item, (LTCurve, LTImage)):
                continue
            box = Box(*(round(value, 1) for value in item.bbox))
            wide, high = item.x1 - item.x0, item.y1 - item.y0
            is_thin = (
                wide > _SHORTEST_RULE and high < _THIN
                or high > _SHORTEST_UPRIGHT and wide < _THIN
            )
            if isinstance(item, LTImage):
                if is_thin and max(item.srcsize) <= _DOTS:
                    thin.append(box)
            elif len(thin) >= _MOST_LINES:
                continue
            elif (
                wide > _NARROWEST_AREA and high < _THIN
                and (item.linewidth or 0) > _THICK
            ):
                half = item.linewidth / 2
                areas.append(box._replace(
                    y0=round(item.y0 - half, 1), y1=round(item.y1 + half, 1),
                ))
            elif is_thin:
                thin.append(box)
            elif (
                wide > _NARROWEST_AREA and (item.fill or item.stroke)
                and len(areas) < _MOST_AREAS
            ):
                areas.append(box)

    look_at(page)
    return thin, areas


def joined_spans(
    spans: Iterable[tuple[float, float]], gap: float = _GAP,
) -> list[tuple[float, float]]:
    """Join spans that touch.

    Parameters
    ----------
    spans: Iterable[tuple[float, float]]
        Their two ends.
    gap: float, optional
        The largest distance between two spans that touch. Defaults to 4
        points.

    Returns
    -------
    list[tuple[float, float]]
        The joined spans in their order.

    """

    joined: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if joined and start - joined[-1][1] <= gap:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    return joined


def _rules(thin: list[Box], gap: float) -> tuple[Rule, ...]:
    """Put the pieces of horizontal lines together.

    Parameters
    ----------
    thin: list[Box]
        Thin boxes.
    gap: float
        The largest distance between two pieces of a line.

    Returns
    -------
    tuple[Rule, ...]
        The lines from the top.

    """

    levels: list[list[Rule]] = []
    for piece in sorted(
        Rule((box.y0 + box.y1) / 2, box.x0, box.x1) for box in thin
        if box.y1 - box.y0 < _THIN and box.x1 - box.x0 > _SHORTEST_RULE
    ):
        if (
            levels and piece.y - levels[-1][-1].y < _SAME_HEIGHT
            and piece.y - levels[-1][0].y < _THIN
        ):
            levels[-1].append(piece)
        else:
            levels.append([piece])
    rules: list[Rule] = []
    for rule in sorted((
        Rule(sum(piece.y for piece in level) / len(level), start, end)
        for level in levels
        for start, end in joined_spans((piece[1:] for piece in level), gap)
    ), key=lambda rule: -rule.y):
        twin = next((
            index for index in range(len(rules) - 1, -1, -1)
            if rules[index].y - rule.y < _DOUBLE
            and rule.x1 - rule.x0 >= _SHORTEST_DOUBLE
            and abs(rules[index].x0 - rule.x0) <= _SAME_END
            and abs(rules[index].x1 - rule.x1) <= _SAME_END
        ), None)
        if twin is None:
            rules.append(rule)
        else:
            other = rules[twin]
            rules[twin] = Rule(
                (other.y + rule.y) / 2, min(other.x0, rule.x0),
                max(other.x1, rule.x1),
            )
    return tuple(rules)


def _uprights(thin: list[Box]) -> tuple[Upright, ...]:
    """Put the pieces of vertical lines together.

    Parameters
    ----------
    thin: list[Box]
        Thin boxes.

    Returns
    -------
    tuple[Upright, ...]
        The lines from the left.

    """

    groups: list[list[tuple[float, float, float]]] = []
    for piece in sorted(
        ((box.x0 + box.x1) / 2, box.y0, box.y1) for box in thin
        if box.x1 - box.x0 < _THIN and box.y1 - box.y0 > _SHORTEST_UPRIGHT
    ):
        if groups and piece[0] - groups[-1][-1][0] < _DOUBLE:
            groups[-1].append(piece)
        else:
            groups.append([piece])
    return tuple(
        Upright(
            sum(piece[0] for piece in group) / len(group),
            tuple(joined_spans((piece[1:] for piece in group), _THIN)),
        )
        for group in groups
    )


def _joined_areas(areas: list[Box]) -> tuple[Box, ...]:
    """Join shaded areas that stand beside each other, such as cells.

    Parameters
    ----------
    areas: list[Box]
        The areas.

    Returns
    -------
    tuple[Box, ...]
        One area for each row of them.

    """

    rows: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for area in areas:
        rows.setdefault((round(area.y0), round(area.y1)), []).append(
            (area.x0, area.x1)
        )
    return tuple(
        Box(start, float(low), end, float(high))
        for (low, high), spans in rows.items()
        for start, end in joined_spans(spans)
    )


def area_ends(areas: Iterable[Box]) -> list[Rule]:
    """Return the upper and lower ends of shaded areas as lines.

    Parameters
    ----------
    areas: Iterable[Box]
        The areas.

    Returns
    -------
    list[Rule]
        The lines. Those at the same height that touch are one.

    """

    levels: list[list[Rule]] = []
    for edge in sorted(
        Rule(y, area.x0, area.x1) for area in areas for y in (area.y0, area.y1)
    ):
        if levels and edge.y - levels[-1][0].y < 1.5:
            levels[-1].append(edge)
        else:
            levels.append([edge])
    return [
        Rule(sum(edge.y for edge in level) / len(level), start, end)
        for level in levels
        for start, end in joined_spans(edge[1:] for edge in level)
    ]
