"""Write the tables on a page of a PDF row by row.

``pdfminer.six`` gives the cells of a table in any order, often column by
column. A passage with such text has all the numbers, but nobody can tell what
they belong to. Here, a table with a caption is found from the lines and the
words around the caption, and written as one line for each row.

Key Features
------------

- **Only clear tables**

    A table is written row by row if its columns and rows are clear.
    Otherwise, and without a caption, the text stays as it is.

- **Nothing is lost**

    The words of a table move behind its caption. All other text stays in its
    place.

Module Structure
----------------

- ``text_with_tables``

    The text of a page.

- ``lines_with_tables``

    The same line by line, with the places.

Notes
-----
A table can stand below or above its caption, or beside it. Its frame begins at
the printed line next to the caption and goes to one of the lines after it. All
of these frames are tried, and the one with most cells counts.

Examples
--------
>>> from kilin.sources.extensions._pdf_layout import read_pages
>>> from kilin.sources.extensions._pdf_tables import text_with_tables
>>> texts = [text_with_tables(page) for page in read_pages("paper.pdf")]

"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import pairwise
from statistics import median
from typing import Final, NamedTuple

from pdfminer.layout import LTPage, LTTextBox

from kilin.languages import DOCUMENTS
from kilin.sources._tables import table_text
from kilin.sources.extensions._pdf_columns import (
    Line, Strip, base, free_strips, pieces, print_lines, span,
)
from kilin.sources.extensions._pdf_print import (
    Box, PrintedPage, Rule, TextLine, Word, area_ends, printed_page,
)
from kilin.sources.extensions._pdf_table_rows import (
    MixedCellsError, TableOnPage, UnclearTableError, is_number, read_table,
)
from kilin.sources.extensions._pdf_turned import TurnedBox

__all__ = ["lines_with_tables", "text_with_tables"]

_WORDS: Final = DOCUMENTS.papers

# All distances are points, if nothing else is said.
# A line that can be the end of a table is at least this long.
_SHORTEST_BORDER: Final[float] = 90
# Two lines have the same ends, or almost the same length.
_SAME_END: Final[float] = 7
_SAME_LENGTH: Final[tuple[float, float]] = (0.8, 1.25)
_OVERLAP: Final[float] = 10
# Two lines at this distance with nothing between them belong to two tables.
_BETWEEN_TABLES: Final[tuple[float, float]] = (4.5, 30)
# How far the first line of a table can be from its caption. Lines that are
# this much further away than the nearest one are tried too.
_FARTHEST: Final[float] = 45
_NEXT_LINES: Final[float] = 34
_MOST_CROSSED: Final[int] = 10
# A row below the last shaded one is at most this much further away than two
# lines of print of one cell.
_NEXT_ROW: Final[float] = 1.6
# Rows have several lines of print if there are this many for each row.
_LONG_ROWS: Final[float] = 1.5
# Words beside a table without lines belong to it if most of their lines, and
# not less than three, stand on its lines of print, which can differ by this
# part of their size. Their texts are shorter than this part of the page.
_MOST_BESIDE: Final[float] = 0.8
_FEWEST_BESIDE: Final[int] = 3
_SAME_LINE: Final[float] = 0.2
_SHORT_TEXT: Final[float] = 0.25


class _Caption(NamedTuple):
    """The caption of a table.

    Attributes
    ----------
    lines: tuple[TextLine, ...]
        Its lines, up to the end of the text box. The first ones of a table
        can be among them.
    box: int
        Position of its text box on the page.

    """

    lines: tuple[TextLine, ...]
    box: int


class _Frame(NamedTuple):
    """A place where a table can stand.

    Attributes
    ----------
    distance: float
        How far its first line is from the caption.
    side: int
        Position in ``_SIDES``: where it stands from the caption.
    box: Box
        The place.

    """

    distance: float
    side: int
    box: Box


_BELOW, _ABOVE, _BESIDE = range(3)


def text_with_tables(page: LTPage) -> str:
    """Write the text of a page, with its clear tables row by row.

    Parameters
    ----------
    page: LTPage
        Page of ``_pdf_layout.read_pages``.

    Returns
    -------
    str
        Its text boxes in reading order, with an empty line behind each. A
        clear table stands right behind its caption, with an empty line before
        it.

    """

    # A box can be empty when its words belong to a table.
    return "".join(
        f"{''.join(text for _, text in lines)}\n"
        for lines in _boxes(page) if lines
    )


def lines_with_tables(page: LTPage) -> list[tuple[Box, str]]:
    """Return the lines of a page with their places.

    Parameters
    ----------
    page: LTPage
        Page of ``_pdf_layout.read_pages``.

    Returns
    -------
    list[tuple[Box, str]]
        The same text as ``text_with_tables`` gives. A table is one of the
        texts, at the place of the last line of its caption.

    """

    return [line for lines in _boxes(page) for line in lines]


def _boxes(page: LTPage) -> list[list[tuple[Box, str]]]:
    """Return the text of all text boxes of a page.

    Parameters
    ----------
    page: LTPage
        The page.

    Returns
    -------
    list[list[tuple[Box, str]]]
        The lines of each box with their places, and the tables of the
        captions in it. No table has turned text.

    """

    upright = iter(_texts(page))
    return [
        [(Box(*line.bbox), line.get_text()) for line in box]
        if isinstance(box, TurnedBox) else next(upright)
        for box in page if isinstance(box, LTTextBox)
    ]


def _texts(page: LTPage) -> list[list[tuple[Box, str]]]:
    """Return the text of each text box of a page that is not turned.

    Parameters
    ----------
    page: LTPage
        The page.

    Returns
    -------
    list[list[tuple[Box, str]]]
        The lines of each box with their places, and the tables of the
        captions in it.

    """

    printed = printed_page(page)
    tables: list[tuple[_Caption, TableOnPage]] = []
    captions = _captions(printed)
    if captions:
        try:
            tables = _PageTables(printed, captions).tables()
        except (ArithmeticError, LookupError, ValueError):
            # An unusual page must not cost the text of the whole file.
            tables = []
    moved = {word for _, table in tables for word in table.words}
    texts = []
    for number, lines in enumerate(printed.text_boxes):
        found = [
            (line.box, text) for line in lines if (text := _rest(line, moved))
        ]
        for caption, table in tables:
            if caption.box == number:
                title = "".join(_rest(line, moved) for line in caption.lines)
                found.append((
                    caption.lines[-1].box,
                    "\n" + table_text(table.rows, title),
                ))
        texts.append(found)
    return texts


def _rest(line: TextLine, moved: set[Word]) -> str:
    """Return the text of a line without the words that belong to a table.

    Parameters
    ----------
    line: TextLine
        The line.
    moved: set[Word]
        The words of all tables.

    Returns
    -------
    str
        The text with the end of the line; empty if no word is left.

    """

    rest = [word.text for word in line.words if word not in moved]
    if len(rest) == len(line.words):
        return line.text
    return " ".join(rest) + "\n" if rest else ""


def _captions(page: PrintedPage) -> list[_Caption]:
    """Find the captions of tables on a page.

    Parameters
    ----------
    page: PrintedPage
        The page.

    Returns
    -------
    list[_Caption]
        The captions in reading order. A line such as "Table 1 shows" that
        goes on with a sentence of the line above is none.

    """

    found = []
    for number, lines in enumerate(page.text_boxes):
        for index, line in enumerate(lines):
            before = lines[index - 1].text.rstrip() if index else ""
            if _WORDS.TABLE_CAPTION.match(line.text) and not (
                _WORDS.BEFORE_A_TABLE_NUMBER.search(before)
            ):
                found.append(_Caption(lines[index:], number))
    return found


class _PageTables:
    """Find the tables that belong to the captions of a page."""

    def __init__(self, page: PrintedPage, captions: list[_Caption]) -> None:
        """Collect what can bound a table.

        Parameters
        ----------
        page: PrintedPage
            The page.
        captions: list[_Caption]
            Its captions of tables.

        """

        self.page = page
        self.captions = captions
        self.words = page.words()
        # Printed lines, and the upper and lower ends of shaded areas. A line
        # over the whole page belongs to its layout.
        height = page.bounds.y1
        edges = area_ends(
            area for area in page.areas if area.y1 - area.y0 < 0.6 * height
        )
        self.borders = [
            rule for rule in [*page.rules, *edges]
            if rule.x1 - rule.x0 >= _SHORTEST_BORDER and not (
                rule.x0 < page.bounds.x0 + 4 and rule.x1 > page.bounds.x1 - 4
            )
        ]
        # The words that already belong to a table.
        self.taken: set[Word] = set()

    def tables(self) -> list[tuple[_Caption, TableOnPage]]:
        """Find the tables of all captions.

        Returns
        -------
        list[tuple[_Caption, TableOnPage]]
            The clear tables with their captions. A caption can have several
            tables. Those next to their caption are found first.

        """

        frames = [
            (caption, self._frames(caption)) for caption in self.captions
        ]
        frames.sort(key=lambda item: min(
            (frame.distance for frame in item[1]), default=float("inf")
        ))
        found = []
        for caption, places in frames:
            for table in self._tables_of(caption, places):
                self.taken |= table.words
                found.append((caption, table))
        return found

    def _others(self, caption: _Caption) -> list[Box]:
        """Return the places of the other captions, also those of figures.

        Parameters
        ----------
        caption: _Caption
            The caption whose table is looked for.

        Returns
        -------
        list[Box]
            Where the others begin. No table goes over them.

        """

        starts = [
            other.lines for other in self.captions if other != caption
        ] + [
            lines for lines in self.page.text_boxes
            if lines and _WORDS.FIGURE_CAPTION.match(lines[0].text)
        ]
        return [
            lines[0].box._replace(x1=max(line.box.x1 for line in lines))
            for lines in starts
        ]

    def _frames(self, caption: _Caption) -> list[_Frame]:
        """Find the places where the table of a caption can stand.

        Parameters
        ----------
        caption: _Caption
            The caption.

        Returns
        -------
        list[_Frame]
            The places, the nearest first.

        """

        first = caption.lines[0].box
        lines = self._title(caption)
        size = first.y1 - first.y0
        left = min(line.x0 for line in lines)
        right = max(line.x1 for line in lines)
        # The rest of the line can be another text box.
        for box in sorted(
            line.box for number, box in enumerate(self.page.text_boxes)
            if number != caption.box for line in box
            if min(line.box.y1, first.y1) - max(line.box.y0, first.y0)
            > 0.5 * size
        ):
            if 0 < box.x0 - right < 1.2 * size:
                right = box.x1

        def is_beside(border: Rule) -> bool:
            """Tell whether a line begins to the right of the caption.

            Parameters
            ----------
            border: Rule
                The line.

            Returns
            -------
            bool
                True if it is at the height of the caption.

            """

            width = 0.35 * self.page.bounds.x1
            return abs(border.y - first.y1) < 16 and (
                first.x1 < border.x0 < first.x1 + width
            )

        def distance(border: Rule, side: int) -> float:
            """Return how far a line is from the caption.

            Parameters
            ----------
            border: Rule
                The line.
            side: int
                Where the table stands.

            Returns
            -------
            float
                The distance to the nearest line of the caption.

            """

            if side != _BELOW:
                return abs(border.y - first.y1)
            return min(
                abs(line.y0 - border.y) for line in lines
                if line.y0 >= border.y - 2 or line is lines[0]
            )

        found: list[_Frame] = []
        others = self._others(caption)
        over = [
            border for border in self.borders
            if min(border.x1, right) - max(border.x0, left) > _OVERLAP
        ]
        for side, borders in (
            (_BELOW, [rule for rule in over if rule.y < first.y0 + 2]),
            (_ABOVE, [rule for rule in over if rule.y > first.y1 - 2]),
            (_BESIDE, list(filter(is_beside, self.borders))),
        ):
            # The nearest line of each length and place.
            starts: list[Rule] = []
            for rule in sorted(borders, key=lambda rule: (
                abs(rule.y - first.y1), rule.x0 - rule.x1
            )):
                if not any(_have_same_ends(rule, start) for start in starts):
                    starts.append(rule)
            if not starts:
                continue
            nearest = min(distance(rule, side) for rule in starts)
            up = side == _ABOVE
            found += [
                _Frame(nearest, side, box)
                for start in sorted(starts, key=lambda rule: distance(
                    rule, side
                ))
                if distance(start, side) <= min(
                    _FARTHEST, nearest + _NEXT_LINES
                )
                for box in self._boxes_from(start, up, others)
            ]
            if side != _BESIDE:
                found += self._crossed(starts, side, first)
        return sorted(found, key=lambda frame: frame.distance)

    def _title(self, caption: _Caption) -> list[Box]:
        """Return the places of the lines of a caption.

        Parameters
        ----------
        caption: _Caption
            The caption.

        Returns
        -------
        list[Box]
            Its lines. A bare "Table 1" is as wide as the title below it.

        """

        places = [line.box for line in caption.lines]
        first = places[0]
        if len(places) > 1 or not _WORDS.TABLE_CAPTION_WITHOUT_TITLE.match(
            caption.lines[0].text
        ):
            return places
        below = [
            box for box in map(_around, filter(None, self.page.text_boxes))
            if 0 <= first.y0 - box.y1 < 30
        ]
        if below:
            title = max(below, key=lambda box: box.y1)
            places.append(first._replace(x0=title.x0, x1=title.x1))
        return places

    def _boxes_from(
        self, start: Rule, up: bool, others: list[Box],
    ) -> list[Box]:
        """Go from one line to the next ones that can end a table.

        Parameters
        ----------
        start: Rule
            The line where the table begins.
        up: bool
            Whether the table stands above this line.
        others: list[Box]
            Other captions, where the table must have ended.

        Returns
        -------
        list[Box]
            The boxes to each further line of about the same width, the
            longest first.

        """

        sign = 1 if up else -1
        same = [start]
        for rule in sorted(self.borders, key=lambda rule: sign * rule.y):
            if sign * (rule.y - start.y) <= 0 or not _fits(rule, start):
                continue
            last = same[-1]
            low, high = sorted((rule.y, last.y))
            if any(
                low < box.y0 < high
                and min(box.x1, start.x1) - max(box.x0, start.x0) > _OVERLAP
                for box in others
            ):
                break
            if (
                len(same) > 1
                and _BETWEEN_TABLES[0] < high - low < _BETWEEN_TABLES[1]
                and abs(rule.x0 - last.x0) > _SAME_END
                and abs(rule.x1 - last.x1) > _SAME_END
                and not self._has_words(low, high, rule.x0, rule.x1)
            ):
                # Another table begins.
                break
            same.append(rule)
        boxes = []
        for count in range(len(same), 1, -1):
            if count < len(same) and abs(
                same[count].y - same[count - 1].y
            ) <= 25:
                continue
            rules = same[:count]
            boxes.append(Box(
                min(rule.x0 for rule in rules), min(rule.y for rule in rules),
                max(rule.x1 for rule in rules), max(rule.y for rule in rules),
            ))
        return boxes

    def _has_words(
        self, low: float, high: float, left: float, right: float,
    ) -> bool:
        """Tell whether words stand between two lines.

        Parameters
        ----------
        low: float
            Height of the lower line.
        high: float
            Height of the upper line.
        left: float
            Left end.
        right: float
            Right end.

        Returns
        -------
        bool
            True if the middle of a word is there.

        """

        return any(
            low < word.middle < high and left < (word.x0 + word.x1) / 2 < right
            for word in self.words
        )

    def _crossed(
        self, starts: list[Rule], side: int, caption: Box,
    ) -> list[_Frame]:
        """Find tables with a line below the header and one beside the names.

        Parameters
        ----------
        starts: list[Rule]
            Lines that can stand below the header.
        side: int
            Whether the table stands below or above its caption.
        caption: Box
            The first line of the caption.

        Returns
        -------
        list[_Frame]
            Places that are as wide as the one line and as high as the other,
            the highest ones first. A drawing can have any number of lines, so
            these are only a few.

        """

        found = set()
        for rule in starts:
            for upright in self.page.uprights:
                if not rule.x0 + 8 < upright.x < rule.x1 - 8:
                    continue
                for low, high in upright.pieces:
                    distance = (
                        caption.y0 - high if side == _BELOW
                        else low - caption.y1
                    )
                    if (
                        low < rule.y - 8 and high > rule.y + 4
                        and high - low > 20 and distance < _FARTHEST
                        and (high < caption.y1 if side == _BELOW
                             else low > caption.y1 - 2)
                    ):
                        found.add(_Frame(
                            max(0, distance), side,
                            Box(rule.x0, low, rule.x1, high),
                        ))
        return sorted(
            found, key=lambda frame: (frame.box.y0 - frame.box.y1, frame)
        )[:_MOST_CROSSED]

    def _open_box(self, caption: _Caption) -> Box | None:
        """Find the place of a table without a line at its end.

        Parameters
        ----------
        caption: _Caption
            The caption.

        Returns
        -------
        Box | None
            From the first line below the caption to the last line of print
            that has the same columns. None if there are no columns.

        """

        first = caption.lines[0].box
        starts = [
            rule for rule in [*self.page.rules, *(
                Rule(area.y1, area.x0, area.x1) for area in self.page.areas
                if area.y1 - area.y0 < 60
            )]
            if rule.x1 - rule.x0 >= _SHORTEST_BORDER
            and first.y0 - 60 < rule.y < first.y0 + 2
            and rule.x0 - 25 <= first.x0 <= rule.x1
        ]
        if starts:
            start = max(starts, key=lambda rule: (rule.y, rule.x1 - rule.x0))
            return self._box_with_columns(caption, start)
        # No line at all, as in a scan: it is as wide as the text, or wider.
        top = min(line.box.y0 for line in caption.lines)
        if any(
            rule.x1 - rule.x0 > 60 and top - 200 < rule.y < top
            for rule in self.page.rules
        ):
            return None
        ends = [
            line.box.x1 for lines in self.page.text_boxes
            for line in lines if abs(line.box.x0 - first.x0) < 12
            and line.box.x1 - line.box.x0 > 0.25 * self.page.bounds.x1
        ]
        start = Rule(top, first.x0 - 6, 6 + max(
            median(ends or [0]), *(line.box.x1 for line in caption.lines)
        ))
        box = self._box_with_columns(caption, start)
        if box is None:
            return None
        wider = self._with_words_beside(caption, box)
        return box if wider == start else self._box_with_columns(
            caption, wider
        )

    def _with_words_beside(self, caption: _Caption, box: Box) -> Rule:
        """Find how wide a table without lines is.

        Parameters
        ----------
        caption: _Caption
            The caption, which can be narrower than its table.
        box: Box
            The part of the table below the caption.

        Returns
        -------
        Rule
            Where its upper end is, with the short texts beside the box that
            stand on the same lines of print. The next column of the page and
            what belongs to another caption stay outside.

        """

        left: list[Word] = []
        inside: list[Word] = []
        right: list[Word] = []
        for word in self.words:
            if not box.y0 < word.middle < box.y1:
                continue
            middle = (word.x0 + word.x1) / 2
            if middle < box.x0 - 4:
                left.append(word)
            elif middle > box.x1 + 4:
                right.append(word)
            else:
                inside.append(word)
        heights = [base(line) for line in print_lines(inside)]
        others = [
            other for other in self._others(caption) if other.y1 > box.y0
        ]
        x0, x1 = box.x0, box.x1
        for words, has_caption in (
            (left, any(other.x1 < box.x0 + _OVERLAP for other in others)),
            (right, any(other.x0 > box.x1 - _OVERLAP for other in others)),
        ):
            lines = print_lines(words)
            fitting = sum(
                min(abs(base(line) - height) for height in heights)
                < _SAME_LINE * line[0].size
                and all(
                    end - start < _SHORT_TEXT * self.page.bounds.x1
                    for start, end in map(span, pieces(line))
                ) for line in lines
            )
            if not has_caption and fitting >= max(
                _FEWEST_BESIDE, _MOST_BESIDE * len(lines)
            ):
                x0 = min(x0, *(word.x0 - 6 for word in words))
                x1 = max(x1, *(word.x1 + 6 for word in words))
        return Rule(box.y1, x0, x1)

    def _box_with_columns(self, caption: _Caption, start: Rule) -> Box | None:
        """Go down from a line as long as the print has the same columns.

        Parameters
        ----------
        caption: _Caption
            The caption.
        start: Rule
            The upper end of the table, with its left and right end.

        Returns
        -------
        Box | None
            The place of the table. None if there are no columns.

        """

        top, left, right = start
        floor = self._floor(caption, Box(left, top, right, top))
        lines = print_lines(
            word for word in self.words
            if left - 4 <= (word.x0 + word.x1) / 2 <= right + 4
            and floor < word.middle < top
        )
        if not lines:
            return None
        size = median(word.size for line in lines for word in line)
        table: list[list[Word]] = []
        strips = []
        for line in lines:
            if table and base(table[-1]) - base(line) > 3.2 * size:
                break
            parts = pieces(line)
            start, end = span(line)
            widest = max(
                (other.x0 - one.x1 for one, other in pairwise(line)),
                default=0,
            )
            is_text = end - start > 0.6 * (right - left) and (
                len(parts) == 1 or widest < 1.2 * size
            )
            if is_text or len(parts) < 3 and _crosses(parts, strips):
                break
            table.append(line)
            if len(table) > 1:
                strips = free_strips(table, [], left, right, size)
        if len(table) < 3 or len(strips) < 2:
            return None
        return Box(left, base(table[-1]) - 0.4 * size, right, top)

    def _read(
        self, caption: _Caption, box: Box, side: int | None,
    ) -> TableOnPage:
        """Read the table in a box.

        Parameters
        ----------
        caption: _Caption
            The caption of the table.
        box: Box
            The place.
        side: int | None
            Where it stands from the caption. None for a further table.

        Returns
        -------
        TableOnPage
            The table.

        Raises
        ------
        UnclearTableError
            If there is no clear table, or its words belong to another one.

        """

        first = caption.lines[0].box
        lines = {caption.lines[0].number: first} | {
            line.number: line.box for line in caption.lines
            if (line.box.y0 >= box.y1 - 3 or line.box.y1 <= box.y0 + 3)
            and abs(line.box.x0 - first.x0) < 14
            and not self._is_in_table(line.box, box)
        }
        roof = None
        if side in (_BELOW, _ABOVE) and box.y0 < first.y0:
            roof = min(place.y0 for place in lines.values()) + 1
        table = read_table(self.page, box, [
            word for word in self.words if word.line not in lines
        ], roof)
        if table.words & self.taken:
            raise UnclearTableError("words of another table")
        return table

    def _is_in_table(self, line: Box, table: Box) -> bool:
        """Tell whether a line behind the caption is a line of the table.

        Parameters
        ----------
        line: Box
            Place of the line.
        table: Box
            Place of the table.

        Returns
        -------
        bool
            True if other words stand beside it in the table.

        """

        middle = (line.y0 + line.y1) / 2
        return any(
            line.x1 + word.size < word.x0 < table.x1
            and abs(word.middle - middle) < 0.4 * word.size
            for word in self.words
        )

    def _tables_of(
        self, caption: _Caption, frames: list[_Frame],
    ) -> list[TableOnPage]:
        """Read the tables of a caption.

        Parameters
        ----------
        caption: _Caption
            The caption.
        frames: list[_Frame]
            The places where its table can stand.

        Returns
        -------
        list[TableOnPage]
            The table, and those right after it. Empty if none is clear.

        """

        # Of places at almost the same distance, the one below comes first.
        frames = sorted(frames, key=lambda frame: (
            round(frame.distance / 3), frame.side
        ))
        for side in dict.fromkeys(frame.side for frame in frames):
            boxes = [frame.box for frame in frames if frame.side == side]
            read = [self._try(caption, box, side) for box in boxes]
            tables = [
                (table, box) for table, box in zip(read, boxes)
                if isinstance(table, TableOnPage)
            ]
            if not tables:
                continue
            best, place = max(tables, key=lambda item: item[0].size)
            if side != _ABOVE:
                best, place = self._to_last_row(caption, best, place, side)
            # Larger tables that are there, but cannot be read.
            larger = [
                box for error, box in zip(read, boxes)
                if isinstance(error, MixedCellsError)
            ]
            found = self._with_next(caption, best, place, side)
            if self._leave_numbers(found, larger):
                # The last part can be the header of the next table.
                place = self._without_last_part(place, side)
                table = self._try(caption, place, side)
                found = self._with_next(caption, table, place, side) if (
                    isinstance(table, TableOnPage)
                ) else []
            return [] if self._leave_numbers(found, larger) else found
        box = self._open_box(caption)
        table = self._try(caption, box, _BELOW) if box is not None else None
        return [table] if isinstance(table, TableOnPage) else []

    def _to_last_row(
        self, caption: _Caption, table: TableOnPage, place: Box, side: int,
    ) -> tuple[TableOnPage, Box]:
        """Go on below the last shaded row of a table.

        If every second row is shaded, and no line is printed at the end
        because the table goes on on the next page, the last row can stand
        below the last printed edge.

        Parameters
        ----------
        caption: _Caption
            The caption.
        table: TableOnPage
            The table down to this edge.
        place: Box
            Its place.
        side: int
            Where it stands beside its caption.

        Returns
        -------
        tuple[TableOnPage, Box]
            The table with the rows below the edge, and its place. The same as
            before if what stands there does not fit to its columns, or stands
            further away than its rows do.

        """

        rows = print_lines(table.words)
        if len(rows) < 3 or any(
            abs(rule.y - place.y0) < 2 and rule.x0 < place.x0 + _SAME_END
            for rule in self.page.rules
        ):
            return table, place
        size = median(word.size for word in table.words)
        steps = sorted(base(one) - base(two) for one, two in pairwise(rows))
        farthest = _NEXT_ROW * steps[len(steps) // 5]
        # Whether a line of print with one text can go on with a row.
        has_long_rows = len(rows) > _LONG_ROWS * len(table.rows)
        strips = free_strips(rows, [], place.x0, place.x1, size)
        floor = self._floor(caption, place)
        last = rows[-1]
        for line in print_lines(
            word for word in self.words
            if place.x0 <= (word.x0 + word.x1) / 2 <= place.x1
            and floor < word.middle < place.y0
        ):
            parts = pieces(line)
            if (
                base(last) - base(line) > farthest
                or len(parts) < 2 and (last is rows[-1] or not has_long_rows)
                or _crosses(parts, strips)
            ):
                break
            last = line
        longer = place._replace(y0=base(last) - 0.4 * size)
        more = self._try(caption, longer, side) if (
            last is not rows[-1]
        ) else None
        if isinstance(more, TableOnPage) and (
            more.rows[:len(table.rows)] == table.rows
        ):
            return more, longer
        return table, place

    def _floor(self, caption: _Caption, place: Box) -> float:
        """Find how far down a table can go.

        Parameters
        ----------
        caption: _Caption
            Its caption.
        place: Box
            The place of the table, or of its upper end.

        Returns
        -------
        float
            Height of the next caption below it, or of the end of the text.

        """

        bounds = self.page.bounds
        return max(bounds.y0 + 0.04 * bounds.y1, *(
            box.y0 for box in self._others(caption)
            if box.y0 < place.y1 - 5
            and min(box.x1, place.x1) - max(box.x0, place.x0) > _OVERLAP
        ), 0)

    def _try(
        self, caption: _Caption, box: Box, side: int | None,
    ) -> TableOnPage | UnclearTableError:
        """Read the table in a box, or tell why there is none.

        Parameters
        ----------
        caption: _Caption
            The caption of the table.
        box: Box
            The place.
        side: int | None
            Where it stands from the caption. None for a further table.

        Returns
        -------
        TableOnPage | UnclearTableError
            The table, or the reason.

        """

        try:
            return self._read(caption, box, side)
        except UnclearTableError as error:
            return error

    def _leave_numbers(
        self, tables: list[TableOnPage], larger: list[Box],
    ) -> bool:
        """Tell whether tables have only a part of a larger one.

        Parameters
        ----------
        tables: list[TableOnPage]
            The tables.
        larger: list[Box]
            Places of larger tables that could not be read.

        Returns
        -------
        bool
            True if they leave many words of one of them, and a good part of
            these are numbers. If not, the rest are notes.

        """

        taken = {word for table in tables for word in table.words}
        for box in larger:
            inside = [
                word for word in self.words
                if box.x0 - 4 <= (word.x0 + word.x1) / 2 <= box.x1 + 4
                and box.y0 - 1 <= word.middle <= box.y1 + 1
            ]
            rest = [word for word in inside if word not in taken]
            numbers = sum(is_number([word]) for word in rest)
            if len(rest) > 0.4 * len(inside) and numbers > 0.25 * len(rest):
                return True
        return False

    def _without_last_part(self, box: Box, side: int) -> Box:
        """Leave out what stands behind the last line inside of a table.

        Parameters
        ----------
        box: Box
            Place of the table.
        side: int
            Whether it stands below or above its caption.

        Returns
        -------
        Box
            The place up to this line, seen from the caption.

        """

        inside = [
            rule.y for rule in self.borders
            if box.y0 + _BETWEEN_TABLES[0] < rule.y
            < box.y1 - _BETWEEN_TABLES[0]
            and min(rule.x1, box.x1) - max(rule.x0, box.x0)
            > _SAME_LENGTH[0] * (box.x1 - box.x0)
        ]
        if not inside:
            return box
        if side == _ABOVE:
            return box._replace(y1=max(inside))
        return box._replace(y0=min(inside))

    def _with_next(
        self, caption: _Caption, table: TableOnPage, box: Box, side: int,
    ) -> list[TableOnPage]:
        """Return a table with the further ones of its caption after it.

        Parameters
        ----------
        caption: _Caption
            The caption.
        table: TableOnPage
            Its first table.
        box: Box
            Place of this table.
        side: int
            Where the tables stand from the caption.

        Returns
        -------
        list[TableOnPage]
            The tables. The further ones have other columns.

        """

        found = [(table, box)]
        while side != _BESIDE and (
            following := self._next_table(caption, found, side)
        ) is not None:
            found.append(following)
        return [table for table, _ in found]

    def _next_table(
        self, caption: _Caption, found: list[tuple[TableOnPage, Box]],
        side: int,
    ) -> tuple[TableOnPage, Box] | None:
        """Find the table right after the last one of a caption.

        Parameters
        ----------
        caption: _Caption
            The caption.
        found: list[tuple[TableOnPage, Box]]
            Its tables with their places.
        side: int
            Whether they stand below or above the caption.

        Returns
        -------
        tuple[TableOnPage, Box] | None
            The table and its place, if there is one.

        """

        sign = 1 if side == _ABOVE else -1
        last = found[-1][1]
        edge = last.y1 if side == _ABOVE else last.y0
        taken = {word for table, _ in found for word in table.words}
        for nearest, farthest in (
            _BETWEEN_TABLES,
            # Without a gap, these can be the notes of the table, or its rows.
            (-1, _BETWEEN_TABLES[0]),
        ):
            near = [
                rule for rule in self.borders
                if nearest < sign * (rule.y - edge) < farthest
                and min(rule.x1, last.x1) - max(rule.x0, last.x0)
                > 0.5 * (rule.x1 - rule.x0)
            ]
            if not near:
                continue
            start = min(near, key=lambda rule: sign * rule.y)
            if self._has_words(
                *sorted((edge, start.y)), min(start.x0, last.x0),
                max(start.x1, last.x1),
            ):
                continue
            tables = [
                (table, box) for box in self._boxes_from(
                    start, side == _ABOVE, self._others(caption)
                )
                for table in [self._try(caption, box, None)]
                if isinstance(table, TableOnPage)
                and (nearest > 0 or table.is_complete)
                and not table.words & taken
            ]
            if tables:
                return max(tables, key=lambda item: item[0].size)
        return None


def _crosses(parts: Iterable[Line], strips: Iterable[Strip]) -> bool:
    """Tell whether a text goes over the strip between two columns.

    Parameters
    ----------
    parts: Iterable[list[Word]]
        The pieces of a line of print.
    strips: Iterable[Strip]
        What divides the columns.

    Returns
    -------
    bool
        True if one of the pieces begins before a strip and ends behind it.

    """

    ends = list(map(span, parts))
    return any(
        start < strip.x0 - 1 and end > strip.x1 + 1
        for strip in strips for start, end in ends
    )


def _around(lines: tuple[TextLine, ...]) -> Box:
    """Return the box around the lines of a text box.

    Parameters
    ----------
    lines: tuple[TextLine, ...]
        The lines.

    Returns
    -------
    Box
        Their place.

    """

    return Box(
        min(line.box.x0 for line in lines), min(line.box.y0 for line in lines),
        max(line.box.x1 for line in lines), max(line.box.y1 for line in lines),
    )


def _have_same_ends(one: Rule, other: Rule) -> bool:
    """Tell whether two lines begin and end at the same places.

    Parameters
    ----------
    one: Rule
        A line.
    other: Rule
        Another line.

    Returns
    -------
    bool
        True if both ends differ by a few points at most.

    """

    return (
        abs(one.x0 - other.x0) <= _SAME_END
        and abs(one.x1 - other.x1) <= _SAME_END
    )


def _fits(rule: Rule, start: Rule) -> bool:
    """Tell whether a line can belong to the table of another one.

    Parameters
    ----------
    rule: Rule
        The line.
    start: Rule
        The first line of the table.

    Returns
    -------
    bool
        True if both have the same ends, or one is a little longer.

    """

    if _have_same_ends(rule, start):
        return True
    short, long = sorted((rule, start), key=lambda rule: rule.x1 - rule.x0)
    shares = (rule.x1 - rule.x0) / (start.x1 - start.x0)
    return (
        short.x0 >= long.x0 - _SAME_END and short.x1 <= long.x1 + _SAME_END
        and _SAME_LENGTH[0] < shares < _SAME_LENGTH[1]
    )
