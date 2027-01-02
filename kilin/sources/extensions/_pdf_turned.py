"""Read text in a PDF that does not go from the left to the right.

The label of an axis goes from below to above, a publisher prints the date of
a download beside the text, and a watermark goes across it. ``pdfminer.six``
only joins letters that stand beside each other, so each letter of such a text
was a line of its own. Here, the letters of each direction are put on a sheet
of their own. It is turned until they stand upright, and is then read like any
page.

Key Features
------------

- **Every direction**

    Text can go up, down or slanting, stand on its head, or follow a curve.

- **The other text stays in order**

    It is read as if the turned text were not there. The label of an axis
    then stands next to what is printed closest to it.

- **Whole lines**

    ``pdfminer.six`` cuts a line of print at a wide space, and at a raised or
    lowered sign. The pieces are put beside each other again.

- **Words in figures**

    ``pdfminer.six`` does not look for words in the figures of a PDF, and
    some PDFs keep a whole page as one. Each figure is read by itself.

- **Only what a reader sees**

    Printers note the name of a file on the part of a sheet that is cut off,
    and the frame of a figure can hide a part of it. Many PDFs have spaces in
    the middle of a word or a link, for which there is no room.

- **Pages that are printed sideways**

    A page with a wide table has nearly all of its text in another direction.
    ``main_direction`` tells how to turn it.

Module Structure
----------------

- ``PageDevice``

    Put the letters of a PDF on its pages.

- ``TurnedBox``

    A text box with another direction.

- ``main_direction``

    The direction of most lines of a page.

Examples
--------
>>> from kilin.sources.extensions._pdf_layout import read_pages
>>> from kilin.sources.extensions._pdf_turned import TurnedBox
>>> labels = [
...     box.get_text() for page in read_pages("paper.pdf") for box in page
...     if isinstance(box, TurnedBox)
... ]

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import math
from typing import Final, NamedTuple

from pdfminer.converter import PDFPageAggregator
from pdfminer.layout import (
    LTChar, LTContainer, LTPage, LTTextBox, LTTextLine,
)
from pdfminer.pdffont import PDFFont
from pdfminer.pdfinterp import PDFTextState
from pdfminer.pdfpage import PDFPage
from pdfminer.utils import (
    MATRIX_IDENTITY, Matrix, Point, Rect, apply_matrix_pt, apply_matrix_rect,
    mult_matrix,
)

__all__ = ["PageDevice", "TurnedBox", "main_direction"]

# Directions are degrees, against the clock: 90 is from below to above.
# A scanned page can be a little crooked. So text along an edge of the page
# can differ by less than this from it.
_CROOKED: Final[float] = 10
# Slanting letters that differ by less than this belong to one text.
_SAME_DIRECTION: Final[float] = 1
# So do letters on a curve. Each of them begins where the one before ends, or
# closer to it than this part of its size, and differs by less than this from
# its direction.
_NEXT: Final[float] = 0.5
_CURVE: Final[float] = 20
# A space is hidden if the letters beside it leave no more than this part of it
# free.
_NO_ROOM: Final[float] = 0.15
# The letters in two pieces of a line of print stand at the same height and
# have the same size. Both can differ by this part of the size. The space
# between the pieces is narrower than this many times the size.
_ALIKE: Final[float] = 0.1
_WIDEST_SPACE: Final[float] = 3
# How a PDF names text that is not printed, as behind the picture of a scan.
_INVISIBLE: Final[int] = 3
# A page is printed sideways if it has at least this many lines that are.
_FEWEST_LINES: Final[int] = 10
# Text boxes with at least this many words show how wide the text is.
_FEWEST_WORDS: Final[int] = 8


class TurnedBox(LTTextBox):
    """A text box whose text has another direction.

    Its lines have their places on the page. The letters in them have those
    on the sheet where they were read, on which they stand upright.

    Attributes
    ----------
    direction: int
        Where its text goes, in degrees: 90 is from below to above, 270 from
        above to below.

    """

    def __init__(self, box: LTTextBox, direction: int, back: Matrix) -> None:
        """Bring a text box from its sheet to the page.

        Parameters
        ----------
        box: LTTextBox
            The box on the sheet.
        direction: int
            Where its text goes.
        back: Matrix
            How to turn the sheet back.

        """

        super().__init__()
        self.direction = direction
        for line in box:
            line.set_bbox(apply_matrix_rect(back, line.bbox))
            self.add(line)


class _Sheet(NamedTuple):
    """The letters of a page or a figure that go in one direction.

    Attributes
    ----------
    page: LTPage
        The turned page with these letters only.
    visible: Rect
        The part of it that a reader sees.
    turn: Matrix
        How to bring a place on the page to the sheet.
    back: Matrix
        How to bring it back.

    """

    page: LTPage
    visible: Rect
    turn: Matrix
    back: Matrix


class _Letter(NamedTuple):
    """Where a letter stands.

    Attributes
    ----------
    letter: LTChar
        The letter.
    item: LTContainer
        The page or the figure that has it.
    sheet: _Sheet
        Its sheet.
    direction: int
        Its own direction.
    start: Point
        Where it begins on the sheet.
    end: Point
        Where the next letter of its text begins there.

    """

    letter: LTChar
    item: LTContainer
    sheet: _Sheet
    direction: int
    start: Point
    end: Point


class _Piece(NamedTuple):
    """A line of print, or the part of it that ``pdfminer.six`` has found.

    Attributes
    ----------
    line: LTTextLine
        The piece.
    base: float
        The height at which its largest letter stands.
    size: float
        The size of this letter.
    way: float
        How far it goes from its first letter to its last one: to the right,
        or to the left if this is negative.

    """

    line: LTTextLine
    base: float
    size: float
    way: float

    def is_in_line_with(self, other: _Piece) -> bool:
        """Tell whether another piece stands at the same height.

        Parameters
        ----------
        other: _Piece
            The other piece, anywhere to the left or to the right.

        Returns
        -------
        bool
            True if it does. The ends of the letters do not count, because
            they differ from font to font.

        """

        return abs(self.base - other.base) <= _ALIKE * max(
            self.size, other.size,
        )

    def is_beside(self, other: _Piece) -> bool:
        """Tell whether another piece is the next one in a line of print.

        Parameters
        ----------
        other: _Piece
            The other piece.

        Returns
        -------
        bool
            True if it stands at the same height, has letters of the same size
            and is as close as a word.

        """

        size = max(self.size, other.size)
        space = max(
            self.line.x0 - other.line.x1, other.line.x0 - self.line.x1,
        )
        return (
            self.is_in_line_with(other)
            and abs(self.size - other.size) <= _ALIKE * size
            and space < _WIDEST_SPACE * size
        )


class PageDevice(PDFPageAggregator):
    """Put the letters of a PDF on its pages.

    Attributes
    ----------
    letter: LTChar
        The letter that was read last.

    """

    letter: LTChar
    _last: _Letter | None = None
    # The last letter that is no space, and the spaces behind it.
    _word: _Letter | None = None
    _spaces: tuple[_Letter, ...] = ()

    def begin_page(self, page: PDFPage, ctm: Matrix) -> None:
        """Begin a page without any text.

        Parameters
        ----------
        page: PDFPage
            The page.
        ctm: Matrix
            How the PDF places what is on it.

        """

        super().begin_page(page, ctm)
        self._page = self.cur_item
        # What a reader sees of the page, and of the figures that are open.
        self._visible = [_overlap(
            self._page.bbox, apply_matrix_rect(ctm, page.cropbox),
        )]
        # For the page and for each figure on it, the sheets by direction.
        self._sheets: dict[LTContainer, dict[int, _Sheet]] = {
            self._page: {0: _Sheet(
                self._page, self._visible[0], MATRIX_IDENTITY, MATRIX_IDENTITY,
            )},
        }

    def begin_figure(self, name: str, bbox: Rect, matrix: Matrix) -> None:
        """Begin a figure.

        Parameters
        ----------
        name: str
            Its name in the PDF.
        bbox: Rect
            Its frame. What is outside of it cannot be seen.
        matrix: Matrix
            How the PDF places it.

        """

        super().begin_figure(name, bbox, matrix)
        self._visible.append(_overlap(self._visible[-1], apply_matrix_rect(
            mult_matrix(matrix, self.ctm), bbox,
        )))

    def end_figure(self, name: str) -> None:
        """End a figure.

        Parameters
        ----------
        name: str
            Its name in the PDF.

        """

        super().end_figure(name)
        self._visible.pop()

    def render_string(self, state: PDFTextState, *more: object) -> None:
        """Print a text.

        Parameters
        ----------
        state: PDFTextState
            Its font, and how it is printed.
        *more: object
            Its letters and its color.

        """

        self._invisible = state.render == _INVISIBLE
        super().render_string(state, *more)

    def render_char(
        self, matrix: Matrix, font: PDFFont, fontsize: float, scaling: float,
        *more: object,
    ) -> float:
        """Put a letter on the page, or on the sheet of its direction.

        Parameters
        ----------
        matrix: Matrix
            Its place and direction.
        font: PDFFont
            Its font.
        fontsize: float
            The size of the font.
        scaling: float
            How wide it is printed.
        *more: object
            What else ``pdfminer.six`` says about it: how much it is raised,
            its number in the font, and its color.

        Returns
        -------
        float
            Width of the letter.

        """

        direction = _direction(matrix, fontsize * scaling)
        sheet = self._sheet(direction, matrix[4:])
        matrix = mult_matrix(matrix, sheet.turn)
        letters = sheet.page._objs
        item, self.cur_item = self.cur_item, sheet.page
        try:
            width = super().render_char(
                matrix, font, fontsize, scaling, *more
            )
        finally:
            self.cur_item = item
        self.letter = letters[-1]
        left, low, right, high = sheet.visible
        if not (
            self.letter.x0 < right and self.letter.x1 > left
            and self.letter.y0 < high and self.letter.y1 > low
        ):
            letters.pop()
            return width
        self._last = now = _Letter(self.letter, item, sheet, direction, *(
            apply_matrix_pt(matrix, (way, 0)) for way in (0, width)
        ))
        if self.letter.get_text() == " ":
            # The letters of a scan have only about the right places.
            if not self._invisible:
                self._spaces = (*self._spaces, now)
        else:
            self._leave_out_spaces(now)
            self._word, self._spaces = now, ()
        return width

    def _leave_out_spaces(self, now: _Letter) -> None:
        """Leave out the spaces that lie below the letters beside them.

        A PDF can have them to say where a link or a word may be divided, or
        below the joined letters "fi". If a word ends there after all, the
        distance between the letters shows it. They stay if a reader sees one
        of them: some PDFs fill a line with spaces, up to a date at its end.

        Parameters
        ----------
        now: _Letter
            The letter behind the spaces.

        """

        word = self._word
        if not word:
            return
        (left, line), (right, height) = word.end, now.start
        near = _NEXT * word.letter.height
        if abs(height - line) > near or right < left - near:
            return
        for space in self._spaces:
            start, end = space.start[0], space.end[0]
            free = min(end, right) - max(start, left)
            if (
                space.sheet is not now.sheet or end <= start
                or free > _NO_ROOM * (end - start)
            ):
                return
        for space in self._spaces:
            now.sheet.page._objs.remove(space.letter)

    def _sheet(self, direction: int, start: Point) -> _Sheet:
        """Return the sheet for a letter.

        Parameters
        ----------
        direction: int
            Where the letter goes.
        start: Point
            Where it begins on the page.

        Returns
        -------
        _Sheet
            The sheet of the page, or of the figure that is drawn now. It can
            already have letters. Slanting letters come to those with almost
            the same direction, and a letter on a curve to the one before it.

        """

        last = self._last
        if (
            last and last.item is self.cur_item
            and 180 - abs(abs(last.direction - direction) - 180) < _CURVE
            and math.dist(
                last.end, apply_matrix_pt(last.sheet.turn, start),
            ) < _NEXT * last.letter.height
        ):
            return last.sheet
        sheets = self._sheets.setdefault(self.cur_item, {})
        for known, sheet in sheets.items():
            if abs(known - direction) <= _SAME_DIRECTION:
                return sheet
        angle = math.radians(direction)
        # Without the rounding, the parts of a line that goes up would not
        # stand at the same height on the sheet.
        cosine, sine = round(math.cos(angle), 9), round(math.sin(angle), 9)
        turn = (cosine, -sine, sine, cosine, 0, 0)
        sheet = sheets[direction] = _Sheet(
            LTPage(0, apply_matrix_rect(turn, self._page.bbox)),
            apply_matrix_rect(turn, self._visible[-1]), turn,
            (cosine, sine, -sine, cosine, 0, 0),
        )
        return sheet

    def end_page(self, page: PDFPage) -> None:
        """Find the words on the page and on its sheets.

        Parameters
        ----------
        page: PDFPage
            The page.

        """

        super().end_page(page)
        groups: list[tuple[list[LTTextBox], list[TurnedBox]]] = []
        for sheets in self._sheets.values():
            upright, turned = [], []
            for direction, sheet in sheets.items():
                if sheet.page is not self.result:
                    sheet.page.analyze(self.laparams)
                boxes = _with_whole_lines(
                    box for box in sheet.page if isinstance(box, LTTextBox)
                )
                if direction:
                    turned += [
                        TurnedBox(box, direction, sheet.back) for box in boxes
                    ]
                else:
                    upright = boxes
            groups.append((upright, turned))
        self.result._objs = [*_in_order(self.result, groups), *(
            item for item in self.result if not isinstance(item, LTTextBox)
        )]


def _overlap(area: Rect, part: Rect) -> Rect:
    """Return the part of an area that a reader sees.

    Parameters
    ----------
    area: Rect
        A page, or the visible part of it.
    part: Rect
        What the PDF says to show of it: a part of the page, or the frame of
        a figure.

    Returns
    -------
    Rect
        What is in both. The whole area if there is nothing.

    """

    left, low = max(area[0], part[0]), max(area[1], part[1])
    right, high = min(area[2], part[2]), min(area[3], part[3])
    return (left, low, right, high) if left < right and low < high else area


def _direction(matrix: Matrix, width: float) -> int:
    """Return where the line of a letter goes.

    Parameters
    ----------
    matrix: Matrix
        Place and direction of the letter.
    width: float
        Its width in the font, negative if the PDF writes backwards.

    Returns
    -------
    int
        The direction in degrees, or 0 for upright letters. Mirrored letters,
        which some drawings have, count as upright.

    """

    a, b, c, d, _, _ = matrix
    if a * d <= b * c:
        return 0
    if width < 0:
        a, b = -a, -b
    angle = math.degrees(math.atan2(b, a)) % 360
    edge = 90 * round(angle / 90)
    return (edge if abs(angle - edge) < _CROOKED else round(angle)) % 360


def main_direction(page: LTPage) -> int:
    """Return the direction of most lines of a page.

    Parameters
    ----------
    page: LTPage
        Page of ``PageDevice``.

    Returns
    -------
    int
        90, 180 or 270 if the page is printed sideways or upside down, as
        many pages with a wide table are, and otherwise 0.

    """

    lines = Counter()
    for box in page:
        if isinstance(box, LTTextBox):
            lines[getattr(box, "direction", 0)] += len(box)
    for direction, number in lines.items():
        if (
            direction and direction % 90 == 0 and number >= _FEWEST_LINES
            and number > lines.total() / 2
        ):
            return direction
    return 0


def _with_whole_lines(boxes: Iterable[LTTextBox]) -> list[LTTextBox]:
    """Put the pieces of each line of print beside each other.

    ``pdfminer.six`` sorts the pieces in a text box by their upper end, which
    differs a little from font to font. It joins only what begins, ends or has
    its middle at the same place. So a line can be divided between boxes.

    Parameters
    ----------
    boxes: Iterable[LTTextBox]
        The text boxes of a sheet in reading order.

    Returns
    -------
    list[LTTextBox]
        The boxes with their lines from the left to the right, or from the
        right if the letters go to the left. Boxes that share a line are one
        now, at the place of the one that begins higher, if the narrower one
        shares more than half of its width with the other one. So two columns
        stay apart.

    """

    pieces: dict[LTTextBox, list[_Piece]] = {}
    for box in boxes:
        pieces[box] = []
        for line in box:
            letters = [item for item in line if isinstance(item, LTChar)]
            largest = max(letters, key=lambda letter: letter.size)
            pieces[box].append(_Piece(
                line, largest.matrix[5], largest.size,
                letters[-1].x0 - letters[0].x0,
            ))

    # A piece that comes back can be the next one to another piece.
    is_new = True
    while is_new:
        is_new = False
        for box in list(pieces):
            whole = next((
                other for other, others in pieces.items()
                if other is not box and other.y0 < box.y1 <= other.y1
                and box.hoverlap(other) > min(box.width, other.width) / 2
                and any(
                    piece.is_beside(near)
                    for piece in pieces[box] for near in others
                )
            ), None)
            if whole is not None:
                for piece in pieces[box]:
                    whole.add(piece.line)
                pieces[whole] += pieces.pop(box)
                is_new = True

    for box, parts in pieces.items():
        lines: list[list[_Piece]] = []
        for piece in sorted(parts, key=lambda piece: -piece.line.y1):
            if lines and piece.is_in_line_with(lines[-1][-1]):
                lines[-1].append(piece)
            else:
                lines.append([piece])
        # Hebrew and Arabic begin at the right.
        box._objs = [
            piece.line for line in lines for piece in sorted(
                line, key=lambda piece: piece.line.x0,
                reverse=sum(piece.way for piece in line) < 0,
            )
        ]
    return list(pieces)


def _in_order(
    page: LTPage, groups: list[tuple[list[LTTextBox], list[TurnedBox]]],
) -> list[LTTextBox]:
    """Put all text of a page into its reading order.

    Parameters
    ----------
    page: LTPage
        The page.
    groups: list[tuple[list[LTTextBox], list[TurnedBox]]]
        Its upright text in order and its turned text, and then the same for
        each of its figures.

    Returns
    -------
    list[LTTextBox]
        The text of the page, and behind it that of its figures. Turned text
        at the edge of the page stands before all other text, because it would
        interrupt a sentence elsewhere. Any other turned text, such as the
        label of an axis, stands behind the upright text of its figure or page
        that is closest to it.

    """

    boxes = [box for upright, _ in groups for box in upright]
    texts = [
        box for box in boxes if len(box.get_text().split()) >= _FEWEST_WORDS
    ]
    left = min((box.x0 for box in texts), default=page.x0)
    right = max((box.x1 for box in texts), default=page.x1)
    order: list[LTTextBox] = []
    behind: dict[LTTextBox, list[TurnedBox]] = {}
    for upright, turned in groups:
        for box in turned:
            if box.x1 <= left or box.x0 >= right or not boxes:
                order.append(box)
                continue
            closest = min(
                upright or boxes, key=lambda other, box=box: _gap(box, other),
            )
            behind.setdefault(closest, []).append(box)
    for box in boxes:
        order += [box, *behind.get(box, [])]
    return order


def _gap(one: LTTextBox, other: LTTextBox) -> float:
    """Return how far two text boxes are from each other.

    Parameters
    ----------
    one: LTTextBox
        A box.
    other: LTTextBox
        The other box.

    Returns
    -------
    float
        The distance between their closest points.

    """

    return math.hypot(
        max(one.x0 - other.x1, other.x0 - one.x1, 0),
        max(one.y0 - other.y1, other.y0 - one.y1, 0),
    )
