"""Keep what publishers print around a paper apart from its text.

A page of a paper often has lines that are not by its authors: at the edge, who
downloaded the file and when, or "Author Manuscript"; across the page, that
the article is still in press. They stand on each page, and in its text they
would interrupt a sentence. This package calls them marks. It takes them out
of the text of the pages, and writes each one once, with the pages that have
it. In a project they are a passage of their own, so that a question about them
still finds them, and tools that read what the authors wrote can leave them
out.

Key Features
------------

- **Without a list of publishers**

    Turned text is a mark if the same text stands at the edge of several
    pages, or across most of them.

- **A table that grows**

    ``table`` has the lines that are printed like the text, and only data. A
    new format is an entry there.

- **Read again after a change**

    ``FINGERPRINT`` changes with each new entry, so that KíLín then reads the
    PDFs of a project again, once.

Module Structure
----------------

- ``PageText`` and ``TextBox``

    The text of a page, with its places.

- ``take_out_marks``

    Take the marks out of the text of all pages.

- ``Mark``

    What it finds.

- ``marks_text`` and ``split_marks``

    Write the marks behind the text of a page, and find them again.

- ``authors_text`` and ``authors_passages``

    What is left of a text or of some passages without the marks.

- ``MARKS_KIND``

    The kind of a passage with marks.

- ``FINGERPRINT``

    Identifies the present table.

- ``table``

    The lines of publishers, each with a paper in which it can be seen.

- ``__main__``

    List what stands around the text of a PDF.

Notes
-----
See ``docs/paper_formats.md`` for how to add a format.

Examples
--------
>>> from kilin.sources.pdf_marks import Mark, marks_text, split_marks
>>> marks = marks_text([Mark("Loan copy", (1, 2, 3, 5))])
>>> marks
'[Stamp on pages 1 to 3 and 5: Loan copy]'
>>> split_marks(f"The ferry left at noon.\\n\\n{marks}")[0]
'The ferry left at noon.\\n\\n'

"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Container, Iterable, Iterator, Sequence
from hashlib import sha256
from itertools import groupby
import re
from typing import Final, NamedTuple, Protocol, TypeVar

from kilin.sources.pdf_marks.table import NOTICES, Notice
from kilin.sources.typed_signs import INVISIBLE

__all__ = [
    "FINGERPRINT", "MARKS_KIND", "Mark", "PageText", "TextBox",
    "authors_passages", "authors_text", "marks_text", "split_marks",
    "take_out_marks",
]

FINGERPRINT: Final[str] = sha256(
    ascii([(notice.pattern, notice.is_text) for notice in NOTICES]).encode()
).hexdigest()[:12]
MARKS_KIND: Final[str] = "pdf_marks"

# Lines with at least this many words show how wide the text of a paper is. One
# line in twenty can be wider. With fewer such lines, for instance in a scan
# without text, the outer tenth of a page is its edge.
_FEWEST_WORDS: Final[int] = 6
_FEWEST_LINES: Final[int] = 20
_WIDER_LINES: Final[float] = 0.05
_OUTER_PART: Final[float] = 0.1
# A mark at the edge stands on two pages or more, at the same height: its
# middle differs by less than this part of the height of the page.
_FEWEST_PAGES: Final[int] = 2
_SAME_HEIGHT: Final[float] = 0.01
# A mark across the page is at least this wide and high, and stands on half of
# the pages.
_ACROSS: Final[float] = 0.2
_MOST_PAGES: Final[float] = 0.5
# Notices stand in this part of a page at its upper and its lower end, and go
# over at most four lines. Pieces of one line differ in height by less than
# this part of their size.
_MARGIN: Final[float] = 0.12
_MOST_ROWS: Final[int] = 4
_SAME_ROW: Final[float] = 0.4

_NOTICES: Final[tuple[tuple[re.Pattern[str], Notice], ...]] = tuple(
    (re.compile(notice.pattern), notice) for notice in NOTICES
)
_INVISIBLE: Final = str.maketrans("", "", INVISIBLE)
# What stands in front of each mark. Questions are seldom about these two
# words. A label with "printed" or "edge" would put the marks of all papers
# before the passages about printed electrodes, or the edge of a cell.
_STAMP, _WATERMARK = "Stamp", "Watermark"
_MARKS: Final[re.Pattern[str]] = re.compile(
    rf"(?:^\[(?:{_STAMP}|{_WATERMARK}) on pages? \d[^:\n]*: .*\]\n?)+\Z",
    re.MULTILINE,
)


class TextBox(NamedTuple):
    """A text box of a page.

    Attributes
    ----------
    lines: tuple[tuple[tuple[float, float, float, float], str], ...]
        Its lines with their ends. The places are the left, lower, right and
        upper end, in points from the lower left corner of the page.
    direction: int, optional
        Where its text goes, in degrees against the clock: 90 is from below to
        above. Defaults to ``0``, from the left to the right.

    """

    lines: tuple[tuple[tuple[float, float, float, float], str], ...]
    direction: int = 0


class PageText(NamedTuple):
    """The text of a page.

    Attributes
    ----------
    width, height: float
        Size of the page in points.
    boxes: tuple[TextBox, ...]
        Its text boxes in reading order.

    """

    width: float
    height: float
    boxes: tuple[TextBox, ...]

    @property
    def text(self) -> str:
        """Return the text with an empty line behind each box.

        Returns
        -------
        str
            The lines of all boxes.

        """

        return "".join(
            f"{''.join(text for _, text in box.lines)}\n"
            for box in self.boxes if box.lines
        )


class Mark(NamedTuple):
    """What a publisher prints around the text of several pages.

    Attributes
    ----------
    text: str
        What it says, in one line.
    pages: tuple[int, ...]
        The pages that have it, counted from one.
    is_across: bool, optional
        Whether it stands across the pages, as a watermark does, and not at
        their edge. Defaults to False.

    """

    text: str
    pages: tuple[int, ...]
    is_across: bool = False


class _Piece(NamedTuple):
    """A text that can be a mark, on one page.

    Attributes
    ----------
    text: str
        The text in one line.
    page: int
        Position of its page.
    lines: tuple[tuple[int, int], ...]
        Its lines: the position of a text box, and that of a line in it.
    height: float
        The height of its middle, as a part of the page.
    is_across: bool
        Whether it stands across the page.
    notice: Notice | None
        The entry of the table that it matches, if any.

    """

    text: str
    page: int
    lines: tuple[tuple[int, int], ...]
    height: float
    is_across: bool
    notice: Notice | None


def take_out_marks(
    pages: Sequence[PageText],
) -> tuple[list[PageText], list[Mark]]:
    """Take the marks out of the text of all pages.

    Parameters
    ----------
    pages: Sequence[PageText]
        All pages of a PDF.

    Returns
    -------
    tuple[list[PageText], list[Mark]]
        The pages without the marks, and the marks in the order in which they
        are found. A line without any meaning (``Notice.is_text``) is on
        neither side.

    """

    found: dict[str, list[_Piece]] = defaultdict(list)
    for piece in _pieces(pages):
        found[piece.text.casefold()].append(piece)
    boxes = _boxes_with(pages, found)
    marks: list[Mark] = []
    taken: set[tuple[int, int, int]] = set()
    for text, pieces in found.items():
        notice = pieces[0].notice
        upright = {
            page for page, box in boxes[text]
            if not pages[page].boxes[box].direction
        }
        if not notice and not _repeats(pieces, len(pages), len(upright)):
            continue
        places = {
            (piece.page, *line) for piece in pieces for line in piece.lines
        } | {
            (page, box, line) for page, box in boxes[text]
            for line in range(len(pages[page].boxes[box].lines))
        }
        taken |= places
        if not notice or notice.is_text:
            marks.append(Mark(
                pieces[0].text,
                tuple(sorted({page + 1 for page, _, _ in places})),
                pieces[0].is_across,
            ))
    return [
        page._replace(boxes=tuple(
            box._replace(lines=tuple(
                line for place, line in enumerate(box.lines)
                if (number, index, place) not in taken
            )) for index, box in enumerate(page.boxes)
        )) for number, page in enumerate(pages)
    ], marks


def _boxes_with(
    pages: Sequence[PageText], texts: Container[str],
) -> dict[str, list[tuple[int, int]]]:
    """Find all text boxes with certain texts, wherever they stand.

    A page that is printed sideways has the mark of the other pages in another
    direction, and maybe at another end.

    Parameters
    ----------
    pages: Sequence[PageText]
        All pages of a PDF.
    texts: Container[str]
        The texts in small letters.

    Returns
    -------
    dict[str, list[tuple[int, int]]]
        For each text the positions of its pages, and of the box on them.

    """

    boxes: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for number, page in enumerate(pages):
        for index, box in enumerate(page.boxes):
            text = _one_line(text for _, text in box.lines).casefold()
            if text in texts:
                boxes[text].append((number, index))
    return boxes


def _one_line(texts: Iterator[str]) -> str:
    """Write lines as one, without signs that nobody sees.

    Parameters
    ----------
    texts: Iterator[str]
        The lines.

    Returns
    -------
    str
        The text with single spaces.

    """

    return " ".join(" ".join(texts).translate(_INVISIBLE).split())


def _pieces(pages: Sequence[PageText]) -> Iterator[_Piece]:
    """Find what can be a mark on each page.

    Parameters
    ----------
    pages: Sequence[PageText]
        All pages of a PDF.

    Yields
    ------
    _Piece
        Turned text at the edge or across the page, and lines that the table
        has. Those can be turned as well, and then stand anywhere.

    """

    area = _text_area(pages)
    for number, page in enumerate(pages):
        for index, box in enumerate(page.boxes):
            if not box.direction or not box.lines:
                continue
            x0, y0, x1, y1 = _place(box, page)
            is_across = (
                box.direction % 90 != 0 and min(x1 - x0, y1 - y0) >= _ACROSS
            )
            lines = _lines(index, box)
            notices = [
                notice._replace(is_across=is_across)
                for notice in _notices(number, [[line] for line in lines])
            ]
            yield from notices
            if not notices and (is_across or _is_at_edge(box, page, area)):
                yield _Piece(
                    _one_line(text for _, text, _ in lines), number,
                    tuple(line for _, _, line in lines), (y0 + y1) / 2,
                    is_across, None,
                )
        for rows in _margins(page):
            yield from _notices(number, rows)


# A line with its place, and its position on the page.
_Line = tuple[tuple[float, float, float, float], str, tuple[int, int]]


def _lines(index: int, box: TextBox) -> list[_Line]:
    """Return the lines of a text box with their positions.

    Parameters
    ----------
    index: int
        Position of the box on its page.
    box: TextBox
        The box.

    Returns
    -------
    list[_Line]
        Its lines.

    """

    return [
        (place, text, (index, number))
        for number, (place, text) in enumerate(box.lines)
    ]


def _place(box: TextBox, page: PageText) -> tuple[float, float, float, float]:
    """Return where a text box stands on its page.

    Parameters
    ----------
    box: TextBox
        A box with lines.
    page: PageText
        Its page.

    Returns
    -------
    tuple[float, float, float, float]
        Its left, lower, right and upper end, as parts of the page.

    """

    lefts, bottoms, rights, tops = zip(*(place for place, _ in box.lines))
    return (
        min(lefts) / page.width, min(bottoms) / page.height,
        max(rights) / page.width, max(tops) / page.height,
    )


def _is_at_edge(
    box: TextBox, page: PageText, area: tuple[float, float],
) -> bool:
    """Tell whether a text box stands beside the text of the paper.

    Parameters
    ----------
    box: TextBox
        A box with lines.
    page: PageText
        Its page.
    area: tuple[float, float]
        Where the text begins and ends, from ``_text_area``.

    Returns
    -------
    bool
        True if all of the box is to the left or to the right of the text.

    """

    x0, _, x1, _ = _place(box, page)
    left, right = area
    return x1 <= left or x0 >= right


def _text_area(pages: Sequence[PageText]) -> tuple[float, float]:
    """Find where the text of a paper begins and ends.

    Parameters
    ----------
    pages: Sequence[PageText]
        All pages of a PDF.

    Returns
    -------
    tuple[float, float]
        The left and the right end of most of its lines, as parts of the width
        of a page.

    """

    ends = [
        (place[0] / page.width, place[2] / page.width)
        for page in pages for box in page.boxes if not box.direction
        for place, text in box.lines if len(text.split()) >= _FEWEST_WORDS
    ]
    if len(ends) < _FEWEST_LINES:
        return _OUTER_PART, 1 - _OUTER_PART
    wider = int(_WIDER_LINES * len(ends))
    return (
        sorted(left for left, _ in ends)[wider],
        sorted(right for _, right in ends)[-1 - wider],
    )


def _margins(page: PageText) -> list[list[list[_Line]]]:
    """Return what a reader sees at the upper and at the lower end of a page.

    Parameters
    ----------
    page: PageText
        The page.

    Returns
    -------
    list[list[list[_Line]]]
        The lines of print of both ends, from above. A sign from another font,
        or a link, can be a line of its own in the PDF. Such pieces of one
        line of print stand from the left to the right.

    """

    lines = [
        line for index, box in enumerate(page.boxes) if not box.direction
        for line in _lines(index, box)
    ]
    ends = []
    for is_top in (True, False):
        rows: list[list[_Line]] = []
        last = 0.0
        for line in sorted(
            (line for line in lines if (
                line[0][1] > (1 - _MARGIN) * page.height if is_top
                else line[0][3] < _MARGIN * page.height
            )), key=lambda line: -(line[0][1] + line[0][3]),
        ):
            _, low, _, high = line[0]
            middle = (low + high) / 2
            if rows and last - middle < _SAME_ROW * (high - low):
                rows[-1].append(line)
            else:
                rows.append([line])
                last = middle
        ends.append([sorted(row) for row in rows])
    return ends


def _notices(page: int, rows: Sequence[Sequence[_Line]]) -> Iterator[_Piece]:
    """Find the lines that the table has.

    Parameters
    ----------
    page: int
        Position of the page.
    rows: Sequence[Sequence[_Line]]
        Its rows, from above.

    Yields
    ------
    _Piece
        A notice. It can be a row, share a row with the number of the page, or
        go over several rows, and has as few of them as possible.

    """

    parts = [[line] for row in rows for line in row]
    taken: set[tuple[int, int]] = set()
    for lines in (*rows, *parts, *(
        [line for row in rows[start:start + count] for line in row]
        for count in range(2, _MOST_ROWS + 1)
        for start in range(len(rows) - count + 1)
    )):
        places = tuple(place for _, _, place in lines)
        if not taken.isdisjoint(places):
            continue
        text = _one_line(text for _, text, _ in lines)
        notice = next((
            notice for pattern, notice in _NOTICES if pattern.fullmatch(text)
        ), None)
        if notice:
            taken.update(places)
            yield _Piece(text, page, places, 0, False, notice)


def _repeats(pieces: Sequence[_Piece], pages: int, upright: int) -> bool:
    """Tell whether a text is on enough pages to be a mark.

    Parameters
    ----------
    pieces: Sequence[_Piece]
        All places where the text is turned.
    pages: int
        Number of pages of the PDF.
    upright: int
        Number of pages with the same text in the usual direction.

    Returns
    -------
    bool
        True for a text across at least half of the pages, or one that stands
        at the edge of several pages at the same height. The label of an axis
        can also be at the edge, but on each page at another height. The head
        of all pages is turned on those that are printed sideways, and is no
        mark.

    """

    turned = len({piece.page for piece in pieces})
    if pieces[0].is_across:
        return turned >= max(_FEWEST_PAGES, _MOST_PAGES * pages)
    return turned > upright and any(
        len({
            other.page for other in pieces
            if abs(other.height - piece.height) < _SAME_HEIGHT
        }) >= _FEWEST_PAGES for piece in pieces
    )


def marks_text(marks: Sequence[Mark]) -> str:
    """Write marks as text.

    Parameters
    ----------
    marks: Sequence[Mark]
        The marks.

    Returns
    -------
    str
        A line for each of them, such as "[Stamp on pages 1 to 30: Loan copy]"
        or "[Watermark on pages 2 to 9: Draft]". The label tells a date in a
        mark apart from one that the authors wrote.

    """

    return "\n".join(
        f"[{_WATERMARK if mark.is_across else _STAMP} on "
        f"{_page_numbers(mark.pages)}: {mark.text}]" for mark in marks
    )


def _page_numbers(pages: Sequence[int]) -> str:
    """Write the numbers of pages.

    Parameters
    ----------
    pages: Sequence[int]
        The numbers in their order.

    Returns
    -------
    str
        For example "page 3", or "pages 1 to 4, 6 and 8 to 10".

    """

    spans: list[str] = []
    for _, group in groupby(enumerate(pages), lambda item: item[1] - item[0]):
        first, *others = [number for _, number in group]
        if len(others) > 1:
            spans.append(f"{first} to {others[-1]}")
        else:
            spans += map(str, (first, *others))
    *spans, last = spans
    text = f"{', '.join(spans)} and {last}" if spans else last
    return f"page{'s' if len(pages) > 1 else ''} {text}"


def split_marks(text: str) -> tuple[str, str]:
    """Divide the text of a page into the text itself and the marks behind it.

    Parameters
    ----------
    text: str
        The text of a page as KíLín reads it.

    Returns
    -------
    tuple[str, str]
        The text of the page, and that of ``marks_text``. Together they are
        the whole text, so the lines keep their numbers. The second one is
        empty if the page has no marks.

    """

    match = _MARKS.search(text)
    start = match.start() if match else len(text)
    return text[:start], text[start:]


def authors_text(text: str) -> str:
    """Return the text of a PDF without the marks.

    Parameters
    ----------
    text: str
        The text of all pages as KíLín reads it, with a form feed between two
        of them.

    Returns
    -------
    str
        The same pages without what a publisher prints around their text. A
        tool that checks what the authors wrote takes this.

    """

    return "\f".join(split_marks(page)[0] for page in text.split("\f"))


class _Passage(Protocol):
    """A passage or a unit of a file.

    Attributes
    ----------
    kind: str
        What it is.

    """

    kind: str


_P = TypeVar("_P", bound=_Passage)


def authors_passages(passages: Iterable[_P]) -> list[_P]:
    """Leave out the passages with marks.

    Parameters
    ----------
    passages: Iterable[_Passage]
        Passages of any files.

    Returns
    -------
    list[_Passage]
        The others in the same order. A tool that reads a whole document takes
        these.

    """

    return [passage for passage in passages if passage.kind != MARKS_KIND]
