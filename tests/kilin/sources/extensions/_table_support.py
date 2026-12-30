"""Set a table on the page of a small PDF, and read it as the reader does.

"""

from __future__ import annotations

from collections.abc import Sequence

from pdfminer.layout import LTPage

from kilin.sources._tables import find_tables
from kilin.sources.extensions._pdf_layout import read_pages
from kilin.sources.extensions._pdf_tables import page_with_tables
from tests.kilin.sources._pdf_support import Page, make_pdf

__all__ = [
    "CAPTION", "ROWS", "lines", "read_page", "set_rows", "tables_of",
    "written",
]

LEFTS = (72, 200, 300, 400)
ROWS = (
    ("Dye", "Low dose", "High dose"),
    ("Red", "1.25", "2.50"),
    ("Blue", "3.75", "4.50"),
    ("Green", "5.25", "6.50"),
)
CAPTION = (72, 720, "Table 1. Doses of the dyes in the first room.")


def set_rows(
    rows: Sequence[Sequence[str]], top: float = 690, step: float = 16,
    lefts: Sequence[float] = LEFTS,
) -> list[tuple]:
    """Set the cells of a table.

    Parameters
    ----------
    rows: Sequence[Sequence[str]]
        Their text; an empty one is not set.
    top: float, optional
        Height of the first row. Defaults to 690.
    step: float, optional
        Distance of the rows. Defaults to 16.
    lefts: Sequence[float], optional
        Where the columns begin.

    Returns
    -------
    list[tuple]
        Words with their places, column by column, as in many PDFs.

    """

    return [
        (lefts[column], top - step * row, rows[row][column])
        for column in range(max(map(len, rows))) for row in range(len(rows))
        if column < len(rows[row]) and rows[row][column]
    ]


def lines(*heights: float, left: float = 72, right: float = 480) -> list:
    """Draw horizontal lines.

    Parameters
    ----------
    *heights: float
        Their heights.
    left: float, optional
        Where they begin. Defaults to 72.
    right: float, optional
        Where they end. Defaults to 480.

    Returns
    -------
    list
        The lines.

    """

    return [(left, height, right, height) for height in heights]


def read_page(
    words: Sequence[tuple], shapes: Sequence[tuple] = (),
) -> LTPage:
    """Read a page.

    Parameters
    ----------
    words: Sequence[tuple]
        Its words.
    shapes: Sequence[tuple], optional
        Its lines and shaded areas. Defaults to none.

    Returns
    -------
    LTPage
        The page.

    """

    page, = read_pages(make_pdf(Page(words, shapes)))
    return page


def tables_of(
    words: Sequence[tuple], shapes: Sequence[tuple] = (),
) -> list[str]:
    """Return the tables of a page as the reader writes them.

    Parameters
    ----------
    words: Sequence[tuple]
        Its words.
    shapes: Sequence[tuple], optional
        Its lines and shaded areas. Defaults to none.

    Returns
    -------
    list[str]
        The text of each table.

    """

    text = page_with_tables(read_page(words, shapes)).text
    return [
        text[table.start:table.end].rstrip("\n") for table in find_tables(text)
    ]


def written(rows: Sequence[Sequence[str]]) -> str:
    """Write rows with the mark between two cells.

    Parameters
    ----------
    rows: Sequence[Sequence[str]]
        The cells.

    Returns
    -------
    str
        A line for each row.

    """

    return "\n".join(" | ".join(row).rstrip() for row in rows)
