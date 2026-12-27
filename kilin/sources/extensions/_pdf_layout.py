"""Read the pages of a PDF with the places of their letters.

``pdfminer.six`` finds words, lines and text boxes from the places of the
letters on a page. The reader for PDFs makes the text of its passages from
them. Some tools read the same PDF again, because they need what this text
does not have: which digits are raised, or in which column a line stands. All
of them use ``read_pages``, so they find the same text in the same order.

Key Features
------------

- **One way to read**

    Everything that depends on how a PDF is read stands here once.

- **A fixed order**

    A page gives its text boxes in the same order in every reading.

Module Structure
----------------

- ``read_pages``

    The pages of a PDF, with the places of what is on them.

- ``page_text``

    The text of a page.

Examples
--------
>>> from kilin.sources.extensions._pdf_layout import page_text, read_pages
>>> texts = [page_text(page) for page in read_pages("paper.pdf")]

"""

from __future__ import annotations

from collections.abc import Iterator
from io import BytesIO
from itertools import count
from pathlib import Path

from pdfminer import layout as _pdfminer_layout
from pdfminer.high_level import extract_pages
from pdfminer.layout import (
    LAParams, LTContainer, LTItem, LTPage, LTText, LTTextBox,
)

__all__ = ["page_text", "read_pages"]

_BOX_NUMBERS = count()


def _box_number(box: object) -> int:
    """Number the text boxes of a page in the order in which they are found.

    Parameters
    ----------
    box: object
        Text box, or a group of them.

    Returns
    -------
    int
        The number of this box, always the same.

    Notes
    -----
    To find the reading order, ``pdfminer.six`` joins the closest boxes
    first. Among pairs at the same distance, as in a table, it takes the one
    with the lowest ``id()``: an address in memory, which differs each time.
    So the same page could give another text in the next reading.

    """

    if not hasattr(box, "kilin_number"):
        box.kilin_number = next(_BOX_NUMBERS)
    return box.kilin_number


# The version of pdfminer.six is fixed, and the module uses ``id()`` for
# nothing else.
_pdfminer_layout.id = _box_number


def read_pages(file: Path | str | bytes) -> Iterator[LTPage]:
    """Read the pages of a PDF one after the other.

    Parameters
    ----------
    file: pathlib.Path | str | bytes
        The PDF on disk or its content.

    Yields
    ------
    LTPage
        A page with its text boxes in reading order, their lines and
        letters, and the lines and pictures that are drawn on it.

    Raises
    ------
    Exception
        Damaged files give errors of many kinds, also after some pages.

    """

    yield from extract_pages(
        BytesIO(file) if isinstance(file, bytes) else file,
        laparams=LAParams(),
    )


def page_text(page: LTPage) -> str:
    """Write the text of a page as ``pdfminer.six`` does.

    Parameters
    ----------
    page: LTPage
        Page of ``read_pages``.

    Returns
    -------
    str
        The text boxes in reading order, with an empty line after each of
        them, and the letters in figures.

    """

    def parts(item: LTItem) -> Iterator[str]:
        """Go through what an element of the page consists of.

        Parameters
        ----------
        item: LTItem
            The page, or something on it.

        Yields
        ------
        str
            Pieces of its text.

        """

        if isinstance(item, LTContainer):
            for child in item:
                yield from parts(child)
        elif isinstance(item, LTText):
            yield item.get_text()
        if isinstance(item, LTTextBox):
            yield "\n"

    return "".join(parts(page))
