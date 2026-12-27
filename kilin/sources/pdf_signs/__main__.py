"""List the characters of a PDF whose signs need a look.

With only a PDF, this lists the characters for which KíLín has no sign. If
KíLín reads a wrong sign, give this sign as well: the list then shows which
characters are read like that.

Key Features
------------

- **Where to look**

    For each character: the page, the font, what the PDF says, what KíLín
    reads, and the text around it.

- **What to add**

    A line for the table, in which only the signs are missing.

Module Structure
----------------

- ``main``

    Read the arguments and write the list.

Notes
-----
``docs/pdf_signs.md`` explains what to do with the list.

Examples
--------
Run it from a checkout, here for all signs without a name, and for a "¢" that
is a "′" on the page::

    python -m kilin.sources.pdf_signs paper.pdf
    python -m kilin.sources.pdf_signs paper.pdf ¢

"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import re
import sys
from typing import Final

from pdfminer.converter import PDFPageAggregator
from pdfminer.layout import LTChar, LTContainer, LTFigure, LTTextLine

from kilin.sources._extraction import _UNMAPPED_GLYPH
from kilin.sources.extensions._pdf_layout import read_pages
from kilin.sources.pdf_signs import said_by_pdf

__all__ = ["main"]

# Letters to show on each side of a character.
_AROUND: Final[int] = 16
_NO_SIGN: Final[re.Pattern[str]] = re.compile(
    _UNMAPPED_GLYPH.pattern + "|\ufffd"
)


@dataclass(slots=True)
class _Seen:
    """A character of a font, and the first place where it stands.

    Attributes
    ----------
    font: str
        Name of the font.
    said: str
        What the PDF says, as the table names it.
    read: str
        What KíLín reads.
    page: int
        Number of the page.
    around: str
        The text around it.
    times: int, optional
        How often it was seen. Defaults to ``0``.

    """

    font: str
    said: str
    read: str
    page: int
    around: str
    times: int = 0


class _Characters(PDFPageAggregator):
    """Note for each letter on a page what the PDF says about it."""

    def render_char(self, *place: object) -> float:
        """Put a character on the page.

        Parameters
        ----------
        *place: object
            What ``pdfminer.six`` says: the place, the font, its size, its
            width and height, the number of the character, and its color.

        Returns
        -------
        float
            Width of the character.

        """

        width = super().render_char(*place)
        _, font, _, _, _, number, *_ = place
        self.cur_item._objs[-1].kilin_character = (
            font.kilin_characters.get(number)
        )
        return width


def main(arguments: Sequence[str] | None = None) -> int:
    """List the characters of a PDF whose signs need a look.

    Parameters
    ----------
    arguments: Sequence[str] | None, optional
        Arguments of the command line. Defaults to ``None``, those of the
        program.

    Returns
    -------
    int
        Exit status: 0, or 1 if the PDF cannot be read.

    """

    parser = argparse.ArgumentParser(
        prog="python -m kilin.sources.pdf_signs",
        description="List the characters of a PDF whose signs need a look.",
    )
    parser.add_argument("file", help="the PDF")
    parser.add_argument(
        "sign", nargs="?", help="a sign that KíLín reads where the page shows"
        " another one; without it, list the characters without a sign",
    )
    options = parser.parse_args(arguments)
    try:
        found = _collect(options.file, options.sign)
    except Exception as error:  # Damage gives errors of many kinds.
        print(f"Cannot read {options.file}: {error}")
        return 1
    if not found:
        print("KíLín has a sign for every character." if options.sign is None
              else f"KíLín does not read {options.sign!r} in this PDF.")
        return 0
    rows = [("Page", "Font", "The PDF says", "KíLín reads", "Times", "Text")]
    lines: dict[str, list[_Seen]] = {}
    for seen in found:
        rows.append((
            str(seen.page), seen.font, repr(seen.said), repr(seen.read),
            str(seen.times), seen.around,
        ))
        lines.setdefault(seen.font, []).append(seen)
    widths = [max(len(row[column]) for row in rows) for column in range(5)]
    for row in rows:
        cells = [cell.ljust(width) for cell, width in zip(row, widths)]
        print("  ".join([*cells, row[5]]))
    print("\nLines for the table, with the signs that the page shows:")
    for font, characters in lines.items():
        signs = ", ".join(f'{seen.said!r}: "?"' for seen in characters)
        print(f'Font("{font}", {{{signs}}}, '
              f'"DOI, page {characters[0].page}"),')
    return 0


def _collect(file: str, sign: str | None) -> list[_Seen]:
    """Collect the characters to list.

    Parameters
    ----------
    file: str
        The PDF.
    sign: str | None
        A sign that KíLín reads, or None for characters without a sign.

    Returns
    -------
    list[_Seen]
        The characters, sorted by font.

    """

    found: dict[tuple[str, str], _Seen] = {}
    for number, page in enumerate(
        read_pages(file, _device=_Characters), start=1,
    ):
        for letters in _lines(page):
            texts = [letter.get_text() for letter in letters]
            for index, (letter, read) in enumerate(zip(letters, texts)):
                if not isinstance(letter, LTChar) or not (
                    _NO_SIGN.search(read) if sign is None else read == sign
                ):
                    continue
                font, *character = letter.kilin_character or (
                    letter.fontname, None, None, None,
                )
                font = font.partition("+")[2] or font
                said = said_by_pdf(*character) or [read]
                if (font, said[0]) not in found:
                    around = "".join((
                        *texts[max(0, index - _AROUND):index], f"[{read}]",
                        *texts[index + 1:index + 1 + _AROUND],
                    ))
                    found[font, said[0]] = _Seen(
                        font, said[0], read, number, " ".join(around.split()),
                    )
                found[font, said[0]].times += 1
    return [seen for _, seen in sorted(found.items())]


def _lines(item: LTContainer) -> Iterator[list[object]]:
    """Return what stands in one line of a page.

    Parameters
    ----------
    item: LTContainer
        The page, or something on it.

    Yields
    ------
    list[object]
        The letters of a line of text or of a figure, and the spaces between
        them.

    """

    if isinstance(item, (LTTextLine, LTFigure)):
        yield [child for child in item if hasattr(child, "get_text")]
    for child in item:
        if isinstance(child, LTContainer):
            yield from _lines(child)


if __name__ == "__main__":
    # Windows cannot write all signs into a file with its usual encoding.
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
