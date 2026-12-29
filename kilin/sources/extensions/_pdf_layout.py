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

- **The signs that the page shows**

    Signs that a PDF leaves to the standard are read as well, and those that
    it loses or names wrongly come from ``kilin.sources.pdf_signs``.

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

from collections.abc import Iterator, Mapping
from contextlib import suppress
from io import BytesIO
from itertools import count
from pathlib import Path
import re
from typing import Final

from pdfminer import layout as _pdfminer_layout
from pdfminer.cmapdb import FileUnicodeMap
from pdfminer.converter import PDFPageAggregator
from pdfminer.encodingdb import EncodingDB
from pdfminer.layout import (
    LAParams, LTContainer, LTItem, LTPage, LTText, LTTextBox,
)
from pdfminer.pdffont import (
    PDFFont, PDFSimpleFont, PDFUnicodeNotDefined,
)
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pdfminer.pdftypes import (
    dict_value, list_value, resolve1, stream_value,
)
from pdfminer.psparser import PSLiteral, literal_name

from kilin.sources.pdf_signs import known_name, printed_sign

__all__ = ["page_text", "read_pages"]

_BOX_NUMBERS = count()
# Numbers that the encoding of Windows does not use. They show a bullet (ISO
# 32000-1, annex D.2).
_BULLETS: Final[tuple[int, ...]] = (127, 129, 141, 143, 144, 157)
# The encoding in the file of a font: a usual one, or a name for each number.
_STANDARD_IN_FILE: Final[re.Pattern[bytes]] = re.compile(
    rb"/Encoding\s+StandardEncoding\s+def"
)
_NAME_IN_FILE: Final[re.Pattern[bytes]] = re.compile(
    rb"dup\s+(\d+)\s*/([^\s/]+)\s+put"
)
# How deep letters go below their line, as a part of the size of the font. More
# than the first is not possible for letters. The others are usual: for most
# fonts, and for one whose large signs begin at the line and hang down.
_TOO_DEEP: Final[float] = 0.7
_USUAL_DEPTH: Final[float] = 0.25
_HANGING_DEPTH: Final[float] = 0.6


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


class _Fonts(PDFResourceManager):
    """Give the characters of the fonts in a PDF their signs."""

    def get_font(
        self, objid: object, spec: Mapping[str, object],
    ) -> PDFFont:
        """Return a font with the signs that the page shows.

        Parameters
        ----------
        objid: object
            Number of the font in the PDF, or None.
        spec: Mapping[str, object]
            What the PDF says about the font.

        Returns
        -------
        PDFFont
            The font. Its ``kilin_characters`` has for each number what the
            PDF says about the character, as ``printed_sign`` takes it.

        """

        font = super().get_font(objid, spec)
        if not hasattr(font, "kilin_characters"):
            font.kilin_characters = _characters(font, spec)
            _write_signs(font)
            _correct_depth(font)
        return font


def _characters(
    font: PDFFont, spec: Mapping[str, object],
) -> dict[int, tuple[str, int | None, str | None, str | None]]:
    """Collect what a PDF says about the characters of a font.

    Parameters
    ----------
    font: PDFFont
        The font as ``pdfminer.six`` reads it.
    spec: Mapping[str, object]
        What the PDF says about it.

    Returns
    -------
    dict[int, tuple[str, int | None, str | None, str | None]]
        For the number of a character: the name of the font, the number if it
        has a meaning, the name of the character, and its text. If the PDF
        only counts the characters in the file of a font and says nothing
        else, the name of number 21 is "g21", as other PDFs write it.

    """

    base = str(getattr(font, "basefont", ""))
    mapped = {}
    if isinstance(font.unicode_map, FileUnicodeMap):
        mapped = font.unicode_map.cid2unichr
    if not isinstance(font, PDFSimpleFont):
        return {
            code: (base, None, None if code in mapped else f"g{code}",
                   mapped.get(code))
            for code in {*font.widths, *mapped}
        }
    names, signs = _encoding(spec)
    return {
        code: (base, code, names.get(code), mapped.get(
            code, None if code in names else signs.get(code),
        ))
        for code in range(256)
    }


def _encoding(
    spec: Mapping[str, object],
) -> tuple[dict[int, str], Mapping[int, str]]:
    """Read which characters a font has at which numbers.

    Parameters
    ----------
    spec: Mapping[str, object]
        What the PDF says about the font.

    Returns
    -------
    tuple[dict[int, str], Mapping[int, str]]
        The names of its characters, and the signs of those without a name.
        Both are empty if the PDF leaves the encoding to the reader.

    Notes
    -----
    A PDF names a usual encoding, or differences from one. If it does not say
    from which, the encoding in the file of the font holds (ISO 32000-1,
    9.6.6). ``pdfminer.six`` then takes the standard encoding, and without
    differences it only reads the names in the file that Adobe's list has.

    """

    encoding, differences = resolve1(spec.get("Encoding")), []
    if isinstance(encoding, dict):
        differences = list_value(encoding.get("Differences"))
        encoding = resolve1(encoding.get("BaseEncoding"))
    names, signs = {}, {}
    if encoding is not None:
        signs = EncodingDB.get_encoding(literal_name(encoding))
        if literal_name(encoding) == "WinAnsiEncoding":
            signs = dict.fromkeys(_BULLETS, "•") | signs
    else:
        descriptor = dict_value(spec.get("FontDescriptor"))
        data = stream_value(descriptor.get("FontFile")).get_data()
        if _STANDARD_IN_FILE.search(data):
            signs = EncodingDB.std2unicode
        for number, name in _NAME_IN_FILE.findall(data):
            names[int(number)] = name.decode("latin-1")
    number = 0
    for item in differences:
        if isinstance(item, int):
            number = item
        elif isinstance(item, PSLiteral):
            names[number] = literal_name(item)
            number += 1
    return names, signs


def _write_signs(font: PDFFont) -> None:
    """Put the signs of its characters into a font.

    Parameters
    ----------
    font: PDFFont
        The font, with what the PDF says about its characters.

    Notes
    -----
    ``pdfminer.six`` knows the widths of the 14 standard fonts by the signs
    that it reads itself. A character keeps this width, or the letters behind
    it would move to the left.

    """

    signs, widths = {}, {}
    for number, (*character, text) in font.kilin_characters.items():
        sign = printed_sign(*character, text)
        if sign is None:
            sign = text or known_name(character[2])
        if sign is not None:
            signs[number] = sign
    if isinstance(font, PDFSimpleFont):
        for number in signs:
            with suppress(PDFUnicodeNotDefined):
                said = font.to_unichr(number)
                if said in font.widths:
                    widths[number] = font.widths[said]
        font.widths = font.widths | widths
        font.cid2unicode = font.cid2unicode | signs
    elif font.unicode_map is None:
        font.unicode_map = FileUnicodeMap()
    if isinstance(font.unicode_map, FileUnicodeMap):
        font.unicode_map.cid2unichr = font.unicode_map.cid2unichr | signs


def _correct_depth(font: PDFFont) -> None:
    """Keep the characters of a font in the line in which they are printed.

    Parameters
    ----------
    font: PDFFont
        The font, with the depth that the PDF gives.

    Notes
    -----
    ``pdfminer.six`` finds the lines of a page from the depth of the fonts,
    which tells how far their letters go below the line. Some programs give
    the lowest point of the largest sign instead. In fonts for formulas it is
    so deep that "−" and "≤" were found in the line below.

    """

    if -font.get_descent() > _TOO_DEEP:
        _, low, _, high = font.bbox
        hanging = -low > 2 * high
        depth = _HANGING_DEPTH if hanging else _USUAL_DEPTH
        font.descent = -depth / font.vscale


def read_pages(
    file: Path | str | bytes,
    *,
    _device: type[PDFPageAggregator] = PDFPageAggregator,
) -> Iterator[LTPage]:
    """Read the pages of a PDF one after the other.

    Parameters
    ----------
    file: pathlib.Path | str | bytes
        The PDF on disk or its content.
    _device: type[PDFPageAggregator], optional
        Internal: the class that puts the characters on a page. Defaults to
        that of ``pdfminer.six``.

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

    with BytesIO(file) if isinstance(file, bytes) else open(
        file, "rb"
    ) as stream:
        fonts = _Fonts()
        device = _device(fonts, laparams=LAParams())
        interpreter = PDFPageInterpreter(fonts, device)
        for page in PDFPage.get_pages(stream):
            interpreter.process_page(page)
            yield device.get_result()


def page_text(page: LTItem) -> str:
    """Write the text of a page as ``pdfminer.six`` does.

    Parameters
    ----------
    page: LTItem
        Page of ``read_pages``, or something on it.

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
