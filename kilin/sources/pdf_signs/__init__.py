"""Find the signs that PDFs lose or name wrongly.

What a character of a PDF shows is in its font. For the text, the PDF says it a
second time: with a table of characters ("ToUnicode"), with names such as
"minus", or only with a number. This is often missing or wrong, above all for
the signs of formulas. This package has a table with the signs that such
characters show, by the name of the font and by what the PDF says.

Key Features
------------

- **A table that grows**

    ``table`` has only data. A new sign is a line there.

- **No guess**

    A character that the table does not have stays as the PDF says it.

- **Read again after a change**

    ``FINGERPRINT`` changes with each new sign, so that KíLín then reads the
    PDFs of a project again, once.

Module Structure
----------------

- ``printed_sign``

    The sign that the page shows for a character.

- ``said_by_pdf``

    What the PDF says about a character, as the table names it.

- ``FINGERPRINT``

    Identifies the present table.

- ``table``

    The signs, each with a paper in which it can be seen.

- ``__main__``

    List the characters of a PDF that need a look.

Notes
-----
See ``docs/pdf_signs.md`` for how to add a sign.

Examples
--------
>>> from kilin.sources.pdf_signs import printed_sign
>>> printed_sign("ABCDEF+AdvPi1", 52, "four", None)
'>'
>>> printed_sign("ABCDEF+MathematicalPi-One", 1, "H11002", None)
'−'

"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import re
from typing import Final

from pdfminer.encodingdb import EncodingDB, name2unicode

from kilin.sources.pdf_signs.table import (
    CHARACTERS, FONTS, NAMES, SIZES, WRONG_TEXTS, Font,
)

__all__ = ["FINGERPRINT", "known_name", "printed_sign", "said_by_pdf"]

# ``ascii`` writes the same in every version of Python.
FINGERPRINT: Final[str] = sha256(
    ascii((FONTS, NAMES, SIZES, WRONG_TEXTS, CHARACTERS)).encode("ascii")
).hexdigest()[:12]

_FONTS: Final[dict[str, Font]] = {font.name: font for font in FONTS}
_NAMES: Final[dict[str, str]] = {
    name: sign for group in NAMES for name, sign in group.signs.items()
}
# The letters of a subset, "ABCDEF+", and groups such as "Dxlqsh" that some
# publishers put before the name.
_BEFORE_NAME: Final[re.Pattern[str]] = re.compile(
    r"^(?:[A-Z]{6}\+)?(?:(?:[A-Z][a-z]{5})+(?=Adv))?"
)
# A name that is only a number, such as "C21" or "a45". One such as "g21" only
# counts the characters in the file of the font.
_NUMBER_AS_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Zac-fh-z](\d{1,3})")
# The number of a character, written as a character for private use: "\uf041"
# is the number 0x41. Windows does so for fonts for symbols, and some programs
# begin at "\ue000".
_AS_NUMBER: Final[re.Pattern[str]] = re.compile("[\ue000-\ue0ff\uf000-\uf0ff]")
# What a PDF writes if it does not know a sign itself.
_UNKNOWN: Final[str] = "\ufffd"


def printed_sign(
    font: str, code: int | None, name: str | None, text: str | None,
) -> str | None:
    """Return the sign that the page shows for a character.

    Parameters
    ----------
    font: str
        Name of the font in the PDF.
    code: int | None
        Number of the character in the font, or None if the number has no
        meaning because the PDF only counts its characters.
    name: str | None
        Name that the PDF gives the character, such as "minus" or "H11002".
    text: str | None
        Text that the PDF gives it, if any.

    Returns
    -------
    str | None
        The sign, or None if the table does not have the character, so that
        it stays as the PDF says it. An empty text is a character without a
        text of its own, such as a part of a large bracket.

    """

    if text in (_UNKNOWN, WRONG_TEXTS.get(name, _UNKNOWN)):
        text = None
    known = known_name(name)
    entry = _entry(font)
    if entry is not None:
        said = said_by_pdf(code, name, text)
        for key in said:
            if key in entry.signs:
                return entry.signs[key]
        number = _number(code, name, text)
        if number is None and (name or text in _usual_signs(code)):
            # The name or the text is a sign, but only for its number:
            # "onequarter" for 188.
            number = _usual_number(said[0])
        sign = _in_layout(entry, number)
        if sign is not None:
            return sign
    if name and known is None and not text:
        sign = _sign_of_name(name)
        if sign is not None:
            return sign
    return CHARACTERS.get(text or known or "")


def said_by_pdf(
    code: int | None, name: str | None, text: str | None,
) -> list[str]:
    """Return what a PDF says about a character, as the table names it.

    Parameters
    ----------
    code: int | None
        Number of the character, as in ``printed_sign``.
    name: str | None
        Name that the PDF gives the character, if any.
    text: str | None
        Text that the PDF gives it, if any.

    Returns
    -------
    list[str]
        The names under which an entry of the table can have the character.
        The first one that it has counts. A number alone is written in two
        ways: 65 as U+F000 plus this number, and as "A".

    """

    said = known_name(name) or name or text
    keys = [said] if said and said != _UNKNOWN else []
    number = _number(code, name, None if text == _UNKNOWN else text)
    if number is not None:
        keys += [chr(0xF000 + number), chr(number)]
    return keys


@lru_cache(maxsize=512)
def _entry(font: str) -> Font | None:
    """Look up a font in the table.

    Parameters
    ----------
    font: str
        Name of the font in the PDF.

    Returns
    -------
    Font | None
        Its entry, if there is one.

    """

    parts = re.split(r"(?=[-,.])", _BEFORE_NAME.sub("", font, count=1))
    # "MathematicalPi-One" has an entry of its own, "Symbol-Bold" that of
    # "Symbol".
    for end in range(len(parts), 0, -1):
        name = "".join(parts[:end])
        if name in _FONTS:
            return _FONTS[name]
    return None


def _in_layout(font: Font, number: int | None) -> str | None:
    """Return the sign that a font has at a number.

    Parameters
    ----------
    font: Font
        Entry of the table.
    number: int | None
        Number of a character, if it is known.

    Returns
    -------
    str | None
        The sign, or None if the table does not have the number.

    """

    if number is None or number >= len(font.layout):
        return None
    return font.layout[number].strip(" ")


def known_name(name: str | None) -> str | None:
    """Return the sign that Adobe's list has for a name.

    Parameters
    ----------
    name: str | None
        Name of a character in a PDF, if it has one.

    Returns
    -------
    str | None
        The sign, or None if the list does not have the name.

    """

    try:
        return name2unicode(name) if name else None
    except (KeyError, ValueError):
        return None


def _sign_of_name(name: str) -> str | None:
    """Return the sign for a name that Adobe's list does not have.

    Parameters
    ----------
    name: str
        Name of a character in a PDF.

    Returns
    -------
    str | None
        The sign, or None if the table does not have the name either.

    """

    if name in _NAMES:
        return _NAMES[name]
    for size in SIZES:
        if name.endswith(size):
            base = name.removesuffix(size)
            return _NAMES.get(base, known_name(base))
    return None


def _number(
    code: int | None, name: str | None, text: str | None,
) -> int | None:
    """Return the number of a character in its font, if it is certain.

    Parameters
    ----------
    code: int | None
        Number that the PDF uses, as in ``printed_sign``.
    name: str | None
        Name that the PDF gives the character, if any.
    text: str | None
        Text that the PDF gives it, if any.

    Returns
    -------
    int | None
        The number. None if the PDF says a sign or a real name, which can
        belong to another number.

    """

    if name:
        match = _NUMBER_AS_NAME.fullmatch(name)
        return int(match[1]) if match else None
    if not text:
        return code
    return ord(text) & 0xFF if _AS_NUMBER.fullmatch(text) else None


def _usual_number(sign: str) -> int | None:
    """Return the number that a sign has in the usual fonts.

    Parameters
    ----------
    sign: str
        One character.

    Returns
    -------
    int | None
        Its number in Windows' set of characters, or None if it is not there.

    """

    try:
        numbers = sign.encode("cp1252")
    except UnicodeEncodeError:
        return None
    return numbers[0] if len(numbers) == 1 else None


@lru_cache(maxsize=256)
def _usual_signs(code: int | None) -> frozenset[str]:
    """Return the signs that the usual fonts have at a number.

    Parameters
    ----------
    code: int | None
        Number of a character, if it has a meaning.

    Returns
    -------
    frozenset[str]
        The signs of the encodings that PDFs use.

    """

    if code is None:
        return frozenset()
    signs = {encoding.get(code) for encoding in EncodingDB.encodings.values()}
    return frozenset(signs - {None}) | {chr(code)}
