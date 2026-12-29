"""List the signs that files have where people type another one.

A paper prints "Alzheimer’s disease", "Navier–Stokes" and "37 ◦C". Whoever
looks for them types what a keyboard has: "Alzheimer's disease",
"Navier-Stokes" and "37 °C". This table tells which signs mean the same.

Key Features
------------

- **A table that grows**

    A new sign is one more character in a line of ``SAME_SIGNS``.

- **The text stays as it is**

    Passages and answers show the sign that the file has. Only the comparison
    knows the table, so a new sign counts at once, and no file is read again.

Module Structure
----------------

- ``HYPHENS``, ``DASHES`` and ``INVISIBLE``

    What can stand between the parts of a term, or in the middle of a word.

- ``SAME_SIGNS``

    All other signs that people type, with those that files have for them.

- ``JOINED_LETTERS``

    Letters that some files have as one sign.

- ``as_typed``

    Write a text with the signs that people type.

Notes
-----
``docs/pdf_signs.md`` explains how to add a sign. A PDF can also lose a sign or
name another one: ``kilin.sources.pdf_signs.table`` corrects this when the file
is read.

Examples
--------
>>> from kilin.sources.typed_signs import as_typed
>>> as_typed("Alzheimer’s disease")
"Alzheimer's disease"

"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

__all__ = [
    "DASHES", "HYPHENS", "INVISIBLE", "JOINED_LETTERS", "SAME_SIGNS",
    "as_typed",
]

# The hyphens. At the end of a line, one can also divide a word.
HYPHENS: Final[str] = "-\u2010\u2011"
# Dashes that join two words or numbers like a hyphen: "Navier–Stokes",
# "10–20", and the minus of "IL−6". The long dash separates and is none.
DASHES: Final[str] = "\u2013\u2212"
# Characters without a width. They tell where a word may be divided.
INVISIBLE: Final[str] = "\u00ad\u200b"

# What people type, and what files have for it.
SAME_SIGNS: Final[Mapping[str, str]] = {
    "'": "\u2019\u2018\u02bc\u2032\u00b4`",  # Alzheimer’s, 5′ end, Dunn´s
    '"': "\u201c\u201d\u2033",  # “resting state”, 8″
    ".": "\u00b7",  # 0·05, as The Lancet prints it
    "*": "\u2217\u204e",  # T2∗
    "~": "\u223c",  # ∼20 ms
    "/": "\u2215",  # k3∕k2
    "|": "\u2223",  # ∣r∣
    "°": "\u25e6\u02da\u00ba",  # 37 ◦C, 120 ˚, 4 ºC
    "β": "\u00df",  # Aß42
    # These exist twice in Unicode and look alike.
    "µ": "\u03bc", "Δ": "\u2206", "Ω": "\u2126",
}

# Text that somebody copied from a PDF can have them.
JOINED_LETTERS: Final[Mapping[str, str]] = {
    "ff": "\ufb00", "fi": "\ufb01", "fl": "\ufb02", "ffi": "\ufb03",
    "ffl": "\ufb04", "st": "\ufb05\ufb06",
}

_TYPED: Final[Mapping[int, str]] = str.maketrans({
    sign: typed
    for typed, signs in {
        "-": HYPHENS + DASHES, "": INVISIBLE, **SAME_SIGNS, **JOINED_LETTERS,
    }.items()
    for sign in signs
})


def as_typed(text: str) -> str:
    """Write a text with the signs that people type.

    Parameters
    ----------
    text: str
        A question, or text of a file.

    Returns
    -------
    str
        The text for a comparison. It can be shorter or longer.

    """

    return text.translate(_TYPED)
