"""Show code in an answer as it stands in its file.

An answer is Markdown. There, two stars make what stands between them italic,
and the chat takes "[3]" for the number of a source. Between backticks, every
sign of a line of code stays what it is.

Key Features
------------

- **Passages of code**

    Know a passage of code by its kind, also in notebooks, JSON and HTML.

- **Code in a line**

    Write a line of code into a line of the answer, whatever signs it has.

Module Structure
----------------

- ``is_code``

    Return whether passages of a kind are code.

- ``code_in_line``

    Write code into a line of Markdown.

Examples
--------
>>> from kilin.tools._shared.code_text import code_in_line, is_code
>>> is_code("python_function"), is_code("pdf_page")
(True, False)
>>> code_in_line("tide = rows[3]")
'`tide = rows[3]`'

"""

from __future__ import annotations

import re
from typing import Final

from kilin.sources.source_kinds import CODE_KIND_PREFIXES

__all__ = ["code_in_line", "is_code"]

# Beginnings of the kinds of passages that are code. A page that is read as
# text has other kinds than HTML that is read as code.
_KINDS: Final[tuple[str, ...]] = (
    *CODE_KIND_PREFIXES, "notebook_code", "json_", "html_"
)


def is_code(kind: str | None) -> bool:
    """Return whether passages of a kind are code.

    Parameters
    ----------
    kind: str | None
        Kind of a passage, as its reader names it. Not every saved passage
        has one.

    Returns
    -------
    bool
        True for source code, for a code cell of a notebook, and for JSON and
        HTML that are read as they are.

    """

    return (kind or "").startswith(_KINDS)


def code_in_line(code: str) -> str:
    """Write code into a line of Markdown.

    Parameters
    ----------
    code: str
        Code without line breaks.

    Returns
    -------
    str
        The code between backticks. If it has some itself, there are more
        around it than it has in a row, at least three, with a space inside,
        which is not shown. Two are not used, because texts have them for
        other things, such as the quotation marks of LaTeX.

    """

    runs = re.findall(r"`+", code)
    if not runs:
        return f"`{code}`"
    marks = "`" * max(3, len(max(runs)) + 1)
    return f"{marks} {code} {marks}"
