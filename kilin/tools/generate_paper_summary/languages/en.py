"""Recognize in English which paper and which report a message means.

Key Features
------------
- The user's own paper, in contrast to one that was read.
- Words around the name of a template.
- The year and the authors of a paper on its first page.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.tools.generate_paper_summary.languages.en import PUBLISHED
>>> PUBLISHED.search("Published: 3 May 2020")[1]
'2020'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "FOR_SOMEBODY", "FOR_WORDS", "OWN_PAPER", "PUBLISHED", "THIS_PDF",
    "WRITE_WORDS",
]

# Words that point at the user's own paper in outputs/. "This paper" is
# not among them: it usually means the paper the conversation is about.
OWN_PAPER: Final[re.Pattern[str]] = re.compile(
    r"\b(outputs?|my (paper|manuscript|pdf|draft|article))\b",
    flags=re.I,
)
# "This PDF" can identify a sole PDF in an outputs-only workspace.
THIS_PDF: Final[re.Pattern[str]] = re.compile(r"\bthis pdf\b", flags=re.I)
# "Smith for the ORCHID team" in the metadata: what follows is no author.
FOR_SOMEBODY: Final[str] = "for "
# The year on the first page: "Published: 3 May 2020", "(2020)".
PUBLISHED: Final[re.Pattern[str]] = re.compile(
    r"(?:Published|Accepted)[^\n]{0,30}?\b((?:19|20)\d\d)\b"
    r"|\(((?:19|20)\d\d)\)")
# Words asking to write a report, in front of a template's name: "write a
# journal club of smith20".
WRITE_WORDS: Final[str] = (
    r"\b(?:write|prepare|make|generate|create|produce|draft|fill(?:\s+in)?|"
    r"do|give\s+me|turn)\b[^\n]{0,60}?"
)
# What stands behind it then.
FOR_WORDS: Final[str] = r"\s+(?:of|for|on|from|about)\b"
