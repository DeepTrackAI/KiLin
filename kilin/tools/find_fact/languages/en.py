"""Tell in English what an answer about facts comes from.

Key Features
------------
- Which passages were read for a quick answer.
- What was left out.

Module Structure
----------------
The comment above a constant tells where the text stands. Words in braces, such
as ``{place}``, are filled in. A pair of texts is for one thing and for
several.

Examples
--------
>>> from kilin.tools.find_fact.languages.en import BEST_RANKED
>>> BEST_RANKED[1].format(number=5)
'the 5 best-ranked passages'

"""

from __future__ import annotations

from typing import Final

__all__ = [
    "BEST_RANKED", "BEST_WITH", "INCOMPLETE", "NONE_WITH", "OR_CLOSEST",
    "QUICK", "THOSE_WITH",
]

# Below an answer from some passages, and which ones they were.
QUICK: Final[str] = (
    "Quick answer from {passages}; ask again and choose Continue to read "
    "everything."
)
THOSE_WITH: Final[tuple[str, str]] = (
    "the passage that mentions {terms}",
    "the {number} passages that mention {terms}",
)
# There are more of them than a quick answer reads.
BEST_WITH: Final[str] = (
    "the {number} best of {all} passages that mention {terms}")
BEST_RANKED: Final[tuple[str, str]] = (
    "the best-ranked passage", "the {number} best-ranked passages")
# No passage has these words of the question, but some are near to them.
OR_CLOSEST: Final[str] = "{passages} or are closest to {terms}"
NONE_WITH: Final[str] = "{passages} (no passage mentions {terms})"
INCOMPLETE: Final[str] = (
    "Read {read} of {number} passages; reading coverage is incomplete."
)
