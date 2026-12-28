"""Tell in English what was read of a document.

Key Features
------------
- Which part of a document an answer comes from.
- What the quick version could not find.

Module Structure
----------------
The comment above a constant tells where the text stands. Words in braces, such
as ``{place}``, are filled in. A pair of texts is for one thing and for
several.

Examples
--------
>>> from kilin.tools.batch_review.languages.en import MOST_RELEVANT
>>> MOST_RELEVANT
'the most relevant ones'

"""

from __future__ import annotations

from typing import Final

__all__ = [
    "CANCELLED", "INCOMPLETE", "MOST_RELEVANT", "NOT_MENTIONED", "READ",
    "THOSE_WITH",
]

# When the user stops the plan.
CANCELLED: Final[str] = (
    "Cancelled before reading {name}; no model calls were made."
)
# The quick version looks for the words of the question only.
NOT_MENTIONED: Final[str] = (
    "No indexed passage selected for {name} mentions {terms}; all {number} "
    "available passages were checked for these words. Ask again and choose "
    "Continue to read available passages for related wording."
)
# Below an answer from a part of the document, and which part it was.
READ: Final[str] = "Read {read} of {number} passages of {name} ({which})."
THOSE_WITH: Final[str] = "those that mention {terms}"
MOST_RELEVANT: Final[str] = "the most relevant ones"
INCOMPLETE: Final[str] = "reading coverage is incomplete"
