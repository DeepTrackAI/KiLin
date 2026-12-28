"""Write the answer about earlier items in English.

Key Features
------------
- How many items of an earlier list match.
- What to do without such a list.

Module Structure
----------------
The comment above a constant tells where the text stands. Words in braces, such
as ``{place}``, are filled in. A pair of texts is for one thing and for
several.

Examples
--------
>>> from kilin.tools.filter_results.languages.en import NONE
>>> NONE
'None of the items matches.'

"""

from __future__ import annotations

from typing import Final

__all__ = ["BATCH", "MATCHING", "NONE", "NONE_SO_FAR", "NO_LIST"]

# There is nothing to choose from.
NO_LIST: Final[str] = (
    "I couldn't find an earlier answer with a list to narrow down. Ask the "
    "list question first, then ask about its items."
)
# The first line.
MATCHING: Final[str] = (
    "**{matching} of {items}** items from turn {turn} match (using the saved "
    "items, not a new source search)."
)
# When no item matches, or none of those that could be judged.
NONE: Final[str] = "None of the items matches."
NONE_SO_FAR: Final[str] = (
    "No match established; failed batches remain unassessed."
)
# What could not be done, in the list of incomplete items.
BATCH: Final[str] = "Filter batch {number}"
