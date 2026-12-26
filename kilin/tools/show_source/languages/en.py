"""Write around the shown sources in English.

Key Features
------------
- What to do without an earlier answer that has sources.
- That a passage is no longer in the documents.

Module Structure
----------------
The comment above a constant tells where the text stands. Words in braces, such
as ``{place}``, are filled in. A pair of texts is for one thing and for
several.

Examples
--------
>>> from kilin.tools.show_source.languages.en import SAVED_EARLIER
>>> SAVED_EARLIER
'saved earlier evidence, not verified current text'

"""

from __future__ import annotations

from typing import Final

__all__ = ["EXPLANATION", "NO_SOURCES", "SAVED_EARLIER"]

# There is nothing to show.
NO_SOURCES: Final[str] = (
    "I couldn't find an earlier answer with sources to show. Ask the question "
    "first, then ask to see its source."
)
# Behind the place of a passage that is no longer in the documents.
SAVED_EARLIER: Final[str] = "saved earlier evidence, not verified current text"
# What could not be done, in the list of incomplete items.
EXPLANATION: Final[str] = "Source explanation"
