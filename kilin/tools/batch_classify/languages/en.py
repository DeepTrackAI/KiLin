"""Write the answer about groups of mentions in English.

Key Features
------------
- How many mentions each group has, and which.
- What was read, and what could not be read or sorted.

Module Structure
----------------
The comment above a constant tells where the text stands. Words in braces, such
as ``{place}``, are filled in. A pair of texts is for one thing and for
several.

Examples
--------
>>> from kilin.tools.batch_classify.languages.en import FILES
>>> FILES
'{number} files'

"""

from __future__ import annotations

from typing import Final

__all__ = [
    "BATCH", "BATCH_LABELS", "BY_GROUP", "CALLS", "CANCELLED", "CLASSIFIED",
    "FILES", "LISTED", "MENTIONS", "NOT_CLASSIFIED", "NOT_READABLE",
    "NOT_SENT", "NO_GROUPS", "QUICK", "SCANNED",
]

# The question names no groups.
NO_GROUPS: Final[str] = (
    "I couldn't tell which groups to sort the mentions into. Name them in the "
    "question, for example: which mentions of \"Python\" are the authors' own "
    "code and which are citations?"
)
FILES: Final[str] = "{number} files"
# The first lines.
CLASSIFIED: Final[str] = (
    "Classified **{labelled} of {total} mentions** of {terms} in {where}."
)
QUICK: Final[str] = (
    "Quick sample: {number} mentions spread across the files; the counts "
    "describe the sample only."
)
# The title of the counts, and the line for mentions without a group.
BY_GROUP: Final[str] = "**By category**"
NOT_CLASSIFIED: Final[str] = (
    "- not classified: {number} (no valid label from the model, even after a "
    "retry)"
)
LISTED: Final[str] = (
    "Listed {listed} of {labelled} classified mentions; the counts include "
    "all of them."
)
# The last lines: what was read.
SCANNED: Final[str] = "Scanned all indexed text in {where}."
NOT_SENT: Final[tuple[str, str]] = (
    "{number} mention was not sent to the model because the model-call limit "
    "was reached.",
    "{number} mentions were not sent to the model because the model-call "
    "limit was reached.",
)
NOT_READABLE: Final[str] = (
    "Selected files without searchable text were not classified: {names}."
)
# When the user stops the plan.
CANCELLED: Final[str] = (
    "Cancelled before classifying; no model calls were made. The plan was to "
    "classify {mentions} of {terms} in {calls} (about {duration})."
)
MENTIONS: Final[tuple[str, str]] = ("{number} mention", "{number} mentions")
CALLS: Final[tuple[str, str]] = ("{number} model call", "{number} model calls")
# What could not be done, in the list of incomplete items.
BATCH: Final[str] = "Classification batch {number}"
BATCH_LABELS: Final[str] = "Classification batch {number}, missing labels"
