"""Write the list of mentions in English.

Key Features
------------
- How often each term occurs, in which files, and where.
- What was read, and what could not be read.

Module Structure
----------------
The comment above a constant tells where the text stands. Words in braces, such
as ``{place}``, are filled in. A pair of texts is for one thing and for
several.

Examples
--------
>>> from kilin.tools.scan_and_list.languages.en import CASE_SENSITIVE
>>> CASE_SENSITIVE
'case-sensitive'

"""

from __future__ import annotations

from typing import Final

__all__ = [
    "AND_MORE", "CASE_SENSITIVE", "FOUND", "IGNORING_CASE", "INSIDE_WORDS",
    "LISTED", "MENTIONS", "NOT_SCANNED", "PER_FILE", "SAVED", "SCANNED_ALL",
    "SCANNED_ONE", "SOME_FILES", "WHERE", "WHOLE_WORDS",
]

MENTIONS: Final[tuple[str, str]] = ("{number} mention", "{number} mentions")
# The first line: how many, of what, in which files, and how it was counted.
FOUND: Final[str] = "Found **{mentions}** of {terms} in **{where}** ({rules})."
SOME_FILES: Final[str] = "{found} of {files} files"
CASE_SENSITIVE: Final[str] = "case-sensitive"
IGNORING_CASE: Final[str] = "ignoring case"
WHOLE_WORDS: Final[str] = "whole words"
INSIDE_WORDS: Final[str] = "also inside words"
# Titles of the lists.
PER_FILE: Final[str] = "**Mentions per file**"
WHERE: Final[str] = "**Where**"
LISTED: Final[str] = (
    "Listed the first {listed} of {total} mentions; the counts above include "
    "all of them."
)
# The last lines: what was read.
SCANNED_ONE: Final[str] = "Scanned all indexed text in {name}."
SCANNED_ALL: Final[str] = "Scanned all indexed text in {files} files."
NOT_SCANNED: Final[tuple[str, str]] = (
    "{number} source file has no searchable text (for example a scanned PDF) "
    "and was not scanned: {names}.",
    "{number} source files have no searchable text (for example scanned PDFs) "
    "and were not scanned: {names}.",
)
AND_MORE: Final[str] = "{names}, and {number} more"
SAVED: Final[str] = "The full list of {number} mentions is saved as `{path}`."
