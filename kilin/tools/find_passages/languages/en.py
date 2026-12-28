"""Recognize in English a search for passages, and answer it.

Key Features
------------
- "All sentences that mention ...", in front of the topic.
- The answer: how many sentences there are, how they were found, and what was
  not read.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.
Words in braces, such as ``{name}``, are filled in. A pair of texts is for one
thing and for several.

Examples
--------
>>> from kilin.tools.find_passages.languages.en import REQUEST_WORDS
>>> REQUEST_WORDS.sub("", "Show passages about bleaching")
'bleaching'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "BATCH", "BATCH_FAILED", "COLUMNS", "EXACT", "FILES_FOUND", "FOUND",
    "INCOMPLETE", "LINE", "LISTED", "LIST_SAVED", "NO_FILE", "NO_FILE_SO_FAR",
    "NO_SENTENCE", "NO_SENTENCE_SO_FAR", "NO_TOPIC", "PART_SAVED", "QUICK",
    "REQUEST_WORDS", "SENTENCES",
]

# Words that ask for passages rather than name the topic; they are removed
# from the question when the router gives no usable topic.
REQUEST_WORDS: Final[re.Pattern[str]] = re.compile(
    r"^.*?\b(?:sentences?|passages?|parts?|paragraphs?|places?)\b"
    r"(?:\s+(?:that|which|where))?(?:\s+(?:are|is))?"
    r"(?:\s+(?:talking|talk|talks|discussing|discuss|discusses|about|on|"
    r"mentioning|mention|describing|describe))*\s*",
    flags=re.I,
)

# What the tool answers.
# The question names no topic.
NO_TOPIC: Final[str] = (
    "I couldn't tell which topic to look for. Try, for example: list the "
    "sentences that discuss network analysis."
)
SENTENCES: Final[tuple[str, str]] = ("{number} sentence", "{number} sentences")
# The first line, for a list of sentences and for a list of files.
FOUND: Final[str] = (
    "Found **{sentences}** about “{topic}” in **{matching} of {files} files**."
)
FILES_FOUND: Final[str] = (
    "**{matching} of {files} files** match “{topic}”, from {sentences} "
    "matching sentences."
)
# Below it, how they were found.
EXACT: Final[str] = (
    "Exact match: the sentences that contain {terms}, found without the "
    "model. Ask again and choose Continue for sentences about the topic in "
    "other words."
)
QUICK: Final[str] = (
    "Quick sample: {read} sentences from the best-matching passages were "
    "read, not all {number}."
)
INCOMPLETE: Final[str] = (
    "Only {read} of {number} sentences could be read; coverage is incomplete."
)
# Behind a sentence; the first is for a row of a table.
COLUMNS: Final[str] = "columns: {header}"
LINE: Final[str] = "line {number}"
LISTED: Final[str] = "Listed the first {listed} of {number} sentences."
# Nothing was found, in all files or in those that could be read.
NO_FILE: Final[str] = "No file in scope matches."
NO_FILE_SO_FAR: Final[str] = (
    "No match established; some files remain unassessed."
)
NO_SENTENCE: Final[str] = "No sentence in scope is about this topic."
NO_SENTENCE_SO_FAR: Final[str] = (
    "No match established; some sentences remain unassessed."
)
# The last line of an answer with a long list.
LIST_SAVED: Final[str] = "The full list is saved as `{path}`."
PART_SAVED: Final[str] = "The partial list is saved as `{path}`."
# What could not be done, in the list of incomplete items.
BATCH: Final[str] = "Sentence batch {number}"
BATCH_FAILED: Final[str] = (
    "Sentence classification failed in batch {number}: {error}"
)
