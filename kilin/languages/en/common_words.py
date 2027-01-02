"""Common words, abbreviations and endings of English.

Key Features
------------
- Abbreviations and titles whose period does not end a sentence.
- Endings that two forms of a word can differ by.
- Words that say nothing about the subject of a message or a quote.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.common_words import ENDINGS
>>> ENDINGS.sub("", "recorded")
'record'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ABBREVIATIONS", "AND", "ENDINGS", "IGNORED_IN_MESSAGES",
    "IGNORED_IN_QUOTES", "OR", "TITLES",
]

# Abbreviations that end with a period but not a sentence ("see Ref. 50",
# "in Fig. 3", "Eq. 2", "Smith et al. (2020)", "p. 4"): no split after
# them.
ABBREVIATIONS: Final[tuple[str, ...]] = (
    "Ref", "ref", "Refs", "refs", "Fig", "fig", "Figs", "figs", "Eq", "eq",
    "Eqs", "eqs", "Sec", "Secs", "No", "Nos", "Tab", "Vol", "ca", "cf",
    "vs", "approx", "al", "p", "pp", r"e\.g", r"i\.e", "Ch", "Chap", "Cor",
    "Def", "Lem", "Prop", "Thm",
)
# Between two names or numbers: "Smith and Lee", "[2] and [3]".
AND: Final[str] = "and"
# The same if one of them is enough: "“MRI” or “fMRI”".
OR: Final[str] = "or"
# Before a name, with a period that does not end a sentence either.
TITLES: Final[tuple[str, ...]] = ("Dr", "Prof", "St")
# Endings that two forms of a word can differ by: "record", "recorded".
ENDINGS: Final[re.Pattern[str]] = re.compile(
    r"(?<=\w\w\w)(?:ing|ed|es|s)$")
# Words that do not tell which earlier message is about a question.
IGNORED_IN_MESSAGES: Final[frozenset[str]] = frozenset((
    "the", "and", "that", "with", "this", "from", "have", "what",
    "which", "please", "about", "could", "would", "into", "were",
    "then", "your", "their", "also", "when", "does", "there", "are",
    "for", "you", "how", "can", "our", "was", "has", "its", "not",
))
# Words that do not tell whether a quote supports a statement.
IGNORED_IN_QUOTES: Final[frozenset[str]] = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for",
    "from", "has", "have", "in", "into", "is", "it", "its", "of", "on",
    "or", "that", "the", "their", "these", "this", "to", "was", "were",
    "which", "with",
))
