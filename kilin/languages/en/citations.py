"""Recognize in English how an answer cites its sources.

Key Features
------------
- Citations written with a word: "[source 3]", "citation 4".
- Words around a citation that go with it, or that need it.
- Statements that come from the user and not from a source.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.citations import TELLS
>>> TELLS.match(" states that ten sites are planned.")[0]
' states'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "BETWEEN", "CONTRAST", "EMPTY", "EMPTY_BEGIN", "GOES_ALONG", "IS",
    "LEADS_TO", "NAMED_PLACE", "PAGES", "RANGE", "REMEMBERED", "SOURCE_WORD",
    "TELLS", "USER", "USER_AS_SOURCE", "WORDED_CITATION", "WORDED_NOTE",
]

# Words of the user that tell how something is remembered, not what, in the
# form of ``statement_terms``.
REMEMBERED: Final[frozenset[str]] = frozenset((
    "agre", "alway", "chat", "decid", "follow", "forward", "future",
    "going", "keep", "later", "mind", "never", "note", "project", "remember",
    "settl", "today",
))
# The statement itself names the user: "as you told me", "the user decided".
USER: Final[re.Pattern[str]] = re.compile(r"\b(?:user|you|your)\b", re.I)
# The user in square brackets, as if this were a source: "[user instruction]",
# "[as you told me]", "[Your decision]". Never a number.
_SAYS: Final[str] = (
    r"(?:agreed|asked|chosen?|decided|mentioned|noted|requested|said|settled"
    r"|specified|stated|told)(?:[ \t]+(?:me|on|so|us))?")
_WHAT: Final[str] = (
    r"(?:context|decision|input|instruction|memory|message|note|preference"
    r"|request|statement|wish)(?:e?s)?")
USER_AS_SOURCE: Final[re.Pattern[str]] = re.compile(
    r"\[[ \t]*(?:(?:as|based on|by|from|per)[ \t]+)?(?:the[ \t]+)?(?:"
    rf"user(?:['\u2019]s)?(?:[ \t]+{_WHAT}|[ \t]+(?:has[ \t]+)?{_SAYS})?"
    rf"|your[ \t]+{_WHAT}|you(?:[ \t]+have|['\u2019]ve)?[ \t]+{_SAYS}"
    r")[ \t]*\]", re.I)
# Where the part of a sentence begins that a citation behind it supports:
# "You decided on twelve sites, while the plan names ten [1]."
CONTRAST: Final[re.Pattern[str]] = re.compile(
    r",?\s+(?=(?:while|whereas|but|although|though|however|instead of"
    r"|rather than|unlike|contrary to|in contrast to|(?:which |that )?"
    r"(?:contradict|overrid|overrul|replac|supersed)(?:es?|s|ing|e the)"
    r"|which (?:says?|specif(?:y|ies)|states?))\b)|;\s+", re.I)
# Between citations that stand together: "[1], [2], and [3]".
BETWEEN: Final[re.Pattern[str]] = re.compile(
    r",?[ \t]*(?:and|or|to|&|[-\u2013\u2014])|[ ,;\t]*", re.I)
# "[1] to [3]" and "[1]-[3]" name what is between them as well.
RANGE: Final[re.Pattern[str]] = re.compile(
    r"\][ \t]*(?:to\b|[-\u2013\u2014])[ \t]*\[", re.I)
# A citation can be what its sentence is about: "[7] states that ...". What
# it supports comes behind it.
TELLS: Final[re.Pattern[str]] = re.compile(
    r"[*_]*[ \t]+(?:(?:also|only|specifically)[ \t]+)?(?:confirm|contain"
    r"|define|describe|explain|give|indicate|list|mention|name|note|outline"
    r"|provide|refer|reference|report|require|say|show|specif(?:ie|y)|state"
    r"|suggest)s?\b", re.I)
# The same with a verb that says less: "[7] is about ...".
IS: Final[re.Pattern[str]] = re.compile(
    r"[*_]*[ \t]+(?:also|are|can|did|do|does|had|has|have|is|may|was|were)\b",
    re.I)
# Words that go with a removed citation: "..., as noted in evidence [7].",
# "... according to [7].", '"..." is supported by [7].'
GOES_ALONG: Final[re.Pattern[str]] = re.compile(
    r"(?:,?[ \t]+as(?:[ \t]+(?:[a-z]+ly[ \t]+)?[a-z]+(?:ed|en|wn))?"
    r"[ \t]+(?:in|by|on)"
    r"|,?[ \t]+(?:according to|as per|per|see)"
    r"|(?<=[\"\u201d])[ \t]+(?:is|are|was|were)(?:[ \t]+[a-z]+){0,2}"
    r"[ \t]+(?:by|from|in|on))"
    r"(?:[ \t]+(?:the[ \t]+)?(?:citations?|documents?|evidence|passages?"
    r"|sources?))?[ \t]*$", re.I)
# Words that lead to a citation, too, but belong to what stands before them.
# Without the citation the sentence would be broken.
LEADS_TO: Final[re.Pattern[str]] = re.compile(
    r"(?<![^\s(])(?:about|and|are|as|at|be|between|but|by|from|in|into|is"
    r"|like|of|on|or|per|than|that|the|through|to|under|via|was|were|whereas"
    r"|while|with)[ \t]*$", re.I)
_SOURCE: Final[str] = (
    r"(?:see|cf\.?|evidence|citations?|sources?|passages?"
    r"|ref(?:erence)?s?\.?)")
# What a removed citation leaves in brackets: "(see )".
EMPTY: Final[re.Pattern[str]] = re.compile(
    rf"[ \t]*\({_SOURCE}?[\s,;:]*\)", re.I)
# The same with more behind it: "(evidence , as you decided)".
EMPTY_BEGIN: Final[re.Pattern[str]] = re.compile(
    rf"\({_SOURCE}?[ \t]*[,;:][ \t]*(?=\w)", re.I)

# Citation numbers are local to the answer that originally used them.
SOURCE_WORD: Final[str] = r"(?:sources?|src)"

# A citation written with a word, such as "[source 3]", "[Citation 1]" or
# "[Sources 3 and 6]". Normalize these only when a number is supplied.
WORDED_CITATION: Final[re.Pattern[str]] = re.compile(
    r"\[\s*(?:sources?|src|citations?)\s*:?\s*"
    r"(\d+(?:\s*(?:,|and|&)\s*(?:(?:sources?|citations?)\s*)?\d+)*)\s*\]",
    re.IGNORECASE,
)

# Code (group 1), or "citation 4", "Citation: 10", "citation numbers 2 and 3".
# Reading notes use this word for the location of a passage.
WORDED_NOTE: Final[re.Pattern[str]] = re.compile(
    r"(`+)[\s\S]*?\1"
    r"|\b(citations?(?:[ \t]+numbers?)?[*_ \t]*:?[*_ \t]*)"
    r"(\d+(?:[ \t]*(?:,?[ \t]*(?:and|&)|[,–-])[ \t]*\d+)*)"
    r"(?![\w%]|[ \t]+%|[.,]\d)",
    re.IGNORECASE,
)

# "Citations 2 and 3", "part 4".
NAMED_PLACE: Final[str] = (
    r"\b(?:passages?|citations?|notes?|parts?)\s+\d+"
    r"(?:\s*(?:,|and|to|[\u2013-])\s*\d+)*")

# In front of a page that a reading note cites: "[Page 3]", "[p. 3]".
PAGES: Final[str] = r"pages?|p\."
