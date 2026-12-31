"""Tell in English what an answer about facts comes from.

Key Features
------------
- Which passages were read for a quick answer.
- What was left out.
- That a part of a document does not state something, which is no finding.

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

import re
from typing import Final

__all__ = [
    "ABOUT_THE_TEXT", "BEST_RANKED", "BEST_WITH", "CLAUSE_END", "INCOMPLETE",
    "LEFT_OUT", "NEGATIVE", "NONE_WITH", "NOT_STATED", "ONLY_MENTIONED",
    "OR_CLOSEST", "QUICK", "TEXT_WORDS", "THOSE_WITH",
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
# The documents gave more findings than one prompt can take.
LEFT_OUT: Final[str] = (
    "Written from the {kept} of {all} findings that rank best for the "
    "question; ask about fewer documents to use all of them."
)

# What a model reports about a part of a document.

_ADVERB: Final[str] = r"(?:(?:\w+ly|further|itself|even|yet|any)\s+){0,2}"
_STATE: Final[str] = (
    r"(?:state|specify|mention|say|give|report|provide|describe|indicate"
    r"|name|list|discuss|address|explain|note|tell|disclose)"
)
_STATED: Final[str] = (
    r"(?:stated|specified|mentioned|given|reported|provided|described"
    r"|indicated|named|listed|discussed|addressed|explained|noted|disclosed)"
)
_INFORMATION: Final[str] = (
    r"(?:information|mention|details?|indication|references?\s+to)")
# That something is not there: "not reported", "the text does not mention it",
# "does not contain any details", "no information", "nothing relevant",
# "weight: nothing", "n/a", or only a dash.
NOT_STATED: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:not|never)\s+{_ADVERB}{_STATED}\b"
    rf"|\b(?:do|does|did)(?:\s+not|n['\u2019]t)\s+{_ADVERB}(?:{_STATE}"
    rf"|(?:contain|include|have)\s+{_ADVERB}(?:\w+\s+)?{_INFORMATION})\b"
    r"|(?:^|\b(?:is|gives?|has|contains?|provides?|with)\s+)no\s+"
    rf"(?:\w+\s+){{0,2}}?(?:{_INFORMATION}|statement|data|value|number"
    r"|figure|date|name)\b"
    r"|\bnothing\s+(?:(?:here|in\s+(?:this|the|these)\s+\w+)\s+)?"
    r"(?:(?:is|was)\s+)?(?:said|stated|mentioned|relevant|about|on)\b"
    # Not "an unspecified form", which can be a fact.
    r"|\bun(?:stated|specified|mentioned|reported)\b(?=\W*(?:$|in\b|here\b))"
    r"|^\s*(?:nothing|not\s+(?:found|applicable)|n/a|[-\u2013\u2014]+)\W*$",
    re.I,
)
# Between two clauses, of which one can be such a remark: "40 ms, but the gain
# is not given", "40 ms, gain not given".
CLAUSE_END: Final[re.Pattern[str]] = re.compile(
    r"(;\s+|(?<=[.!?])\s+|,?\s+(?:but|although|though|while|whereas)\s+"
    rf"|,\s+(?=(?:[\w-]+\s+){{0,6}}?(?:not|never)\s+{_ADVERB}{_STATED}\b))",
    re.I,
)
# What is left of "The text discusses bells, but does not mention their
# weight". With a number, it can be a fact.
ABOUT_THE_TEXT: Final[re.Pattern[str]] = re.compile(
    r"(?:the|this)\s+(?:text|document|passage|part|section|paper|article"
    r"|study|material|file|note)\s+(?:\w+ly\s+|also\s+)?(?:discuss|mention"
    r"|describe|focus|refer|talk|deal|cover)(?:s|es)?\b\D*$",
    re.I,
)
# What is left of "The weight is mentioned but not specified".
ONLY_MENTIONED: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:is|are|was|were)\s+(?:\w+ly\s+)?{_STATED}\W*$", re.I)
# Words that speak about the text itself, or about any fact.
TEXT_WORDS: Final[str] = (
    "text document passage part section paper article study material file "
    "note page state stated specify specified mention mentioned say give "
    "given report reported provide provided describe described indicate "
    "indicated name named list listed discuss discussed address addressed "
    "explain explained noted tell disclose disclosed information detail "
    "indication statement data value number figure date unstated unspecified "
    "unmentioned unreported explicitly specific specifically"
)
# In a sentence of a document that says that something is missing: "The age of
# the bells is not known."
NEGATIVE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:not|never|no|nor|neither|none|nobody|nothing|without|cannot|n/a"
    r"|un(?:stated|specified|mentioned|reported|known|clear|published"
    r"|available|documented|recorded)|missing|omit(?:s|ted)?|withheld"
    r"|lack(?:s|ed|ing)?)\b|n['\u2019]t\b",
    re.I,
)
