"""Describe chats in English: title, outline, and what was said in them.

Key Features
------------
- Title of a chat, from the reply of the model or from the first question.
- Questions among the messages, for the outline.
- Answers that say that the documents do not state something.
- Endings of words, and words that nearly every turn has.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.chats import NOT_STATED
>>> NOT_STATED.search("The paper does not state the dose.") is None
False

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ABOUT_ME", "ASKS", "ENDINGS", "HELP_ME", "NOT_STATED", "ONE_WITH_S",
    "OWN_WORDS", "SMALL", "TITLE_LABEL", "UNDERSTANDING", "WHAT_IS",
]

# A model that was asked for a title can write "Title: Random forests".
TITLE_LABEL: Final[re.Pattern[str]] = re.compile(r"^title\s*:\s*", re.I)
# A title names the topic, not the request: "Help me understand random forests"
# becomes "Understanding random forests".
HELP_ME: Final[re.Pattern[str]] = re.compile(
    r"^help me understand\s+(?P<topic>.+)", re.I)
# A question that becomes such a title too: "What are random forests".
WHAT_IS: Final[re.Pattern[str]] = re.compile(
    r"^what (?:is|are)\s+(?P<topic>.+)", re.I)
UNDERSTANDING: Final[str] = "Understanding {topic}"
# A title that took the user for the topic: "Understanding me and forests".
ABOUT_ME: Final[re.Pattern[str]] = re.compile(
    r"\bunderstand(?:ing)? me\b", re.I)

# A message that asks something: with a question mark, or one of these words at
# its beginning.
ASKS: Final[re.Pattern[str]] = re.compile(
    r"\?|^\s*(?:what|which|who|whose|when|where|why|how|is|are|was|were|do"
    r"|does|did|has|have|had|can|could|should|would|will)\b",
    re.I,
)
_DOCUMENTS: Final[str] = (
    r"(?:documents?|materials?|papers?|articles?|manuscripts?|files?|texts?"
    r"|(?:re)?sources?|passages?|excerpts?|notes?|stud(?:y|ies)|evidence"
    r"|information|[\w-]+\.(?:pdf|md|txt|tex|docx?|ipynb|py|m))"
)
_ADVERB: Final[str] = (
    r"(?:(?:explicitly|directly|clearly|specifically|actually|itself|further"
    r"|any|provided|specified)\s+)*"
)
# "The material does not state ...", "... is not specified in the paper",
# "no information about ... in the documents".
NOT_STATED: Final[re.Pattern[str]] = re.compile(
    rf"\b{_DOCUMENTS}\b[^.!?]*?\b(?:do|does|did)(?:\s+not|n['\u2019]t)\s+"
    rf"{_ADVERB}(?:state|specify|mention|say|give|report|provide|contain"
    r"|describe|include|indicate|name|list|discuss|cover|explain|address)\b"
    r"|\b(?:is|are|was|were|be)(?:\s+not|n['\u2019]t)\s+"
    rf"{_ADVERB}(?:stated|specified|mentioned|given|reported|provided"
    r"|described|included|indicated|found|documented|available|discussed"
    rf"|determined)\b[^.!?]*?\b{_DOCUMENTS}\b"
    rf"|\bno\s+(?:information|mention|details?|indication|statement)\b[^.!?]*?"
    rf"\b{_DOCUMENTS}\b",
    re.I,
)

# One thing, although the word ends with "s".
ONE_WITH_S: Final[frozenset[str]] = frozenset((
    "atlas", "bias", "canvas", "chaos", "gas", "lens",
))
# Endings of other forms of a word, as in "mix" and "mixing" or "observe" and
# "observation", and how many letters have to be left without them.
ENDINGS: Final[dict[str, int]] = {
    "ing": 3, "ed": 3, "ment": 3, "ness": 3, "ity": 3, "ion": 5, "ation": 5,
}
# Words of their own, although "even" or "found" would be left.
OWN_WORDS: Final[frozenset[str]] = frozenset((
    "based", "basement", "casing", "comment", "evening", "exception",
    "finding", "foundation", "meaning", "outing", "priority", "projection",
    "publication", "setting", "specification",
))
# Units and small words, which would match nearly every turn.
SMALL: Final[re.Pattern[str]] = re.compile(
    r"(?:nm|ms|mw|\u00b5m|um|mm|cm|s|h|%|the|and|for|with)", re.I)
