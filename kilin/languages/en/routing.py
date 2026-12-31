"""Tell in English whether a message asks for something, and for what.

Key Features
------------
- Statements: "We use the 532 nm laser." asks for nothing.
- Requests, and whether they bring the text to work on.
- Replies to a question of KíLín: "Yes, please."
- Questions about an earlier answer, and for the pages of what they ask for.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.routing import TELLS
>>> TELLS.match("The laser is broken.") is None
False

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ASKS_FOR_PAGES", "DEFINITE", "EARLIER_ANSWER", "OWN_TEXT", "REPLY",
    "REQUEST", "TELLS", "TEXT_IN_HAND", "THIS",
]

# A sentence that only tells something: "We use the 532 nm laser.", "The laser
# is broken." One that wants something, or a part of a sentence, is a request.
TELLS: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:ok|okay|yes|no|well|so|also|and|but|now|then|thanks)\b[,.]?\s+)*"
    r"(?:(?:i|we|he|she|it|they)(?:['\u2019](?:ve|re|m|s|ll))?\s+"
    r"(?:(?:now|also|always|never|only|just|all|both|have|has|had|will|do"
    r"|does|did|are|am|is|not)\s+)*+"
    r"(?!(?:want|need|like|wish|wonder(?:ing)?|hope|expect|ask|require"
    r"|request|prefer|should|could|would|must|may|might|shall|can(?:not)?"
    r"|look(?:ing)?|interested|going|curious|(?:un)?sure|forg[eo]t|know"
    r"|remember|understand|to|(?:an?|one|some|another)\s+(?:questions?"
    r"|requests?|favou?r))\b|(?:ca|do|did)n['\u2019]t\b)[a-z\d]"
    r"|(?:the|my|our|their|his|her|its|this|that|these|those|there|all|each"
    r"|every|both|no|an?)\b"
    r"(?:(?!\b(?:that|which|who|whose|where|when|if)\b)[^,;:()])*?"
    r"\s(?:is|are|was|were|has|have|had|does|do|did|will|holds|applies"
    r"|means|comes|goes|takes|gives|contains|begins|belongs|lasts)\b)",
    re.I,
)
# A whole message that only agrees or refuses: "OK", "Yes, please.", "No,
# thanks.", "Great, do that!" Not "Thanks!" or "I see.", which are no replies
# to a question.
REPLY: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:ok|okay|yes|yep|yeah|yup|no|nope|sure|right|exactly|correct"
    r"|agreed|fine(?:\s+(?:by|with)\s+me)?|good|great|cool|nice|perfect"
    r"|awesome|absolutely|definitely|certainly|of\s+course|go\s+ahead"
    r"|why\s+not|sounds\s+(?:good|fine|right)|i\s+agree"
    r"|(?:(?:please|we|let['\u2019]?s)\s+)?do\s+(?:it|that|so)|please\s+do"
    r"|(?:that|it)(?:['\u2019]s|\s+is)\s+(?:right|fine|good|ok|okay|correct)"
    r"|(?:it|that)\s+is(?:\s+not)?|not\s+(?:now|yet|really|necessary))"
    r"\b[\s,.!]*)++"
    r"(?:please\b[\s,.!]*)?(?:(?:thanks|thank\s+you)(?:\s+a\s+lot)?[\s,.!]*)?",
    re.I,
)
# The message says something about an earlier answer: "the papers you cited".
EARLIER_ANSWER: Final[re.Pattern[str]] = re.compile(
    r"\b(?:you|your|cited|quoted|listed|answer|answers|previous|earlier"
    r"|above|just|that|this|these|those|them)\b",
    re.I,
)
# Wording that tells whether a request has a text to work on (see
# ``_without_text`` in ``kilin.answering``). A statement ("We use the 532 nm
# laser."), a question and a lasting wish ("In all texts, ...") are no
# requests: they begin with one of these words, or have an auxiliary verb
# near their beginning.
REQUEST: Final[re.Pattern[str]] = re.compile(
    r"^\W*(?>(?:(?:good\s+(?:morning|afternoon|evening)|hi|hello|please|now"
    r"|then|next|also|and|ok(?:ay)?|so)\b\W*)*)"
    r"(?:(?:can|could|would|will)\s+(?:you|we|i)\s+(?:please\s+)?"
    r"(?:have\s+)?|let(?:'s|\s+us)\s+|(?:i|we)\s+need\s+"
    r"|i\s+(?:want|would\s+like)\s+|(?:i|we)'d\s+like\s+"
    r"|what\s+would\s+be\s+)?"
    r"(?!(?:we|i|you|he|she|it|they|the|our|my|your|his|her|its|their|this"
    r"|that|these|those|there|here|in|on|at|by|from|to|with|without|for|all"
    r"|both|each|every|no|not|never|always|do|does|did|don|is|are|was|were"
    r"|has|have|had|can|could|would|will|should|may|must|which|what|who"
    r"|whose|when|where|why|how|if|because|since|although|as|but|or|yes"
    r"|thanks?|only|use|avoid|keep|remember|note)\b)"
    r"(?!(?:[\w-]+\s+){1,4}(?:am|is|are|was|were|has|have|had|will|should"
    r"|must)\b)\w",
    re.I,
)
# A quotation, words behind a colon, a further sentence or line, a list
# that follows, or content given as "say that ...".
OWN_TEXT: Final[re.Pattern[str]] = re.compile(
    r"[\"\u201c\u201d\u201e\u00ab\u00bb]"
    r"|(?<!\w)['\u2018][^'\u2019\n]+['\u2019](?!\w)"
    r"|:\s+\S|(?<!\bmax)(?<!\bmin)[.!?\u2026]\s+\S|\n\s*\S|\bfollowing\b"
    r"|\b(?:say|stat|mention|tell|add|not)(?:e|s|es|ing)?\s+(?:\w+\s+){0,2}"
    r"that\b",
    re.I,
)
# A part of the text in hand ("the last sentence", "the wording").
TEXT_IN_HAND: Final[re.Pattern[str]] = re.compile(
    r"\bthe\s+(?:(?:last|first|second|third|fourth|fifth|next|previous|final"
    r"|whole|entire)\s+\w+|text|draft|wording|phrasing|style|tone|language)\b",
    re.I,
)
# What can stand before the name of a text: "the", "our" with some words.
DEFINITE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:the|my|our|your|its|their|his|her)\s+((?:[\w-]+\s+){0,4})$", re.I
)
# The same for a text that is there: "this paragraph".
THIS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:this|these)\s+(?:[\w-]+\s+)?$", re.I
)

# A question that wants the pages of what it asks for: "citing each physical
# page", "on which page", "with page numbers". Not "from the scanned page" or
# "how many pages".
ASKS_FOR_PAGES: Final[re.Pattern[str]] = re.compile(
    r"\b(?:which|what|with|by|cit\w+|giv\w+|nam\w+|includ\w+|stat\w+|"
    r"add\w*|specif\w+|indicat\w+|mention\w*)\s+"
    r"(?:(?:the|its|their|all|each|every|exact|physical|pdf|corresponding|"
    r"relevant)\s+){0,3}"
    r"pages?\b(?!\s+(?:\d|size|limit|count|length|layout))"
    r"|\bpage\s+(?:numbers?|references?|citations?)\b",
    re.IGNORECASE,
)
