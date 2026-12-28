"""Numbers and dates that are written as words in English.

Key Features
------------
- Numbers up to ninety-nine, ordinals such as "tenth", and "per cent".
- Months and days of the week.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.number_words import WORD
>>> WORD.search("in twenty-four samples")[0]
'twenty-four'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "DATES", "ONE", "ORDINAL", "ORDINALS", "PERCENT", "TENS", "UNITS",
    "UP_TO_TWENTY", "WORD",
]

# "45 %", "45 per cent".
PERCENT: Final[re.Pattern[str]] = re.compile(r"\s*(?:%|per ?cent\b)", re.I)
# "Seven".
UNITS: Final[dict[str, int]] = {
    word: value for value, word in enumerate((
        "zero one two three four five six seven eight nine ten eleven "
        "twelve thirteen fourteen fifteen sixteen seventeen eighteen "
        "nineteen"
    ).split())
}
# "Forty".
TENS: Final[dict[str, int]] = {
    word: value for value, word in zip(range(20, 100, 10), (
        "twenty thirty forty fifty sixty seventy eighty ninety"
    ).split())
}
# One such number, also "forty-seven" or "forty seven". The groups are ``tens``
# with ``ones``, or ``unit``.
WORD: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:(?P<tens>{'|'.join(TENS)})(?:[- ](?P<ones>"
    rf"{'|'.join(list(UNITS)[1:10])}))?|(?P<unit>{'|'.join(UNITS)}))\b",
    re.I,
)

# "Zero" to "twenty", for how many documents a message asks for.
UP_TO_TWENTY: Final[dict[str, int]] = {**UNITS, "twenty": 20}
# "One" mostly stands for something else: "the one without ash".
ONE: Final[str] = "one"
# "Every tenth file". "First" and "second" mostly stand for an order.
ORDINALS: Final[dict[str, int]] = {
    word: number for number, word in enumerate((
        "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
        "tenth", "eleventh", "twelfth"), 3)}
# One of them.
ORDINAL: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{'|'.join(ORDINALS)})\b", re.I)
# Months and days of the week.
DATES: Final[str] = (
    "january february march april may june july august september october "
    "november december monday tuesday wednesday thursday friday saturday "
    "sunday"
)
