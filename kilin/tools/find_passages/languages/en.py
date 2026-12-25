"""Recognize in English that a message asks for passages.

Key Features
------------
- "All sentences that mention ...", in front of the topic.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.tools.find_passages.languages.en import REQUEST_WORDS
>>> REQUEST_WORDS.sub("", "Show passages about bleaching")
'bleaching'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["REQUEST_WORDS"]

# Words that ask for passages rather than name the topic; they are removed
# from the question when the router gives no usable topic.
REQUEST_WORDS: Final[re.Pattern[str]] = re.compile(
    r"^.*?\b(?:sentences?|passages?|parts?|paragraphs?|places?)\b"
    r"(?:\s+(?:that|which|where))?(?:\s+(?:are|is))?"
    r"(?:\s+(?:talking|talk|talks|discussing|discuss|discusses|about|on|"
    r"mentioning|mention|describing|describe))*\s*",
    flags=re.I,
)
