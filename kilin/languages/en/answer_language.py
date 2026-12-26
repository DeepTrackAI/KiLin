"""Recognize in English which language an answer should have.

Key Features
------------
- Requests for Chinese, Japanese or Korean characters, or against them.
- Requests for a language with Latin letters.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.answer_language import NON_CJK_REQUEST
>>> NON_CJK_REQUEST.search("Answer in Swedish.")[0]
'in Swedish'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["CJK_NEGATIVE", "CJK_REQUEST", "NON_CJK_REQUEST"]

# "Answer in Japanese", "write the Chinese characters". Chinese, Japanese and
# Korean characters are kept out of an answer unless they are asked for.
# ``{language}`` is one of ``CJK_REQUEST_WORDS`` in the packaged defaults.
CJK_REQUEST: Final[str] = (
    r"\b(?:in|into|using)\s+(?:(?:simplified|traditional|the)\s+)*"
    r"{language}\b|"
    r"\b(?:use|include|show|write|print|quote|give|provide|output)\s+"
    r"(?:(?:me|a|the|some|its|original|simplified|traditional)\s+)*"
    r"{language}\b|"
    r"\b{language}"
    r"\s+(?:for|translation|equivalent|characters?|spelling|version)\b|"
    r"^\s*{language}(?:,?\s+(?:please|only))?[.!?]?\s*$"
)
# "Do not use Chinese characters", "Japanese is not needed".
CJK_NEGATIVE: Final[str] = (
    r"\b(?:do\s+not|don['\u2019]t|never|avoid|without|no|exclude|stop)\b"
    r"[^,.!?;\n]{0,80}\b{language}\b|"
    r"\b{language}"
    r"(?:\s+\w+){0,3}\s+not\s+(?:needed|wanted|allowed|requested)\b"
)
_LATIN_LANGUAGE: Final[str] = (
    r"(?:english|french|german|spanish|italian|portuguese|swedish|"
    r"norwegian|danish|dutch|finnish|icelandic|polish|czech|turkish|"
    r"pinyin|romaji|romanized\s+\w+|latin(?:[- ]script|\s+letters)?)"
)
# Recognize common explicit switches away from CJK without treating every
# occurrence of a language name as an instruction. This is not a parser.
NON_CJK_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"\b(?:in|into|use|using)\s+(?:only\s+)?" + _LATIN_LANGUAGE
    + r"\b|\b" + _LATIN_LANGUAGE + r"\s+(?:only|please)\b",
    re.IGNORECASE,
)
