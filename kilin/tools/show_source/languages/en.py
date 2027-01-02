"""Recognize what source a request means, and write around it in English.

Key Features
------------
- Words by which somebody asks to see a source.
- What to do without an earlier answer that has sources.
- That a passage is no longer in the documents.

Module Structure
----------------
The comment above a constant tells where the text stands. Words in braces, such
as ``{place}``, are filled in. A pair of texts is for one thing and for
several.

Examples
--------
>>> from kilin.tools.show_source.languages.en import SAVED_EARLIER
>>> SAVED_EARLIER
'saved earlier evidence, not verified current text'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ASKING_WORDS", "ASKS_MORE", "EXPLANATION", "NAMES_ANSWER", "NO_SOURCES",
    "SAVED_EARLIER",
]

# "Can I see these lines in the file, please?": words that ask to see a source
# but do not tell what it is about. Shorter words than these never count, nor
# do IGNORED_IN_MESSAGES of the common words.
ASKING_WORDS: Final[frozenset[str]] = frozenset((
    "show", "see", "let", "give", "get", "tell", "read", "open", "find",
    "look", "quote", "print", "display", "check", "want", "need", "like",
    "take", "pull", "say", "said", "come", "used", "written", "cited",
    "line", "sentence", "passage", "part", "place", "spot", "bit",
    "paragraph", "section", "page", "text", "word", "wording", "source",
    "code", "function", "file", "filename", "document", "original",
    "context", "reference", "evidence", "excerpt", "snippet", "answer",
    "where", "here", "again", "exact", "exactly", "just", "only", "around",
    "surrounding", "including", "itself", "behind", "full", "whole",
    "relevant", "previous", "these", "those", "them", "they", "one", "did",
    "had", "been",
))
# The user does not only want to see the text, although all words are among
# those: "Tell me what it says.", "Is there such a line?"
ASKS_MORE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:what|how)\b|\?", re.IGNORECASE)
# The request tells which earlier answer it means: "your first answer", "the
# question before that".
NAMES_ANSWER: Final[re.Pattern[str]] = re.compile(
    r"\b(?:answers?|questions?|reply|replies|turns?|messages?)\b"
    r"|\b(?:earlier|before|previously|ago)\b", re.IGNORECASE)
# There is nothing to show.
NO_SOURCES: Final[str] = (
    "I couldn't find an earlier answer with sources to show. Ask the question "
    "first, then ask to see its source."
)
# Behind the place of a passage that is no longer in the documents.
SAVED_EARLIER: Final[str] = "saved earlier evidence, not verified current text"
# What could not be done, in the list of incomplete items.
EXPLANATION: Final[str] = "Source explanation"
