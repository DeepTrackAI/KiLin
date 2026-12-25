"""Name in English how well a source supports a statement.

Key Features
------------
- The verdicts, and whether a quote confirms them.
- What is said about a verdict without a good quote.

Module Structure
----------------
The comment above a constant tells what it is for. The keys of the tables are
fixed words of the code. Words in braces, such as ``{quote}``, are filled in.

Examples
--------
>>> from kilin.languages.en.verdicts import VERDICTS
>>> VERDICTS["not found"]
'no matching passage'

"""

from __future__ import annotations

from typing import Final

__all__ = [
    "CONTRADICTED_MISSING", "CONTRADICTED_SHORT", "CONTRADICTED_WITHOUT",
    "NO_TEXT", "QUOTE_CHECKS", "QUOTE_MISSING", "QUOTE_SHORT", "UNRATED",
    "VERDICTS",
]

# The names of the verdicts, by the words that the model uses. "Not found" only
# means that the passages are not about the statement. The last one is KíLín's:
# without a quote, the user has to check it.
VERDICTS: Final[dict[str, str]] = {
    "supported": "supported",
    "partly supported": "partly supported",
    "not supported": "not supported",
    "contradicted": "contradicted",
    "background": "background",
    "not found": "no matching passage",
    "unclear": "unclear",
    "failed": "failed",
    "no text": "no text",
    "to check": "to check",
}
# Whether the quote of the model is in the document, by what the check found.
QUOTE_CHECKS: Final[dict[str, str]] = {
    "exact": "quote found",
    "approximate": "quote close",
    "rejected": "quote not found",
    "short": "quote too short",
    "missing": "no quote",
}
# In place of a score, beside empty stars.
UNRATED: Final[str] = "unrated"
# Behind the comment of the model, if its quote does not confirm the verdict.
QUOTE_SHORT: Final[str] = "(Its quote, “{quote}”, is too short to check.)"
QUOTE_MISSING: Final[str] = "(Its quote, “{quote}”, is not in the passages.)"
# The same for "contradicted", which then becomes "not supported".
CONTRADICTED_SHORT: Final[str] = (
    "(Judged contradicted, but its quote, “{quote}”, is too short to check.)"
)
CONTRADICTED_MISSING: Final[str] = (
    "(Judged contradicted, but its quote, “{quote}”, is not in the passages.)"
)
CONTRADICTED_WITHOUT: Final[str] = (
    "(Judged contradicted, but it quoted no contradicting sentence.)"
)
# In place of a comment.
NO_TEXT: Final[str] = "The file has no searchable text."
