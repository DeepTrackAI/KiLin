"""Recognize in English what a reference is cited for.

Key Features
------------
- Which list of references a message means, and whether it wants links only.
- Citations that are written out: "see Refs. 4-6".
- The words that a reference is cited for, and sentences that only attribute.
- Lists of other papers on the cover sheet of a publisher.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.tools.reference_check.languages.en import CITED_FOR_START
>>> CITED_FOR_START.sub("", "We follow it using an established method")
'an established method'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ANAPHORA", "ATTRIBUTION", "CITED_FOR_START", "COVER_BOX",
    "IGNORED_IN_ENTRIES", "JOINS", "LINK_REQUEST", "LIST_WORDS",
    "MAIN_LIST_WORDS", "NOT_CITED", "PUBLICATION_ATTRIBUTION", "REFERENCE",
]


# What a message asks for.

# A request for bibliographic links must not run the expensive claim audit.
LINK_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"\b(?:links?|urls?|dois?|online|web)\b",
    flags=re.I,
)
# Words of a reference-list heading that do not tell lists apart.
LIST_WORDS: Final[frozenset[str]] = frozenset(
    {
        "references",
        "reference",
        "and",
        "notes",
        "bibliography",
        "literature",
        "cited",
        "works",
    }
)
# Words that mean the paper's first, main list.
MAIN_LIST_WORDS: Final[frozenset[str]] = frozenset({"main", "primary"})


# How a paper cites its references.

# The word in front of the number of a citation that is written out.
REFERENCE: Final[str] = r"[Rr]efs?"
# Words before a parenthesized number that make it an equation or a step,
# not a citation: "Equation (1)", "Eqs. (1) and (2)", "step (3)".
NOT_CITED: Final[re.Pattern[str]] = re.compile(
    r"\b(?:equations?|eqs?\.|steps?)\s*(?:\(\d+\)\s*(?:,|and|or)\s*)*$",
    flags=re.I,
)

# Words after which the phrase a reference is cited for starts ("using a
# previously established tracking method⁴⁰").
CITED_FOR_START: Final[re.Pattern[str]] = re.compile(
    r".*\b(?:using|with|by|via|such as|like|including|from|see|e\.g\.|"
    r"i\.e\.|than|as in|following)\s+",
    flags=re.I | re.S,
)
# What can join such a phrase with the one before.
JOINS: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:and|or|but)\s+", re.I)
# A phrase that only attributes the sentence to the reference ("already
# observed in the 1st AnDi Challenge", "as reported in"): the reference is
# cited for the whole sentence.
ATTRIBUTION: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:already|previously|first|as)\s+)*(?:observed|reported|"
    r"shown|described|found|discussed|demonstrated|noted|seen|proposed|"
    r"suggested|done|introduced)\b",
    flags=re.I,
)
# Anaphoric claims need the antecedent to retrieve relevant passages.
ANAPHORA: Final[re.Pattern[str]] = re.compile(
    r"\b(?:this|these|those|such|its|their|it|they)\b",
    flags=re.I,
)
# Source-attribution sentences must be matched to the actual study, not
# to a passage containing the otherwise uninformative word "published".
PUBLICATION_ATTRIBUTION: Final[re.Pattern[str]] = re.compile(
    r"^(?:the\s+)?(?:"
    r"(?:results|findings)\s+of\s+(?:this|the)\s+"
    r"(?:study|analysis|work)\s+(?:were|was|have been|has been)|"
    r"(?:this|the)\s+(?:study|analysis|work)\s+"
    r"(?:was|were|has been|have been)"
    r")\s+published\b",
    flags=re.I,
)


# What a reference and a paper have in common.

# A publisher cover sheet's list of other papers ("You may also like" ...
# "This content was downloaded from IP address ..."), removed from the
# first page so those papers do not match it; without the closing line,
# the rest of the page is removed.
COVER_BOX: Final[re.Pattern[str]] = re.compile(
    r"(?:you may also like|related content|recent citations|related "
    r"articles)(?:.*?this content was downloaded from[^\n]*|.*)",
    flags=re.I | re.S,
)

# Words that do not tell whether an entry and a paper belong together.
IGNORED_IN_ENTRIES: Final[frozenset[str]] = frozenset(
    {"journal", "volume", "press", "article", "research", "issue",
     "pages", "et al", "https", "doi", "the", "with", "from"}
)
