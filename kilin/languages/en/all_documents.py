"""Recognize in English that a message is about several documents.

Key Features
------------
- "All papers", "each of the studies", "all of them".
- A number of documents: "the three selected papers".
- Other things that can be many, such as functions or participants.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.all_documents import COUNT
>>> COUNT.search("Compare the two papers")["count"]
'two'

"""

from __future__ import annotations

import re
from typing import Final

from kilin.languages.en.number_words import UP_TO_TWENTY

__all__ = [
    "ALL_OF_THEM", "ALL_SOURCES", "CLAUSES", "COUNT", "FOCUSED_REFERENT",
    "REFERENTS",
]

# Counts describe a requested subset unless a document quantifier says
# otherwise. Keep the two expressions independent.
_NUMBER: Final[str] = rf"(?:{'|'.join(UP_TO_TWENTY)}|[1-9]\d?)"
_DOCUMENTS: Final[str] = (
    r"(?:papers?|articles?|stud(?:y|ies)|documents?|"
    r"sources?(?!\s+of\b)|pdf(?:s|\s+files?)?|works?)"
)
_PLURAL_DOCUMENTS: Final[str] = (
    r"(?:papers|articles|studies|documents|sources(?!\s+of\b)|"
    r"pdf(?:s|\s+files)|works)"
)
# Only recognizable noun modifiers may intervene. Arbitrary words could
# cross an entity or a preposition ("all functions in the sources").
_MODIFIER: Final[str] = (
    r"(?:the|these|those|my|our|your|their|single|individual|current|"
    r"selected|indexed|available|eligible|relevant|remaining|included|"
    r"listed|retrieved|uploaded|attached|provided|supplied|cited|"
    r"referenced|mentioned|specified|original|previous|earlier|recent|"
    r"latest|new|existing|recently|published|unpublished|peer[- ]reviewed|"
    r"scientific|research|experimental|theoretical|computational|empirical|"
    r"academic|review|conference|journal|project|primary|secondary|clinical|"
    r"independent|related|full[- ]text|accessible|unreadable|readable|"
    r"different|distinct|other|open[- ]access|important|main|key)"
)
_MODIFIERS: Final[str] = rf"(?:{_MODIFIER}\s+){{0,5}}"
_COUNTED_MODIFIERS: Final[str] = (
    rf"{_MODIFIERS}(?:{_NUMBER}\s+(?:of\s+)?{_MODIFIERS})?"
)
# A document word used as a modifier is not the head of the phrase.
# For example, "each study participant" and "all source files" quantify
# participants and files, not studies and documentary sources.
_HEAD_END: Final[str] = (
    r"\b(?!\s+(?:files?|codes?|participants?|subjects?|patients?|"
    r"authors?|groups?|cohorts?|arms?|sites?|samples?|designs?|protocols?|"
    r"methods?|functions?|classes|results?|titles?|abstracts?|"
    r"identifiers?|names?|paths?|formats?|types?)\b)"
)
# "All papers", "every study", "across the documents".
ALL_SOURCES: Final[re.Pattern[str]] = re.compile(
    rf"\ball\s+(?:of\s+)?{_COUNTED_MODIFIERS}"
    rf"{_PLURAL_DOCUMENTS}{_HEAD_END}"
    rf"|\b(?:each|every)(?:\s+(?:single|one))?\s+"
    rf"(?:of\s+{_COUNTED_MODIFIERS}|{_MODIFIERS})"
    rf"{_DOCUMENTS}{_HEAD_END}"
    rf"|\bacross\s+{_MODIFIERS}{_PLURAL_DOCUMENTS}{_HEAD_END}",
    re.IGNORECASE,
)
# Plural entities that may be the antecedent of "them". Many also occur
# in scientific questions, so a mention anywhere is not a veto.
_ENTITIES: Final[str] = (
    r"(?:functions|methods|classes|callers|callees|modules|scripts|"
    r"variables|parameters|arguments|tests|fields|attributes|commands|"
    r"objects|cells|notebooks|calls|exceptions|endpoints|components|"
    r"packages|libraries|dependencies|tools|files|participants|subjects|"
    r"patients|authors|groups|cohorts|arms|sites|samples|experiments|"
    r"algorithms|conditions|models|results|datasets|features|errors|"
    r"approaches|techniques|strategies|implementations|examples|cases|"
    r"things|designs|protocols|titles|abstracts|identifiers|names|"
    r"paths|formats|types)"
)
# "All of these classes" has a demonstrative determiner, not a pronoun.
# Explicit document phrases are already handled by ``_ALL_SOURCES``.
ALL_OF_THEM: Final[re.Pattern[str]] = re.compile(
    r"\b(?:all|each(?:\s+one)?|every\s+one)\s+of\s+"
    rf"(?:them|(?:these|those)(?!\s+{_COUNTED_MODIFIERS}"
    rf"(?:{_DOCUMENTS}\s+)?{_ENTITIES}\b))\b",
    re.IGNORECASE,
)
_REFERENT: Final[str] = (
    rf"(?P<documents>{_PLURAL_DOCUMENTS}{_HEAD_END})|{_ENTITIES}\b"
)
# What "them" means later: "Which papers ...", "List the functions ...". The
# group ``documents`` is empty if it is something else than documents.
FOCUSED_REFERENT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:which|what|list|identify|find|name|compare|summari[sz]e|"
    r"review|read|describe|explain|evaluate|analy[sz]e|discuss|"
    r"consider|show)\s+"
    rf"{_COUNTED_MODIFIERS}(?:{_REFERENT})",
    re.IGNORECASE,
)
# The same without a verb in front of it.
REFERENTS: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_REFERENT})", re.IGNORECASE,
)
# "The two papers", "three of the studies". The group ``count`` is the number.
COUNT: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\w.-])(?P<count>{_NUMBER})\s+(?:of\s+)?{_MODIFIERS}"
    rf"{_PLURAL_DOCUMENTS}{_HEAD_END}",
    re.IGNORECASE,
)
# The parts of "read the papers, and then list them".
CLAUSES: Final[re.Pattern[str]] = re.compile(
    r"[.!?;]|,\s+(?:and|then)\s+", re.IGNORECASE)
