"""Recognize in English which documents a message means.

Key Features
------------
- Comparisons, and what is compared.
- Documents that were named before: "it", "this paper", "both studies".
- The whole project, and all other documents.
- Papers in contrast to a bibliography.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.document_choice import SET_BACK
>>> SET_BACK.search("How do these papers differ?")[0]
'these papers'

"""

from __future__ import annotations

import re
from typing import Final

from .number_words import UP_TO_TWENTY

__all__ = [
    "ABSENT", "ADDITION", "ANOTHER", "ANOTHER_DOCUMENT", "BACK",
    "BIBLIOGRAPHY_WORDS", "COMPARED_WITH", "COMPARES", "COMPARE_BACK",
    "COMPARISON", "DOCUMENT_REFERENT", "FIRST_RESULT", "GOES_ON", "LOCATIVE",
    "LOOKUP_WORDS", "ORPHAN_BACK", "OUTPUT_CLAUSE", "PAPER_WORDS", "PART_OF",
    "PLURAL", "PROJECT", "REMAINDER", "RESULT_BACK", "REVISION",
    "SAME_DOCUMENT", "SET_BACK", "SEVERAL_BACK", "SEVERAL_DOCUMENTS",
    "TOPIC_NOUN",
    "WHICH_ONE", "WITHIN",
]

# "Compare A with B", "How do they differ?".
COMPARISON: Final[re.Pattern[str]] = re.compile(
    r"\b(?:compar\w*|contrast\w*|differ\w*|versus|vs\.?|between)\b",
    re.I,
)
# All others: "Compare A with the other papers".
REMAINDER: Final[re.Pattern[str]] = re.compile(
    r"\b(?:with|against|to|versus|vs\.?|from|and)\s+"
    r"(?:(?:the|all|any|each)\s+)*(?:others\b|(?:other|remaining)\s+"
    r"(?:papers?|articles?|studies|documents?|sources?|candidates?|files?))",
    re.I,
)
# Several documents: "all papers", "both studies".
PLURAL: Final[re.Pattern[str]] = re.compile(
    r"\b(?:all|each|every|both|these|those|other|remaining|several|multiple)"
    r"(?:\s+\w+){0,2}\s+(?:papers?|articles?|studies|documents?|sources?"
    r"|pdfs?|candidates?|files?)\b|\ball of them\b|\bwhole project\b",
    re.I,
)
# Explicit whole-project wording: "the project evidence", "summarize this
# collection". After a preposition ("one paper in this collection") it only
# locates something else and is not a request for the whole project.
PROJECT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:the|this|whole|entire)\s+(?:project|collection)\b"
    r"|\bproject(?:'s)?\s+(?:evidence|sources|documents|files)\b",
    re.I,
)
# In front of "the project", which is then a place: "one paper in this
# project".
LOCATIVE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:in|within|inside|from|of|across|throughout|among|for|about|on"
    r"|to|into|at|by|with|than)\s+(?:the\s+)?$",
    re.I,
)
_REFERENT: Final[str] = (
    r"(?:it|(?:this|that|the (?:same|previous))\s+"
    r"(?:paper|article|study|document|work|pdf|manuscript|publication|one))"
)
# A document that was named before: "What is its aim?".
BACK: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_REFERENT}|its|itself|the\s+(?:paper|study|article))\b",
    re.I,
)
# Behind words that can stand alone: "Which of the two is newer?", but not "the
# two methods".
_ALONE: Final[str] = (
    r"(?=\s*(?:[?.!,;:]|$)|\s+(?:agree|are|can|did|differ|disagree|do|does|had"
    r"|has|have|is|measures?|reports?|says?|shares?|shows?|uses?|was|were)\b)"
)
# "How good are its data?". Other words in front of "its" are a noun that it
# belongs to, or a verb of one: "How does yeast keep its shape?".
_BEFORE_ITS: Final[str] = (
    r"(?:\w+\s+|\w+\s+(?:i|they|we|you)\s+\w+\s+|(?:\w+\s+){1,2}"
    r"(?:about|all|are|did|do|does|for|has|have|is|of|was|were)\s+)?"
)
# What can stand between an "it" that is a document and the end of a question:
# "Who is it by?", "What does it conclude?". Not "What does it cost?", which is
# about a thing.
_BEHIND_IT: Final[str] = (
    r"(?:\s+(?:about|argue|by|claim|conclude|find|from|in|propose|published"
    r"|recommend|say|suggest|written(?:\s+by)?))?"
)
# A pronoun is not necessarily a reference to an earlier document. "It" often
# stands for nothing ("How long does it take to ...?"), or for something in the
# question itself ("What is X, and how is it used?"). Only a question that does
# not tell what it is about demands an earlier documentary operand: "Explain
# it", "Who wrote it?", "What's it about?", "What are its limits?".
ORPHAN_BACK: Final[re.Pattern[str]] = re.compile(
    r"\b(?:that|the (?:same|previous))\s+"
    r"(?:(?:paper|article|study|document|pdf|manuscript|publication)\b"
    rf"|(?:one|work)\b{_ALONE})"
    r"|^\s*(?:please\s+)?(?:(?:can|could|would) you\s+)?"
    r"(?:please\s+)?(?:(?:its|itself)\b|"
    r"(?:explain|summari[sz]e|read|describe|review|analyse|analyze|evaluate)"
    r"\s+(?:it|its)\b|(?:what|which|how|where|why|when|who)"
    rf"(?:['\u2019]s)?\s+(?:(?:\w+\s+){{0,3}}it{_BEHIND_IT}"
    rf"\s*(?:[?.!,;:]|$)|{_BEFORE_ITS}its\b))",
    re.I,
)
# Documentary referents ("that paper", "the study") need an earlier
# document. A bare pronoun can instead refer to something named in the
# question itself ("the calibration procedure and its limits").
DOCUMENT_REFERENT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:this|that|the (?:same|previous))\s+(?:paper|article|study"
    r"|document|work|pdf|manuscript|publication|one)"
    r"|the\s+(?:paper|study|article))\b",
    re.I,
)
# Less certain, but enough to speak of the document that the last answer was
# about: "Who paid for the work?", "And the weak points?", "How many took part
# in it?". In front of other words, "it" and "that" can stand for nothing ("How
# long does it take to ...?"), and "this" for something else ("this project").
GOES_ON: Final[re.Pattern[str]] = re.compile(
    r"^\W*(?:and|but|how\s+about|what\s+about)\b"
    r"|\bits\b|\b(?:it|that|this)(?=\s*(?:[?.!,;:]|$))"
    r"|\b(?:the|this)\s+(?:article|authors?|document|manuscript|paper"
    r"|publication|research(?:ers)?|study|work)\b",
    re.I,
)
# The same in a comparison: "Compare it with B".
COMPARE_BACK: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:with|against|to|versus|vs\.?|from|and)\s+{_REFERENT}\b"
    rf"|\b{_REFERENT}\s+(?:compare\w*|differ\w*)\b"
    rf"|\b(?:compare|contrast|between)\s+{_REFERENT}\b",
    re.I,
)
# A reference to a prior result can concern several established operands,
# unlike a reference to "that paper". Demonstrative plurals only inherit
# a set when the caller supplied conversational antecedents.
RESULT_BACK: Final[re.Pattern[str]] = re.compile(
    r"\b(?:this|that|the (?:same|previous|earlier|above|last|first)"
    r"|our (?:first|earlier|previous|last))\s+"
    r"(?:comparison|contrast)\b", re.I,
)
# "Our first comparison" is the earliest earlier comparison, not the
# nearest one.
FIRST_RESULT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:the|our) first\s+(?:comparison|contrast)\b", re.I,
)
# Wording that adds named operands to an earlier set ("... too").
ADDITION: Final[re.Pattern[str]] = re.compile(
    r"\b(?:too|also|as well|in addition|additionally|add(?:ed|ing)?|plus)\b",
    re.I,
)
_THEM: Final[str] = (
    r"\s+(?:articles|candidates|documents|files|papers|pdfs|sources|studies)\b"
)
_NUMBER: Final[str] = rf"(?P<number>{'|'.join(UP_TO_TWENTY)}|[2-9]|1\d)"
# Several documents that were named before: "both papers", "these studies",
# "the two papers".
SET_BACK: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:(?P<both>both)(?:\s+of\s+(?:the|these|those))?{_THEM}"
    rf"|(?:the|these|those)\s+{_NUMBER}(?:{_THEM}|{_ALONE})"
    rf"|both(?:\s+of\s+them)?{_ALONE}|(?:these|those){_THEM})", re.I,
)
# Words that a question about earlier things can begin with.
_ASKING: Final[str] = (
    r"(?:about|all|also|and|any|are|at|but|by|can|compare|could|describe|did"
    r"|do|does|each|either|evaluate|explain|for|from|had|has|have|how|if|in"
    r"|is|list|long|many|me|most|much|name|neither|none|now|of|old|on|please"
    r"|read|review|show|should|so|some|summari[sz]e|tell|that|the|then|to"
    r"|was|well|were|what|when|where|whether|which|who|whom|whose|why|will"
    r"|with|would|you)"
)
# Several documents or things of the last answer: "Do they agree?", "What are
# their limits?", "Which one is newer?". Not what the question names itself:
# "Do cells lose their nucleus?", "List the dyes and their colours."
SEVERAL_BACK: Final[re.Pattern[str]] = re.compile(
    rf"^\W*(?:{_ASKING}\W+)*(?:(?:they|them|theirs?|themselves)\b"
    r"|which\s+ones?\b(?!-)|(?:\w+\s+){1,3}them\b"
    rf"|(?:these|those)(?:{_ALONE}|\s+(?!\w+s\b)\w+)"
    r"|(?:how|what|which|whose)\s+(?:\w+\s+){1,2}"
    r"(?:are|can|could|did|do|had|have|should|were|will|would)\s+they\b)",
    re.I,
)
# "Make it shorter" is about the last answer and needs no document.
REVISION: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:please\s+)?(?:make (?:it|that|the (?:answer|response)) "
    r"(?:shorter|longer|more concise|clearer|simpler)|"
    r"(?:shorten|expand|rewrite|revise|rephrase|translate|format) "
    r"(?:it|that|(?:the |your )?(?:previous |last )?(?:answer|response))"
    r"|(?:present|put|format) it as (?:a |an )?\w+)"
    r"(?:[\s.!?]|$)", re.I,
)
# Unless the question itself presents the file as absent or hypothetical
# ("a missing BibTeX file (si_additions.bib)"): then it is a topic, not a
# document to read. "Read the missing file notes.pdf" still names one.
ABSENT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:an?\s+(?:missing|absent|non-?existent)|hypothetical)\s+"
    r"(?:[\w-]+\s+){0,3}\(?\s*$",
    re.I,
)
# "The deep learning framework" is a topic, "the earlier framework" a paper.
TOPIC_NOUN: Final[re.Pattern[str]] = re.compile(
    r"\b(?:framework|software|toolbox|toolkit|work|version)$")
# What makes it one paper after all.
WHICH_ONE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:earlier|previous|older|newer|latest|"
    r"original|first|20\d\d|19\d\d)\b")
_BESIDE: Final[str] = (
    r"\s*(?:,\s*)?(?:(?:compar\w*|contrast\w*|differ\w*)\s+)?"
)
# Behind the named documents: what they are compared with ("with our
# results"), but not how ("with regard to cost"). With a word like "our",
# this is certain. Without it, the text can also go on with an instruction:
# "and list the methods", "to find the newer one".
ANOTHER: Final[re.Pattern[str]] = re.compile(
    _BESIDE + r"(?:(?P<and>and)|with|against|versus|vs\.?|from|to)\s+"
    r"(?!\d|its\b|their\b|each other\b|at (?:most|least)\b"
    r"|(?:the |an? )?(?:[\w-]+ )?(?:aim|attention|citations?|criteria"
    r"|details?|emphasis|examples?|focus|goal|help|perspective|point|regard"
    r"|respect|table|view)\b)"
    r"(?P<which>(?:the|an?|our|my|your|all|any|each|every|others?|those|these"
    r"|that|this)\b)?"
)
# The same with a document that is not named: "with an unknown article".
ANOTHER_DOCUMENT: Final[re.Pattern[str]] = re.compile(
    _BESIDE + r"(?:with|against|versus|vs\.?|from|to|and)\s+"
    r"(?:an?|another|some)\s+"
    r"(?:(?!(?:about|between|by|for|from|in|of|on|to|with)\b)[\w-]+\s+){0,3}"
    r"(?:paper|article|study|document|manuscript|preprint|publication|report"
    r"|file|pdf)\b"
)
# In front of the named document: "Compare the abstract of".
PART_OF: Final[re.Pattern[str]] = re.compile(
    r"\b(?:in|within|of)\s+(?:(?:the|this|that|my|our)\s+)?"
    r"(?:(?:article|document|draft|file|manuscript|paper|study)\s+)?$", re.I)
# Behind it, another part of the same one: "with the conclusion", "with the
# second experiment", "from those in Table 2".
SAME_DOCUMENT: Final[re.Pattern[str]] = re.compile(
    _BESIDE + r"(?:and|with|against|versus|vs\.?|from|to)\s+"
    r"(?:(?:that|those|the\s+[\w-]+)\s+(?:from|in|of)\s+)?(?:the\s+)?"
    r"(?:(?:abstract|appendix|conclusions?|discussion|introduction|summary"
    r"|title)\b|(?:chapter|equation|fig(?:ure|\.)|section|table)\s*\S*\d"
    r"|(?:first|second|third|fourth|last|next)(?:\s+(?!(?:article|document"
    r"|file|paper|study)\b)[\w-]+)?\s*(?:[?.!,;]|$))", re.I)
# In front of the named document: "Compare our draft with", "How do our
# results differ from the file", "the difference between our results and".
COMPARED_WITH: Final[re.Pattern[str]] = re.compile(
    r"\b(?:with|(?<!according )to|against|versus|vs\.?|differ\w*\s+from"
    r"|between\b[^.?!]*\sand)\s+(?:(?:that|those)\s+(?:from|in|of)\s+)?"
    r"(?:(?:the|this|that|my|our|your)\s+)?"
    r"(?:(?:paper|article|study|document|manuscript|draft|file)\s+)?$",
    re.I,
)
# "Compare the methods within A" has one document.
WITHIN: Final[re.Pattern[str]] = re.compile(r"\b(?:in|within|of)\s+")
# "Save it as notes.md" names no document to read.
OUTPUT_CLAUSE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:save|export|write)\s+(?:it|the (?:answer|report|result))"
    r"\s+(?:as|to|in)\b", re.I,
)

# "Compare A with B", "How do they differ?", "A versus B".
COMPARES: Final[re.Pattern[str]] = re.compile(
    r"\b(?:compar(?:e|es|ed|ing|ison|isons)|contrast(?:s|ed)?"
    r"|differ(?:s|ent|ences)?|versus|vs\.?|between)\b",
    re.IGNORECASE,
)
# "All papers", "each of the two studies": no single document has to be chosen.
SEVERAL_DOCUMENTS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:all|each|every|both|these|those|other|several|multiple)\b"
    r"(?:\W+\w+){0,2}\W+(?:papers?|articles?|studies|documents?"
    r"|sources?|pdfs?)\b",
    re.IGNORECASE,
)

# The message is about papers. A BibTeX file is none.
PAPER_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:papers?|articles?|stud(?:y|ies)|publications?|preprints?|"
    r"manuscripts?)\b", re.IGNORECASE,
)
# It is about a bibliography.
BIBLIOGRAPHY_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:bibliograph(?:y|ies|ic)|bibtex|citation keys?|bib entries)\b",
    re.IGNORECASE,
)
# It looks something up there: "Which citation keys ...".
LOOKUP_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:bibliograph(?:y|ic)|bibtex)\s+(?:keys?|entries|entry|"
    r"database|files?|metadata)\b|\bcitation keys?\b|"
    r"\b(?:in|from)\s+(?:(?:the|a|my|our)\s+)?"
    r"(?:bibliography|bibtex)\b", re.IGNORECASE,
)
