"""Recognize in English what a request does with the documents it names.

A request can name a document without asking for what is in it: "Which papers
cite A?" is answered by the others, "all papers except A" leaves it out, and
"Which function writes report.pdf?" is about a file that need not be there.

Key Features
------------
- Documents that a request leaves out.
- Documents that others cite or use, or that are still to be written.
- Files that a request asks to read, and files that it only talks about.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them. In
the patterns, ``THE_DOCUMENT`` stands for each document, whatever its name is.
They are tried on one sentence at a time.

Examples
--------
>>> from kilin.languages.en.document_use import LEFT_OUT, THE_DOCUMENT
>>> LEFT_OUT.search(f"Summarize all papers except {THE_DOCUMENT}") is not None
True

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ASKS", "HANDLES_FILES", "LEFT_OUT", "NEW", "QUOTED", "READS", "SENTENCE",
    "TEXT_FOLLOWS", "THE_DOCUMENT", "USED_BY",
]

_I: Final[re.RegexFlag] = re.IGNORECASE

THE_DOCUMENT: Final[str] = "\0"
# A dot inside a name does not end a sentence.
SENTENCE: Final[re.Pattern[str]] = re.compile(
    r"(?:[^.?!\n]|[.?!](?=\S))+[.?!\n]*")

_DOCUMENT: Final[str] = (
    r"(?:application|article|candidate|chapter|document|draft|file|manuscript"
    r"|module|notebook|paper|proposal|report|review|script|source|study|test"
    r"|thesis|tutorial)"
)
_DOCUMENTS: Final[str] = (
    r"(?:(?:application|article|candidate|chapter|document|draft|file"
    r"|manuscript|module|notebook|paper|proposal|report|review|script|source"
    r"|test|tutorial)s|studies|theses)"
)
# What can stand in front of a name: "the paper by", "our draft", a quote.
_THE: Final[str] = (
    rf"(?:(?:the|this|that|my|our)\s+)?(?:(?:[\w-]+\s+)?{_DOCUMENT}\s+"
    r"(?:(?:by|called|from|named|of)\s+)?)?[\"'`(\u201c\u00ab]*"
)
# One or more documents: "A, B and C".
_THESE: Final[str] = rf"{_THE}\0(?:(?:,\s+|,?\s+(?:and|or)\s+){_THE}\0)*"

# "All papers except A and B", "Do not cite A".
LEFT_OUT: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:except(?:ing|\s+for)?|excluding|besides|(?:other|rather)\s+than"
    r"|(?:apart|aside)\s+from|instead\s+of|ignor(?:e|ing)|leav(?:e|ing)\s+out"
    r"|omit(?:ting)?|skip(?:ping)?|without(?:\s+(?:citing|discussing"
    r"|mentioning|reading|using))?)|(?:\b(?:never|not)|n't)(?:\s+(?:cite"
    rf"|consider|discuss|include|mention|quote|read|refer\s+to|use))?)"
    rf"\s+{_THESE}", _I)

# A question, or a request to look for something.
ASKS: Final[re.Pattern[str]] = re.compile(
    r"^\W*(?:(?:and|but|now|ok|okay|please|so|thanks|then)\W+)*(?:are|can"
    r"|check|collect|could|count|did|do|does|find|give|has|have|how|identify"
    r"|in\s+(?:what|which)|is|list|look|name|search|see|should|show|tell|was"
    r"|were|what|when|where|which|who|why)\b|\?\s*$", _I)
# In such a question, those who cite or use a document: "Which papers cite
# A?", "Where is A used?". "Can you discuss A?" asks for A itself.
USED_BY: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:\b(?!(?:above|also|and|just|let'?s|me|now|or|please|the|then|to"
    r"|us|you|\w+ly)\b)[\w'-]+|(?<=\0))\s+(?:call|change|cited?|delete"
    r"|depend\s+on|discuss(?:ed)?|import|mention(?:ed)?|move|need|quoted?"
    r"|refer(?:red)?\s+to|remove|rename|replace|run|(?:said|say)\s+about|use)"
    r"|\b(?:calls|cites|depends\s+on|discusses|imports|mentions|needs|quotes"
    r"|refers\s+to|runs|says\s+about|uses|mentions?\s+of"
    r"|(?:citation|mention|reference)s?\s+to"
    rf"|{_DOCUMENTS}\s+(?:calling|citing|discussing|importing|mentioning"
    rf"|quoting|referring\s+to|using)))\s+{_THESE}"
    rf"|(?:\b(?:are|is|was|were)\s+{_THESE}"
    rf"|\b(?:has|have)\s+{_THESE}\s+(?:\w+\s+)?been"
    r"|(?<!\bfrom )(?<!\bin )(?<!\bof )\0\s+(?:are|gets?|is|was|were"
    r"|(?:has|have)\s+(?:\w+\s+)?been))\s+(?:(?:also|already|even|ever|not"
    r"|often|still|\w+ly)\s+)*(?:called|cited|covered|discussed|imported"
    r"|loaded|mentioned|needed|quoted|read|referred\s+to|run|tested|used)\b",
    _I)
# One that is still to be written: "Write a README.md".
NEW: Final[re.Pattern[str]] = re.compile(
    r"\b(?:add|compose|create|draft|generate|make|need|prepare|write)\s+"
    r"(?:me\s+)?(?:an?|another)\s+(?:[\w-]+\s+)?\0", _I)

# A request to read a file: "Summarize A", "What does A say?", "the abstract
# of A".
READS: Final[re.Pattern[str]] = re.compile(
    r"(?:^\W*(?:(?:also|and|(?:can|could)\s+you|first|i\s+want\s+you\s+to"
    r"|just|next|now|please|then)\W+)*|[,;:]\s+|\b(?:and|please|then)\s+)"
    r"(?:analy[sz]e|assess|check|cite|compare|continue|contrast|correct"
    r"|critique|describe|discuss|edit|evaluate|expand|explain|extend|extract"
    r"|find|fix|improve|interpret|open|outline|polish|proofread|quote|read"
    r"|review|revise|rewrite|shorten|show|simplify|suggest|summari[sz]e"
    r"|translate|use)\b.*\0"
    r"|\b(?:about|according\s+to|against|based\s+on|between|by|did|do|does"
    r"|for|from|has|in|inside|is|of|same\b.*\sas|to|using(?:\s+only)?|was"
    rf"|what|with|within|wrote)\s+{_THESE}|\0(?:'s|\u2019s)\b"
    r"|^\W*\0\s*(?:[,:?]|\W*$)", _I)
# Unless it is in a quotation, of more than a name.
QUOTED: Final[re.Pattern[str]] = re.compile(
    r"[\"\u201c\u00ab](?:(?:[^\"\u201d\u00bb\s]+\s+){3}[^\"\u201d\u00bb]*\0"
    r"|[^\"\u201d\u00bb]*\0[^\"\u201d\u00bb]*\s\w)")
# Or behind this: "Improve this sentence: ...", but not "Read this: A".
TEXT_FOLLOWS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:following|these|this)\b[^:\n]*(?::\s+|\n\s*)"
    rf"(?!\s|{_THE}\0|[\"\u201c\u00ab][^\"\u201d\u00bb]*\0[\"\u201d\u00bb])",
    _I)
# Or the request is about files: "What does the program write to A?", "Is A
# written?", "FileNotFoundError: A".
HANDLES_FILES: Final[re.Pattern[str]] = re.compile(
    rf"^(?!.*\b(?:according\s+to|based\s+on)\s+{_THE}\0).*?(?:"
    r"\b(?:(?:a|another|my|new|our|the|this|which)\s+(?:[\w-]+\s+)?(?:command"
    r"|function|program|script|test)|(?:append|convert|creat|delet|export"
    r"|generat|load|merg|pars|produc|renam|sav)(?:e|ed|es|ing|s)?"
    r"|can't|cannot|exist(?:ed|s)?|format|(?:in|out)put|large|open(?:ed|ing|s)"
    r"|put|reads|writes|writing|written(?!\s+(?:by|in)\b)|\w+error)\b"
    r"|\berrors?:|\w\("
    r"|\b(?:add|change|copy|move|write)\b.*(?<!\banswer)(?<!\brebuttal)"
    r"(?<!\breply)(?<!\bresponse)\sto\s+\0)", _I)
