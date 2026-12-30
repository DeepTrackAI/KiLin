"""Recognize in English what a request does with the documents it names.

A request can name a document without asking for what is in it: "Which papers
cite A?" is answered by the others, "all papers except A" leaves it out, and
"Which function writes report.pdf?" is about a file that need not be there.

Key Features
------------
- Documents that a request leaves out.
- Documents that others cite or use, or that are still to be written.
- Requests that need more than the documents they name, also if a document is
  only a model for the form.
- Files that a request asks to read, and files that it only talks about.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them. In
the patterns, ``THE_DOCUMENT`` stands for each document, whatever its name is.
Whether a request needs others is asked for each of its steps, everything else
for each sentence.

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
    "ASKS", "BESIDE", "BOTH", "FORM", "HANDLES_FILES", "IT", "LEFT_OUT",
    "MAKES", "NEW", "NEXT_STEP", "ONLY_NAMED", "OTHERS", "OURS", "PART",
    "PLACE", "QUOTATION", "QUOTED", "READS", "RELATES", "SAYS", "SENTENCE",
    "SEVERAL", "TEXT_FOLLOWS", "THE_DOCUMENT", "TOLD", "USED_BY",
]

_I: Final[re.RegexFlag] = re.IGNORECASE

THE_DOCUMENT: Final[str] = "\0"
# A dot inside a name does not end a sentence.
SENTENCE: Final[re.Pattern[str]] = re.compile(
    r"(?:[^.?!\n]|[.?!](?=\S))+[.?!\n]*")

_DOCUMENT: Final[str] = (
    r"(?:application|article|candidate|chapter|document|draft|file|manuscript"
    r"|module|note|notebook|paper|proposal|report|review|script|source|study"
    r"|test|thesis|tutorial)"
)
_DOCUMENTS: Final[str] = (
    r"(?:(?:application|article|candidate|chapter|document|draft|file"
    r"|manuscript|minute|module|note|notebook|paper|proposal|report|review"
    r"|script|source|test|tutorial)s|studies|theses)"
)
_PAPERS: Final[str] = (
    r"(?:(?:application|article|paper|proposal|publication|source)s|studies)")
# What can stand in front of a name: "the paper by", "our draft", a quote.
_THE: Final[str] = (
    rf"(?:(?:the|this|that|my|our)\s+)?(?:(?:[\w-]+\s+)?{_DOCUMENT}\s+"
    r"(?:(?:by|called|from|named|of)\s+)?)?[\"'`(\u201c\u00ab]*"
)
# One or more documents: "A, B and C".
_THESE: Final[str] = rf"{_THE}\0(?:(?:,\s+|,?\s+(?:and|or)\s+){_THE}\0)*"

# "All papers except A and B", "Do not cite A", "without opening A".
LEFT_OUT: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:except(?:ing|\s+for)?|excluding|besides|(?:other|rather)\s+than"
    r"|(?:apart|aside)\s+from|instead\s+of|ignor(?:e|ing)|leav(?:e|ing)\s+out"
    r"|nothing\s+to\s+do\s+with|omit(?:ting)?|skip(?:ping)?"
    r"|without(?:\s+(?:citing|discussing|looking\s+(?:at|in(?:to)?)"
    r"|mentioning|opening|reading|using))?)|(?:\b(?:never|not)|n't)(?:\s+"
    r"(?:cite|consider|discuss|include|look\s+(?:at|in(?:to)?)|mention|open"
    rf"|quote|read|refer\s+to|use))?)\s+{_THESE}", _I)

# A question, or a request to look for something.
_ASK: Final[str] = (
    r"(?:are|can|check|collect|could|count|did|do|does|find|give|has|have|how"
    r"|identify|in\s+(?:what|which)|is|list|look|name|search|see|should|show"
    r"|tell|was|were|what|when|where|which|who|why)"
)
ASKS: Final[re.Pattern[str]] = re.compile(
    r"^\W*(?:(?:and|but|now|ok|okay|please|so|thanks|then)\W+)*"
    rf"{_ASK}\b|\?\s*$", _I)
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

# Between the steps of a request: "Read A" and "list the functions", "A" and
# "which functions are slow?". "Based on A, improve our text" is one step.
_VERBS: Final[str] = (
    r"(?:add|analy[sz]e|assess|cite|compare|continue|contrast|convert|correct"
    r"|create|critique|describe|discuss|draft|edit|evaluate|expand|explain"
    r"|extend|extract|fix|improve|interpret|make|open|outline|polish"
    r"|proofread|quote|read|review|revise|rewrite|say|shorten|simplify"
    r"|suggest|summari[sz]e|translate|turn|use|write)"
)
NEXT_STEP: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.?!])\s+|\s*\n\s*|[:;]\s+|\s+[-\u2013\u2014]\s+"
    rf"|,?\s+(?:and|but|or|then)\s+(?:(?:also|then)\s+)*(?=(?:{_ASK}|{_VERBS})"
    rf"\b)|,\s+(?=(?:{_ASK}|compare|contrast)\b)", _I)
# A step that only names the document: "Read A", "In A", "A".
ONLY_NAMED: Final[re.Pattern[str]] = re.compile(
    r"^\W*(?:(?:just|now|only|please|then)\s+)*(?:(?:(?:according|refer)\s+to"
    r"|based\s+on|check|consult|from|in|inside|look\s+(?:at|in(?:to)?)|open"
    r"|read|see|take|use|using|with)\s+)?(?:only\s+)?"
    rf"{_THESE}(?:\s+(?:alone|only))?\W*$", _I)
# In a later step than its name, a document can be "it" or "the paper", but not
# "the paper by B".
IT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:its?|itself|(?:this|that|the(?:\s+same)?)\s+(?:article|document"
    r"|manuscript|paper|pdf|publication|study|work)"
    r"(?!\s+(?:about|by|from|in|of|on|that|which|with)\b))\b", _I)

# Words for other documents than the named one. Which steps they count in:
# ``OTHERS`` and ``BOTH`` in every one; ``BESIDE`` and ``SEVERAL`` in the one
# that names the document and in front of it, since behind "Read A" they are
# its own; ``OURS`` there, and behind a question about the document.
# None of them counts if it is in the named one: "our results in A", "the
# papers cited in A", "the functions that A calls".
_NOT_IN_IT: Final[str] = (
    r"\b(?!\s+(?:(?:\w+\s+)?(?:according\s+to|by|from|in|of)\s+"
    rf"|(?:that|which)\s+)?{_THE}\0)")
_OTHER: Final[str] = (
    r"(?:additional|another|earlier|further|later|newer|other|previous|recent"
    r"|related|remaining|similar)"
)
# "Our results". "A summary for my thesis" only tells what it is for.
_OWN: Final[str] = (
    r"(?:(?:my|our)\s+(?:[\w-]+\s+)?(?:abstract|analysis|approach"
    r"|assumptions?|claims?|code|conclusions?|data|dataset|discussion"
    r"|estimates?|experiments?|files|findings|hypothes[ei]s|introduction"
    r"|measurements?|methods?|model|numbers|observations?|parameters"
    r"|predictions?|protocol|results?|samples?|section|settings|setup"
    r"|simulations?|text|theory|values)"
    r"|(?<!\bfor\s)(?:my|our)\s+(?:[\w-]+\s+)?(?:article|chapter|draft"
    r"|manuscript|notes|paper|proposal|report|review|study|thesis|work))"
)
# "Somewhere else", "in the project", "after A".
_ELSEWHERE: Final[str] = (
    r"(?:(?:anywhere|elsewhere|everywhere|others|somewhere\s+else|who\s+else"
    r"|(?:across|in|of|within)\s+(?:my|our|the|this)\s+(?:code\s?base|project"
    r"|repo(?:sitory)?))\b"
    rf"|(?:after|before|beyond|outside(?:\s+of)?)\s+{_THE}\0)"
)
# "The later notes", "the literature", "find papers", "do the papers".
_OTHER_DOCUMENTS: Final[str] = (
    rf"(?:{_OTHER}\s+(?:(?!\d)[\w-]+\s+)?"
    rf"(?:{_DOCUMENTS}|{_DOCUMENT}|literature)"
    r"|(?:my|our|the|this)\s+(?:code\s?base|literature|project"
    r"|repo(?:sitory)?)|(?:find|look\s+for|recommend|search\s+for|suggest)"
    r"\s+(?:me\s+)?(?:(?!(?:all|the)\b)[\w-]+\s+){0,2}"
    rf"(?:{_PAPERS}|literature)"
    rf"|(?:did|do)\s+(?:(?:all|the|these|those)\s+)*{_PAPERS})"
)
# "Which papers support", "who disagrees", "do our results agree".
_SAY_OR_DO: Final[str] = (
    rf"(?:{_PAPERS}\s+(?:also\s+)?(?:agree|build|challenge|cite|confirm"
    r"|contradict|cover|criticize|describe|disagree|discuss|extend|find"
    r"|follow|have|measure|mention|refute|report|reproduce|share|show|support"
    r"|use)|who\s+(?:also\s+)?(?:agrees|challenges|confirms|contradicts"
    r"|criticizes|disagrees|refutes|reproduces|supports)"
    rf"|{_OWN}\s+(?:also\s+)?(?:agree|differ|disagree|fit|match))"
)
# "Should I cite", "papers should be cited", "find evidence for".
_NEEDED: Final[str] = (
    r"(?:should\s+(?:i|we)\s+(?:also\s+)?(?:add|cite|include|mention|read|use)"
    rf"|{_PAPERS}\s+(?:could|should)\s+be"
    r"|(?:find|is\s+there|look\s+for|need|recommend|search\s+for|suggest)\s+"
    r"(?:(?:an?|any|good|more|some)\s+)*(?:evidence|references?|sources?"
    r"|support)\s+(?:for|supporting))"
)
# All of these, and "compare it with ours".
OTHERS: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_ELSEWHERE}|{_OTHER_DOCUMENTS}{_NOT_IN_IT}"
    rf"|(?:{_SAY_OR_DO}|{_NEEDED}|(?:compar|contrast|differ)\w*\b.*"
    rf"\b(?:against|from|to|with)\s+(?:mine|ours|{_OWN}))\b)", _I)
# "Do our results agree with A?", "What does A report, and what did the
# original experiment show?".
OURS: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_OWN}|mine|ours"
    r"|(?:that|what)\s+(?:else\s+)?(?:(?:did|do|have)\s+)?(?:i|we)\s+"
    r"(?:claim|did|do|find|found|have|know|measured?|report|say|think|used?"
    r"|write|wrote)"
    rf"|(?:did|have)\s+(?:i|we)\b(?!.*\b(?:according\s+to|in)\s+{_THE}\0)"
    r"|(?:earlier|follow-?up|later|original|other|previous|recent|similar)\s+"
    r"(?:[\w-]+\s+){0,2}(?:experiments?|measurements?|observations?|trials?)"
    rf"|{_OTHER}\s+(?:[\w-]+\s+)?work){_NOT_IN_IT}", _I)
# "Do the papers agree with A?", "Check A against the data".
BESIDE: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:(?:all|the)\s+(?:[\w-]+\s+)?{_PAPERS}|(?:the|this)\s+code"
    r"|(?:(?:check|test|validate|verify)\b.*\bagainst|cross-?check\b.*"
    r"\bwith|(?:agree|compatible|conflict|consistent|match)\w*(?:\s+with)?)"
    r"\s+(?:(?:that|those|the\s+[\w-]+)\s+(?:from|in|of)\s+)?the\s+"
    r"(?!(?:abstract|appendix|caption|conclusions?|discussion|figures?"
    r"|introduction|main|numbers|results?|summary|tables?|text|title)\b)"
    rf"[\w-]+){_NOT_IN_IT}", _I)
# "Which papers are newer than A?", "Is there a file like A?".
SEVERAL: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:any|(?:are|is)\s+there|each|every|find|list|(?:look|search)"
    r"\s+for|show(?:\s+me)?|the\s+(?:only|(?:least|most)\s+[\w-]+|\w+est)"
    r"|what|which)\s+(?:(?:an?|more|of|the)\s+)*(?:[\w-]+\s+)?"
    rf"(?:{_DOCUMENTS}|{_DOCUMENT}|class(?:es)?|functions?)|the\s+rest"
    rf"|{_OTHER}\s+(?:[\w-]+\s+)?(?:evidence|findings|results))\b", _I)
# "Cite both files", if the request names only one.
BOTH: Final[re.Pattern[str]] = re.compile(
    r"\bboth\s+(?:of\s+(?:the|these|those)\s+)?(?:[\w-]+\s+)?(?:article"
    r"|document|draft|file|manuscript|note|notebook|paper|report|script"
    rf"|source)s{_NOT_IN_IT}", _I)

# The document is only a model for the form: "Write a test like those in A", "a
# table in the style of A", "a report with the same headings as A", "Use A as a
# template". What the new text is about is in others then, if the request makes
# something: "Is there a mistake in the layout of A?" is about A.
MAKES: Final[re.Pattern[str]] = re.compile(
    r"\b(?:add|compile|compose|create|describe|design|draft|explain|follow"
    r"|formulate|generate|give|imitate|make|need|phrase|prepare|produce|put"
    r"|say|sketch|summari[sz]e|take|turn|use|want|write)\b", _I)
_IN_THE_FORM: Final[str] = (
    r"(?:based\s+on|borrowing|copying|follow(?:ing)?|in|keep(?:ing)?\s+to"
    r"|reusing|using|with)\s+(?:the\s+)?(?:[\w-]+\s+){0,3}?"
    r"(?:columns|design|form|format|headings|layout|length|look|manner"
    r"|sections|spirit|structure|style|tone|voice|wording)\s+"
    r"(?:as|from|in|of)"
)
_LIKE: Final[str] = (
    rf"(?:{_IN_THE_FORM}|along\s+the\s+lines\s+of|as\s+in|as\s+\w+\s+as"
    r"|(?:imitat|match|mirror|resembl)(?:e|es|ing)?|inspired\s+by"
    r"|like(?:\s+in)?|(?:model+ed|patterned)\s+(?:after|on)"
    r"|same\b[^.?!\n\0]{0,80}?\s+as(?:\s+in)?"
    r"|(?:analogous|comparable|identical|similar)\b[^.?!\n\0]{0,80}?\s+to)"
)
_AN_EXAMPLE: Final[str] = (
    r"(?:(?:an?|our|the|your)\s+)?(?:\w+\s+)?"
    r"(?:example|guide|inspiration|model|pattern|template)\b"
)
FORM: Final[re.Pattern[str]] = re.compile(
    rf"\b{_LIKE}\s+(?:(?:[^\s\0]+\s+){{1,3}}(?:from|in|of)\s+)?{_THESE}"
    rf"|{_THESE}\s+(?:as|is)\s+{_AN_EXAMPLE}"
    rf"|\bin\s+{_THE}\0(?:'s|\u2019s)?\s+(?:style|tone|voice)\b", _I)

# The named document tells it: "What does A say about our results?", "In A,
# what are our results?". But "What does A do in the project?" needs others.
_TOLD: Final[str] = (
    rf"\b(?:can|could|did|do|does|will|would)\s+{_THESE}(?!\s*(?:,|and\b))"
    rf"|\b(?:has|have)\s+(?!that\b){_THE}\0(?!\s+(?:\w+\s+)?been\b)"
    rf"|\bas\s+(?:\w+\s+){{0,2}}(?:by|in)\s+{_THE}\0|\bonly\s+{_THE}\0"
    rf"|^\W*(?:according\s+to|from|in|inside|within)\s+{_THESE}\s*,"
)
TOLD: Final[re.Pattern[str]] = re.compile(
    rf"^(?!.*\b{_ELSEWHERE}).*(?:{_TOLD})", _I)
# Against ``SEVERAL``, also "Which papers are cited in A?" and "Which papers
# A cites ...".
PLACE: Final[re.Pattern[str]] = re.compile(
    rf"{_TOLD}|\b(?:according\s+to|based\s+on|by|from|in|inside|of|within)"
    rf"\s+{_THE}\0|\(\s*{_THE}\0\s*\)"
    rf"|\b(?:{_DOCUMENTS}|{_DOCUMENT}|class(?:es)?|functions?)\s+"
    rf"(?:(?:that|which)\s+)?{_THESE}\s+(?!(?:and|are|as|at|for|has|have|in"
    r"|is|on|or|to|was|were|with)\b)[a-z]", _I)
# Behind a noun: it is a part of the named document, as in "the table in A",
# "the settings of the camera in A" or "the minutes that A mentions" (group
# ``document``), or only a sign, as in "the letter B".
PART: Final[re.Pattern[str]] = re.compile(
    r"(?P<document>(?:(?:\s+(?:about|between|for|of|on|with)"
    r"\s+(?:(?:an?|the|two)\s+)?[\w-]+)?(?:\s+according\s+to"
    r"|\s+(?:(?!(?:and|as|or|than)\b)\w+\s+)?(?:by|from|in|of))"
    r"|\s+(?:that|which))?\s+(?:the\s+)?\0)|\s+(?:[b-z]|\d+)\b", _I)
# The named document only tells of something: "Does A mention the letter?", but
# not "Does A follow the protocol?", for which the protocol is needed too.
SAYS: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:can|could|did|do|does|will|would)\s+{_THESE}\s+(?:(?:also|not"
    r"|\w+ly)\s+)*(?:call|claim|conclude|contain|define|describe|discuss"
    r"|give|list|mean|mention|name|recommend|report|say|show|state|suggest"
    rf"|tell|write)\b|\bonly\s+{_THE}\0"
    rf"|^\W*(?:according\s+to|from|in|inside|within)\s+{_THESE}\s*,", _I)
# So does "Does A agree with our results?". The code takes this word away:
# "A agree with our results" is not told by A.
RELATES: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:can|could|did|do|does|will|would)\s+(?={_THESE}\s+"
    r"(?:(?:also|not|still|\w+ly)\s+)*(?:add|agree|apply|challenge|change"
    r"|confirm|conflict|contradict|disagree|explain|fit|forget|help|imply"
    r"|improve|leave\s+out|match|mean|miss|omit|reflect|refute|relate"
    r"|reproduce|resemble|support|test|.*\b(?:same|similar)\b.*\sas)\b"
    r"(?!\s*(?:to|with)?\s*(?:[?.!,;]|$)))", _I)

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
QUOTATION: Final[re.Pattern[str]] = re.compile(
    r"[\"\u201c\u00ab][^\"\u201d\u00bb]*[\"\u201d\u00bb]")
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
