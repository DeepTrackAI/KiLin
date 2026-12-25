"""Recognize in English what to check in a text, and what a text says.

Key Features
------------
- The part to check: lines, a paragraph, a section, the abstract.
- A request to rewrite a sentence that an earlier check listed.
- Headings, captions and front matter of a paper.
- Words that a suggestion may not change: negations, hedges and claims.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.tools.writing_check.languages.en import POSITION
>>> POSITION.search("Check the second paragraph.")["word"]
'second'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ABOUT_LENGTH", "ABSTRACT", "ABSTRACT_HEADING", "AFTER_THE", "ASKS_STYLE",
    "CAPTION", "CHECK_ANSWER", "CHECK_OF_FILE", "CHECK_OF_TEXT", "CLAIM_TERMS",
    "DETERMINER", "FRONT_MATTER", "FUNCTION_WORDS", "HEDGE", "JOINING", "LINE",
    "LINES", "LONG", "LONG_SENTENCE", "NAMED_SECTION", "NAMES_ABSTRACT",
    "NEGATION", "NOT_SECTIONS", "ORDINALS", "PDF_HEADING_NAMES", "PLACEHOLDER",
    "POSITION", "POSITION_SECTION", "REPEAT_ALLOWED", "REWRITE", "ROLE_WORDS",
    "SECTION_NUMBER", "SENTENCE_END", "SHOWN", "SKIPPED_WORDS", "THE",
    "WHOLE_DOCUMENT",
]


# What to check, and which part of the text.

# The last choice, if KíLín asks which section is meant.
WHOLE_DOCUMENT: Final[str] = "The whole document"
# Words that ask for a style check with level "auto".
ASKS_STYLE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:style|stylistic|wording|clarity|clearer|concis\w*|readab\w*|"
    r"flow|tone)\b",
    re.IGNORECASE,
)

# "Line 12", "lines 12 to 20".
LINES: Final[re.Pattern[str]] = re.compile(
    r"\blines?\s+(\d+)(?:\s*(?:-|–|—|to|through)\s*(\d+))?", re.IGNORECASE
)
# Which paragraph is meant. The last one is -1.
ORDINALS: Final[dict[str, int]] = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "last": -1, "final": -1,
}
# "The second paragraph", "the 3rd paragraph", "paragraph 4".
POSITION: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?P<word>first|second|third|fourth|fifth|sixth|seventh|eighth"
    r"|ninth|tenth|last|final)|(?P<count>\d+)(?:st|nd|rd|th))\s+paragraph"
    r"|\bparagraph\s+(?P<number>\d+)\b",
    re.IGNORECASE,
)
# What follows "of" or "in" after a paragraph position: a section.
POSITION_SECTION: Final[re.Pattern[str]] = re.compile(
    r"^\s+(?:of|in)\s+(?:the\s+)?(?P<name>.+?)(?:\s+section)?\s*"
    r"(?:[?.!,;]|$|\s+(?:of|in)\s+\S+\.\w+)",
    re.IGNORECASE,
)
# "Section 2.1", "Appendix B".
SECTION_NUMBER: Final[re.Pattern[str]] = re.compile(
    r"(?:\bsection|\bsec\.|§|\bappendix)\s*"
    r"(\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)\b", re.IGNORECASE
)
# "The section on statistics", "my methods section".
NAMED_SECTION: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"\bsection\s+(?:on|about|called|named|titled)\s+[\"“']?"
        r"(?P<name>[^\"”'?.!,;]+?)[\"”']?\s*(?:[?.!,;]|$|\s+(?:of|in)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:the|this|that|my|our)\s+(?P<name>[A-Za-z][\w\s-]{0,60}?)"
        r"\s+section\b",
        re.IGNORECASE,
    ),
)
# In front of the name of a section: "the grammar of the methods section".
DETERMINER: Final[re.Pattern[str]] = re.compile(
    r"\b(?:the|this|that|my|our)\s+", re.IGNORECASE)
# In front of the title of a section.
THE: Final[str] = "the"
# Up to four words after "the", which can be the title of a section.
AFTER_THE: Final[re.Pattern[str]] = re.compile(
    r"\bthe (?=((?:[a-z]+ ){0,3}[a-z]+))")
# Words after "the" that name what to check, not a section ("check the
# grammar of the draft").
NOT_SECTIONS: Final[frozenset[str]] = frozenset({
    "grammar", "style", "spelling", "text", "document", "paper", "article",
    "manuscript", "draft", "chapter", "thesis", "report", "proposal",
    "file", "writing", "language", "english", "whole", "entire", "full",
    "wording", "punctuation", "tense", "consistency",
})
# The message names the abstract.
NAMES_ABSTRACT: Final[re.Pattern[str]] = re.compile(r"\babstract\b", re.I)


# A rewrite of a sentence that an earlier check listed.

# Words asking for a rewrite, and a line number, in either order.
_REWRITE_WORDS: Final[str] = (
    r"\b(?:rephras\w*|rewrit\w*|reword\w*|split\w*|shorten\w*|simplif\w*|"
    r"phrasing|alternatives?|better\s+(?:version|wording))\b"
)
# The line that such a request names.
LINE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:extracted-text\s+)?line\s+(\d+)\b", re.I
)
# "Rephrase line 12", "Is there a better wording?".
REWRITE: Final[re.Pattern[str]] = re.compile(_REWRITE_WORDS, re.I)
# One finding line of a writing check's answer (``chat_answer``).
SHOWN: Final[re.Pattern[str]] = re.compile(
    r"^- (?:extracted-text )?line (?P<line>\d+) · "
    r"(?P<level>\w+): “(?P<original>.+?)”"
    r"(?: → “(?P<suggestion>.*?)”)? \((?P<reason>.*)\)(?: \[\d+\])?\s*$",
    re.MULTILINE,
)
# The beginning of the title of an answer. A later request finds the answer by
# it.
CHECK_ANSWER: Final[str] = "**Writing check of "
# The title of the answer about a text in the message.
CHECK_OF_TEXT: Final[str] = (
    f"{CHECK_ANSWER}text supplied in the question**")
# The same for a file.
CHECK_OF_FILE: Final[str] = f"{CHECK_ANSWER}{{name}}**"
# The question is about a long sentence: "Split the sentence in line 12".
ABOUT_LENGTH: Final[re.Pattern[str]] = re.compile(
    r"\b(?:split|long)\b", re.I)
# The reason that a check gives for a long sentence.
LONG_SENTENCE: Final[str] = "{count} words; consider splitting it."
# Such a reason in an answer.
LONG: Final[re.Pattern[str]] = re.compile(r"\d+ words; consider splitting")

# Words a rewrite may add: what joins split sentences, not new content.
JOINING: Final[frozenset[str]] = frozenset({
    "this", "these", "that", "those", "they", "them", "their", "which",
    "with", "while", "where", "whereas", "thus", "therefore", "also",
    "both", "each", "such", "here", "there", "then", "when", "into",
    "from", "than", "allows", "allowing", "enables", "enabling",
})


# The parts of a paper.

# The heading of an abstract, or its first word: "Abstract: ...".
ABSTRACT_HEADING: Final[re.Pattern[str]] = re.compile(
    r"^abstract\b[\s:.—–-]*", re.I
)
# What the layout of a PDF can put between the heading and the text.
FRONT_MATTER: Final[re.Pattern[str]] = re.compile(
    r"^(?:key\s?words|citation|editor|received|accepted|published"
    r"|copyright|data availability|funding|competing interests"
    r"|highlights|article info|doi)\b",
    re.I,
)

# The beginning of a caption: "Figure 2.", "Table S1 |".
CAPTION: Final[re.Pattern[str]] = re.compile(
    r"^(?:Supplementary\s+)?"
    r"(?:Fig(?:ure)?\.?|Table|Box|Scheme|Algorithm|Listing)"
    r"\s*[A-Z]?\d+[a-z]?\s*[.:|]"
)
# Usual headings, for a PDF without any structure.
PDF_HEADING_NAMES: Final[frozenset[str]] = frozenset({
    "abstract", "introduction", "background", "method", "methods",
    "materials and methods", "results", "results and discussion",
    "discussion", "conclusion", "conclusions", "acknowledgments",
    "acknowledgements", "references", "data availability",
    "code availability", "author contributions", "competing interests",
})


# What a text says, and what a suggestion may not change.

# Small words a definition's initials may skip ("rate of change (ROC)").
SKIPPED_WORDS: Final[frozenset[str]] = frozenset({
    "of", "and", "the", "for", "in", "to", "a", "an", "with", "on", "by",
})
# Repeated words that can be correct ("that that", "had had").
REPEAT_ALLOWED: Final[frozenset[str]] = frozenset({"that", "had", "is"})
# The end of a sentence, but not of an abbreviation.
SENTENCE_END: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?])(?<!\bet al\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bFig\.)"
    r"(?<!\bEq\.)(?<!\bRef\.)(?<!\bvs\.)\s+(?=[A-Z0-9\[(])"
)

# A suggestion may not add or drop one of these.
NEGATION: Final[re.Pattern[str]] = re.compile(
    r"\b(?:not|no|never|none|neither|nor|cannot|without)\b|n't\b",
    re.IGNORECASE,
)
# Something that is still to be written.
PLACEHOLDER: Final[re.Pattern[str]] = re.compile(
    r"\[cite\]|\[author\]|\[year\]|\(ref\)"
)
# Hedges and modal verbs: a suggestion may not add, drop or swap them.
HEDGE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:would|could|may|might|can|should|must|will|shall|virtually|"
    r"approximately|nearly|almost|roughly|likely|possibly|potentially|"
    r"probably|perhaps|presumably|apparently|largely|mostly|partly|"
    r"somewhat|relatively|typically|usually|often|generally)\b",
    re.IGNORECASE,
)
# Terms whose alteration is especially likely to change a scientific claim.
# This is a conservative safety screen, not a proof of semantic equivalence.
CLAIM_TERMS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:increas(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|"
    r"improv(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|"
    r"ris(?:e|es|ing|en)|rose|fall(?:s|ing|en)?|fell|"
    r"positiv(?:e|ely)|negativ(?:e|ely)|high(?:er|est)?|"
    r"low(?:er|est)?|great(?:er|est)?|less|least|more|most|fewer|"
    r"includ(?:e|es|ed|ing)|exclud(?:e|es|ed|ing)|"
    r"effective|ineffective|beneficial|harmful|safe|unsafe|"
    r"significant|insignificant|present|absent|"
    r"consistent|inconsistent|support(?:s|ed|ing)?|"
    r"refut(?:e|es|ed|ing)|confirm(?:s|ed|ing)?|"
    r"reject(?:s|ed|ing)?|attribut(?:e|es|ed|ing))\b",
    re.IGNORECASE,
)
# Words that a suggestion can change without moving the claim to something
# else.
FUNCTION_WORDS: Final[frozenset[str]] = frozenset({
    "a", "an", "the", "and", "or", "but", "of", "for", "to", "from",
    "in", "on", "at", "by", "with", "as", "is", "are", "was", "were",
    "be", "been", "being", "it", "its", "that", "this", "these", "those",
    "which", "who", "whom", "we", "they", "their", "our", "has", "have",
    "had", "do", "does", "did",
})

# What a section is for, by a word in its title.
ROLE_WORDS: Final[dict[str, str]] = {
    "abstract": "abstract", "introduction": "introduction",
    "background": "background", "method": "methods", "material": "methods",
    "result": "results", "discussion": "discussion",
    "conclusion": "conclusions",
}
# The title of the section with the abstract.
ABSTRACT: Final[str] = "abstract"
