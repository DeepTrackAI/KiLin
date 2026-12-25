"""Compare in English what a report and its documents say.

Key Features
------------
- Requests for a report, and the topics of a template.
- Negations: an action that a document says it did not do.
- Numbers with their units, written in different ways.
- Words that turn a statement around, and sentences about agreement.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.tools.project_summary.languages.en import PERCENT
>>> PERCENT.sub("%", "45 percent")
'45%'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ABBREVIATION", "ADVERB_END", "AGREEMENT", "AND_OR", "AND_OR_TO",
    "CITED_CLAUSE", "CLAUSE", "CLAUSES", "CONDITION_VERB", "COUNT", "COUNTS",
    "DANGLING", "EQUIVOCAL_NEGATION", "FOR_WORDS", "IGNORED_IN_TEMPLATES",
    "INFLECTIONS", "NEGATED_ACTION", "NO_ACTIONS", "NO_UNIT", "ONLY_SOME",
    "ORDINAL", "PERCENT", "PLAIN_WORDS", "REPORTING_STEMS",
    "RESTRICTED_NEGATIVE", "RESTRICTION", "SCALES", "SEVERAL_ACTIONS",
    "SHARED_SEPARATOR", "STUDY_LABEL", "TEMPERATURE", "TOPIC_IGNORED", "TURNS",
    "UNIT_IGNORED", "UNIT_NAME", "UNIT_WORDS", "WRITE_WORDS",
]


# What a message asks for.

# Words asking to write a report, in front of a template's name.
WRITE_WORDS: Final[str] = (
    r"\b(?:write|prepare|make|generate|create|produce|draft|fill(?:\s+in)?|"
    r"do|give\s+me|build)\b[^\n]{0,60}?"
)
# What stands behind it then.
FOR_WORDS: Final[str] = r"\s+(?:of|for|on|from|about|across)\b"


# The topics of a template.

# Words of a template's instructions that say nothing about a topic.
IGNORED_IN_TEMPLATES: Final[frozenset[str]] = frozenset({
    "this", "that", "with", "from", "their", "they", "what", "which",
    "when", "where", "each", "every", "document", "documents", "paper",
    "papers", "write", "name", "about", "into", "than", "them", "there",
    "these", "those", "have", "does", "only", "also", "more", "most",
})

# Matching a topic word near "not" is not evidence that the topic was
# negated. Only accept a simple, directly negated template action.
EQUIVOCAL_NEGATION: Final[re.Pattern[str]] = re.compile(
    r"\bnot\s+(?:only|just|merely|solely|exclusively|necessarily|"
    r"always|all|every|each|both|without|unlike|uncommon|"
    r"fail(?:ed)?|avoid(?:ed)?|forget|neglect)\b|"
    r"\bno\s+(?:less|more)\s+than\b",
    re.IGNORECASE,
)
# Restrictions on *how, when, or which* activity occurred do not establish
# absence of the activity itself ("not trained on labeled data").
RESTRICTED_NEGATIVE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:on|with|for|using|from|in|during|before|after|while|when|"
    r"if|unless|except|under|within|that|which|whose|as|by)\b",
    re.IGNORECASE,
)
# The action of a template's condition: "the document trains a model".
CONDITION_VERB: Final[re.Pattern[str]] = re.compile(
    r"\bdocuments?\s+([a-z]+)\b", re.IGNORECASE)
# These are no actions.
NO_ACTIONS: Final[frozenset[str]] = frozenset({
    "is", "are", "was", "were", "has", "have", "does",
})
# A condition with several actions.
SEVERAL_ACTIONS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:or|and|either|neither)\b|[,;]", re.IGNORECASE)
# That an action was not done: "the authors never trained", "no model was
# trained". ``{action}`` is any form of the verb, and ``{past}`` its past.
NEGATED_ACTION: Final[str] = (
    r"\b(?:(?:did|do|does|have|has|had)\s+not|"
    r"(?:didn|don|doesn|haven|hasn|hadn)['’]?t)"
    r"\s+{action}\b|"
    r"\b(?:we|the study|the authors|the researchers|the team)"
    r"\s+never\s+{action}\b|"
    r"\b{action}\s+no\s+|"
    r"\bno\s+(?:[\w-]+\s+){1,8}"
    r"(?:was|were)\s+{past}\b"
)
# Between the clauses of a quote.
CLAUSES: Final[re.Pattern[str]] = re.compile(
    r"[,;.!?]|\b(?:and|but|however|although|whereas|though)\b",
    re.IGNORECASE)
# Behind the action: only a part of what could be meant.
ONLY_SOME: Final[re.Pattern[str]] = re.compile(
    r"(?:the|this|that|these|those|all|every|each|both|"
    r"some|several|many|most|one|only)\b", re.IGNORECASE)
# Words that do not tell what a condition is about.
TOPIC_IGNORED: Final[frozenset[str]] = frozenset({
    "this", "that", "with", "from", "into", "when", "where",
    "document", "documents", "does", "have", "used", "uses",
})


# Facts: words, numbers with units, and what turns a statement around.

# What a stem can have after a shorter word: "aims", "aimed" and "aiming" for
# "aim", "sizes" for "size", but not "maintenance" for "main".
INFLECTIONS: Final[frozenset[str]] = frozenset({
    "s", "es", "e", "ed", "i", "in",
})
# Words that do not tell what a statement is about.
PLAIN_WORDS: Final[frozenset[str]] = frozenset({
    "about", "across", "also", "along", "among", "based", "both", "each",
    "from", "have", "into", "more", "most", "other", "such", "than",
    "that", "their", "them", "these", "they", "this", "those", "through",
    "using", "used", "when", "where", "which", "while", "with", "within",
    "document", "documents", "paper", "papers", "study", "studies",
    "focus", "focuses", "main", "different", "differences", "several",
})
# Words behind a number that are no unit.
UNIT_IGNORED: Final[frozenset[str]] = frozenset({
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into",
    "is", "of", "on", "or", "the", "to", "was", "were", "with",
})
# In a summary, these words after a number are no unit either.
NO_UNIT: Final[frozenset[str]] = UNIT_IGNORED | PLAIN_WORDS | {
    "after", "are", "before", "between", "but", "compared", "during", "had",
    "has", "per", "respectively", "then", "under", "versus", "vs", "without",
}
# In front of the last value of a list, and between two of them.
AND_OR: Final[str] = r"and|or"
# The same between two of them.
AND_OR_TO: Final[str] = r"and|or|to"
# After a number, these change it like a unit does.
SCALES: Final[frozenset[str]] = frozenset({
    "hundred", "thousand", "million", "billion", "trillion",
})
# Numbers in words, but not in "two-dimensional".
COUNTS: Final[dict[str, str]] = {
    word: str(number) for number, word in enumerate(
        "two three four five six seven eight nine ten eleven twelve".split(), 2
    )
}
# One of these numbers.
COUNT: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{'|'.join(COUNTS)})\b(?!-)", re.IGNORECASE
)
# "45 percent".
PERCENT: Final[re.Pattern[str]] = re.compile(
    r"(?<=\d)\s*(?:percent|per cent)\b", re.IGNORECASE
)
# "The 2nd sample".
ORDINAL: Final[re.Pattern[str]] = re.compile(
    r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE
)
# The text of PDFs has "29oC" for 29 degrees Celsius, and often "785nm".
TEMPERATURE: Final[re.Pattern[str]] = re.compile(
    r"(?<=\d)\s*(?:(?:[\u00b0\u25e6]\s*|o)([CF])"
    r"|degrees?\s+([CcFf])(?:elsius|ahrenheit)?)\b"
)
# Units by name. The first letters of prefix and name give the symbol.
UNIT_NAME: Final[re.Pattern[str]] = re.compile(
    r"(nano|micro|milli|centi|kilo)?"
    r"(met(?:er|re)|sec(?:ond)?|min(?:ute)?|hour|day|week|month|year|gram|"
    r"lit(?:er|re)|watt|volt|ampere|joule|hertz)s?", re.IGNORECASE
)
# The symbol of a unit, by the first three letters of its name, and of its
# prefix.
UNIT_WORDS: Final[dict[str, str]] = {
    "nano": "n", "micro": "\u03bc", "milli": "m", "centi": "c", "kilo": "k",
    "met": "m", "sec": "s", "min": "min", "hou": "h", "day": "d",
    "wee": "wk", "mon": "mo", "yea": "yr", "gra": "g", "lit": "L",
    "wat": "W", "vol": "V", "amp": "A", "jou": "J", "her": "Hz",
}
# Between two clauses of a sentence.
CLAUSE: Final[re.Pattern[str]] = re.compile(
    r"[,;:()]\s|\s(?:and|but|demonstrating|highlighting|indicating|showing|"
    r"suggesting|that|thereby|thus|which|while|whereas)\s", re.IGNORECASE
)
# Words that can turn a statement around, by group. "No." is an abbreviation.
TURNS: Final[str] = (
    r"\b(?:(?P<no>no(?!\.)|not|\w+n['\u2019]t|never|neither|nor|none|"
    r"cannot|without|lack(?:s|ed|ing)?|absen(?:t|ce))"
    r"|(?P<up>increas\w*|higher|greater|larger|rise|rising|elevat\w*)"
    r"|(?P<down>decreas\w*|reduc\w*|lower\w*|smaller|fewer|declin\w*)"
    r"|(?P<for>support\w*|confirm\w*|agree\w*|consistent)"
    r"|(?P<against>contradict\w*|refut\w*|disagree\w*|inconsistent|reject\w*)"
    r")\b"
)
# The end of an adverb: "not separately estimated".
ADVERB_END: Final[str] = "ly"
# The end of a sentence that restricts what stands before it.
RESTRICTION: Final[re.Pattern[str]] = re.compile(
    r"\b(?:although|but|cannot|despite|except|however|if|never|no|nor|not|"
    r"only|though|unless|until|when|where|whereas|while|without|yet)\b|n't",
    re.IGNORECASE,
)


# The sentences of a report.

# Where the clause a citation supports starts, inside its phrase.
CITED_CLAUSE: Final[re.Pattern[str]] = re.compile(
    r"[,;:(—–]|\s-\s|\b(?:such\s+as|including|like|e\.g\.)\s",
    re.IGNORECASE,
)
# Sentences saying documents agree or disagree, which need two documents
# in each citation.
AGREEMENT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:agree\w*|disagree\w*|concur\w*|consensus|conflict\w*|"
    r"contradict\w*)\b",
    re.IGNORECASE,
)
# Words a cut headline must not end with.
DANGLING: Final[re.Pattern[str]] = re.compile(
    r"\s+(?:and|or|of|in|on|for|with|to|the|a|an|by|from|through|via|"
    r"as|at)\s*$",
    re.IGNORECASE,
)
# Periods in common scientific abbreviations are not sentence boundaries.
ABBREVIATION: Final[re.Pattern[str]] = re.compile(
    r"\b(?:e\.g|i\.e|et\s+al|vs|fig|dr|prof|etc)\.",
    re.IGNORECASE,
)
# A grouped citation can attribute distinct list items to distinct papers.
# Commas inside numerical literals are not list boundaries.
SHARED_SEPARATOR: Final[re.Pattern[str]] = re.compile(
    r",\s+(?:(?:and|but|while|whereas)\s+)?"
    r"|\s+(?:and|but|while|whereas)\s+",
    re.IGNORECASE,
)
# Reporting verbs do not describe the scientific content of a claim.
# Predicate words such as "cure" and "guarantee" are deliberately kept.
REPORTING_STEMS: Final[frozenset[str]] = frozenset({
    "cover", "descr", "discu", "demon", "exami", "highl", "indic",
    "liste", "prese", "repor", "show", "summa",
})
# Short labels are lost during word stemming, but distinguish studies
# with different measurements in a shared citation ("Study A" vs "B").
STUDY_LABEL: Final[re.Pattern[str]] = re.compile(
    r"\b(?i:Study|Paper|Source|Trial|Experiment|Cohort|Dataset|Group)"
    r"\s+[A-Z]\b"
)
