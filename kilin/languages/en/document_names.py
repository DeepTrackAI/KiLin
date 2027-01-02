"""Recognize in English how a message names a document.

Key Features
------------
- Descriptions: "the 2017 paper", "the earlier framework".
- Names of authors with a noun: "Smith's paper".
- A study by who made it or by its year: "the study by Smith".
- Names of linked files, such as a supplement.
- Words for the kind of a document: "the letter", "the two studies".

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.document_names import DESCRIPTION
>>> DESCRIPTION.search("What does the 2017 paper show?")["words"]
'2017 '

"""

from __future__ import annotations

import re
from typing import Final

from .number_words import UP_TO_TWENTY

__all__ = [
    "AFTER_NAME", "AND_OTHERS", "AS_WRITTEN", "BY_KIND", "CALLED",
    "CODE_MARKERS",
    "CODE_NOUNS", "DESCRIPTION", "DOCUMENT_MARKERS", "DOCUMENT_NOUNS",
    "DOCUMENT_PHRASE", "DOCUMENT_WORDS", "IGNORED",
    "INDEFINITE", "JOINING", "LINKED_CONTENT_WORDS",
    "LINKED_FILE_WORDS", "MENTIONS_OF", "NAME", "NEWEST", "NOTEBOOK_MARKERS",
    "NO_NAMES", "OLDEST", "OR", "OTHER_STUDY", "POSSESSIVE", "SMALL_WORDS",
    "STUDY_OF", "STUDY_ON", "TEST_WORDS", "YEAR_AFTER",
]

# Nouns that end a description of one document.
_NOUN: Final[str] = (
    r"(?:paper|article|study|work|publication|preprint|manuscript|version"
    r"|framework|software|toolbox|toolkit)"
)
# An article, preposition or verb after "this" or "that" makes it a
# pronoun ("identify this as a synthetic study", "is that a study?"),
# not a determiner.
_NOT_NOMINAL: Final[str] = (
    r"(?:a|an|the|as|is|was|are|were|be|to|for|with|from|by|into|than"
    r"|like)"
)
# Another phrase begins with one of these: "the abstract of the paper" holds
# no description, and "the methods of the Smith paper" that of "the Smith
# paper".
_NEXT_PHRASE: Final[str] = (
    r"(?:a|an|the|this|that|these|those|my|our|your|his|her|its|their)"
)
# "the 2017 paper", "the earlier BRAPH framework", "this deep learning
# article", "the Smith et al. paper": a determiner, up to four words, and a
# document noun.
DESCRIPTION: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:the|that|this)\s+(?!{_NOT_NOMINAL}(?![\w-]))"
    rf"(?P<words>(?:(?!{_NEXT_PHRASE}\s)(?:[\w-]+|al\.|&)\s+){{1,4}}?)"
    rf"{_NOUN}\b",
    re.IGNORECASE,
)
# What stands in front of one of these does not name the paper: "the Results
# of paper 2".
JOINING: Final[re.Pattern[str]] = re.compile(
    r"\b(?:about|as|at|between|by|for|from|in|into|of|on|to|with)\s",
    re.IGNORECASE,
)
# "the paper from 2017", "that study published in 2019"; not "which
# paper from 2024", a search among the papers.
YEAR_AFTER: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:the|that|this)\s+{_NOUN}\s+(?:from|of|in|published\s+in)\s+"
    r"(?P<year>(?:19|20)\d\d)\b",
    re.IGNORECASE,
)
# Words that order sources by year instead of describing one.
OLDEST: Final[frozenset[str]] = frozenset(
    {"earlier", "original", "first", "previous", "older", "old"}
)
# The same for the newest one.
NEWEST: Final[frozenset[str]] = frozenset(
    {"later", "newer", "latest", "new", "recent", "updated"}
)
# Words that describe no particular source.
IGNORED: Final[frozenset[str]] = frozenset(
    {"a", "an", "the", "of", "on", "in", "about", "for", "and", "same",
     "other", "whole", "main", "entire", "one", "two", "both", "each",
     "et", "al"}
)

# What can name a document by its kind: "the letter", "our loan agreement",
# "the two studies", "both exams". The group ``words`` has what follows.
BY_KIND: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?P<both>both)(?:\s+of)?(?:\s+(?:the|our|my|these|those))?"
    r"|(?:all|the|our|my|these|those)\s+(?:of\s+)?(?:the\s+)?"
    rf"(?P<number>{'|'.join(UP_TO_TWENTY)})"
    r"|the|our|my|your|his|her|their|this|that|these|those)"
    r"(?=(?P<words>(?:\s+[^\W\d_][\w-]*(?:'s|')?){1,4}))", re.IGNORECASE)
_NOT_CALLED: Final[str] = (
    r"(?:about|and|as|at|between|but|by|concerning|containing|during|for|from"
    r"|in|including|into|involving|lacks?|not|of|on|rather|regarding|related"
    r"|such|than|that|to|under|which|with|without)\b"
)
# What a model calls a file that is no paper: "The excerpts are from meeting
# notes", "It appears to be a note or log entry", "not a paper but a letter".
# Each name in the group ``words`` ends with the noun.
CALLED: Final[re.Pattern[str]] = re.compile(
    r"\b(?:is|are|be|but|describes?|represents?)\s+(?:rather\s+)?"
    r"(?:from\s+|parts?\s+of\s+)?(?:(?:an?|the|some)\s+)?"
    rf"(?P<words>(?!{_NOT_CALLED})[\w'-]+(?:\s+(?!{_NOT_CALLED})[\w'-]+)*)",
    re.IGNORECASE)
OR: Final[str] = "or"

# Words in front of a document noun that name nobody: "our paper", "in paper
# 3". Written as a name, some of them are one: "the He paper".
NO_NAMES: Final[frozenset[str]] = frozenset(
    "a about all an and any as at be both by do each every for from he her "
    "his if in into is it its me my no of on one or other our same she so "
    "some than that the their these they this those to two up us was we were "
    "what which with you your".split()
)
# In front of a document that need not exist: "write a short review article",
# but not "a summary of review.docx".
INDEFINITE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:an?|another|any|some)\s+"
    r"(?:(?!(?:about|as|at|between|by|for|from|in|into|of|on|the|to|with)\b)"
    r"[\w-]+\s+){0,2}$"
)

# Nouns that mark the word before them as an author ("smith paper").
DOCUMENT_NOUNS: Final[str] = (
    r"(?:paper|article|study|review|preprint|book|thesis|report|chapter|"
    r"manuscript|work)s?(?![a-z])"
)
# Between the name and the noun: "Smith's paper", "the Smith et al. paper".
POSSESSIVE: Final[str] = r"(?:'s|\u2019s)"
# Behind the name of the first author.
AND_OTHERS: Final[str] = r"\s+et\s+al\.?"
# What else belongs to the name: "Smith (2020)", "Smith et al.'s paper".
AFTER_NAME: Final[re.Pattern[str]] = re.compile(
    rf"(?:{AND_OTHERS})?(?:{POSSESSIVE})?(?:\s+\(?(?:19|20)\d\d\)?)?"
    rf"(?:\s+{DOCUMENT_NOUNS})?"
)
# A space inside a sentence. A sentence also begins in a new line and behind
# the mark of a list ("- ", "2) ").
_INSIDE: Final[str] = (
    r"(?<=[^\s.?!:#>*\u2022])(?<!^[-\u2013])(?<!\s\s[-\u2013])(?<!\d\))"
    r"(?<!\b[A-Za-z]\))[^\S\n]+"
)
# The name of an author, if it begins with a capital letter: any such word
# inside a sentence ("What does Smith say?") that is no label ("Figure 3",
# "Study A") and no abbreviation ("DNA"), and one with others or a year
# ("Smith et al.", "Smith (2020)").
NAME: Final[re.Pattern[str]] = re.compile(
    rf"(?:{_INSIDE}[\"'\u201c\u2018(]*"
    r"(?![^\W\d_]+\s+(?:\d|[A-Z]\b)|[A-Z]+\b)"
    r"|(?<![\w./-])(?=[^\W\d_]+(?:\s+et\s+al\b|,?\s+\(?(?:19|20)\d\d\b)))"
    r"(?P<name>[^\W\d_]+)(?![\w/-]|\.+[\w/-])",
    re.MULTILINE,
)
# One to four words of a name: "Nora Brink", "N. Brink", "O'Hara", "the Forest
# Board". Each begins with a letter that is not one of a to z.
_NAME_WORD: Final[str] = (
    r"(?-i:[^\W\d_a-z])(?:\.|[\w-]*(?:['\u2019](?!s\b)[\w-]+)*)"
)
_WHO: Final[str] = rf"{_NAME_WORD}(?:\s+{_NAME_WORD}){{0,3}}"
# What stands in front of a name without a capital: "van der Meer".
_BEFORE_NAME: Final[str] = (
    r"(?:(?:al|an?|bin|d[aeiou]|de[lnrs]|dos|el|ibn|l[ae]|te[nr]|the|v[ao]n)"
    r"\s+){0,3}"
)
_A_YEAR: Final[str] = r"(?:19|20)\d\d\b"
_STUDY: Final[str] = (
    r"(?:article|book|letter|manuscript|paper|preprint|publication|report"
    r"|review|studie|study|survey|thesis|work)s?(?![a-z])"
)
# A study that a question names itself, also if no file fits: "the study by
# Brink", "the work of Brink", "the survey of 2022", "the Brink survey",
# "Brink's article", "Brink et al.", "Brink and Vroom (2020)". The only group
# that matches has the name or the year. Not "the study of DNA", "the work done
# by Brink" and "the results of 2022", which can be about the document of the
# last answer, and not "Let's study it".
STUDY_OF: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_STUDY}\s+by|(?:article|paper|work)s?\s+of)\s+{_BEFORE_NAME}"
    rf"(?P<by>{_WHO})"
    rf"|\b{_STUDY}\s+(?:from|of|published\s+in)\s+(?P<year>{_A_YEAR})"
    rf"|\bthe\s+(?P<called>{_WHO}|{_A_YEAR})\s+{_STUDY}"
    rf"|(?<=\s)(?P<whose>{_WHO}){POSSESSIVE}\s+{_STUDY}"
    rf"|\b(?P<cited>{_WHO})(?:{AND_OTHERS}|\s+\({_A_YEAR}\))",
    re.IGNORECASE,
)
# A study that a question names by what it is about. The group ``behind`` has
# the words behind "the study on", "the one about" or "the review of", up to
# the next "about" or "on"; the group ``before`` those in "the pine study". It
# can also be the study of the last answer, or no subject at all ("the whole
# paper"), so the code looks at what the documents are about. Not "a note on
# safety" and "the text about the methods", which are parts of a document, and
# not "the work on it" and "Would the laser work?".
_ABOUT: Final[str] = r"(?:about|concerning|on|regarding)"
_DOCUMENT: Final[str] = rf"(?:{_STUDY}|(?:document|file|research)s?(?![a-z]))"
_IN_FRONT: Final[str] = (
    rf"(?:(?!{_DOCUMENT}|{_NEXT_PHRASE}\b)[\w'\u2019-]+\s+)")
STUDY_ON: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:the|that|this|these|those|my|our|your|his|her|their)\s+"
    rf"{_IN_FRONT}{{0,2}}(?:(?P<of>(?!works?\b){_STUDY}\s+of)"
    rf"|(?:{_DOCUMENT}|ones?)\s+{_ABOUT})\s+"
    r"(?!(?:it|its|them|this|that|these|those|my|our|your|his|her|their)\b)"
    rf"(?=(?P<behind>[\w'\u2019-]+(?:\s+(?!{_ABOUT}\b)[\w'\u2019-]+){{0,5}}))"
    r"[\w'\u2019-]+"
    rf"|\b(?:the|that|this)\s+(?P<before>{_IN_FRONT}{{1,3}})"
    r"(?:article|book|letter|manuscript|paper|preprint|publication|report"
    r"|review|study|survey|thesis)(?![a-z])", re.IGNORECASE)
# What KíLín reads in their place.
OTHER_STUDY: Final[str] = "another study"
# Behind the name of a file: "the hinton paper" is ``hinton.pdf``.
DOCUMENT_MARKERS: Final[str] = (
    rf"(?:{DOCUMENT_NOUNS}|documents?(?![a-z]))"
)
# The same for a notebook.
NOTEBOOK_MARKERS: Final[str] = r"notebooks?(?![a-z])"
# The same for code: "the chat module" is ``chat.py``.
CODE_MARKERS: Final[str] = r"(?:module|script)s?(?![a-z])"

# Words that refer to the documents themselves, not to their content.
DOCUMENT_WORDS: Final[frozenset[str]] = frozenset(
    "the a an this that these those paper papers study studies document "
    "documents file files article articles project source sources".split()
)
# Words that nobody looks for: "Do they agree?" is not about the passages with
# the word "they". In capital letters, some of them are names: "US", "IT".
SMALL_WORDS: Final[frozenset[str]] = NO_NAMES | frozenset(
    "are did does has have here him how not ours them there when where who "
    "whom whose why".split()
)
# Words that make a phrase the name of a linked file: "linked supplementary
# evidence", "supporting information".
LINKED_FILE_WORDS: Final[frozenset[str]] = frozenset(
    "linked attached supplement supplements supplementary supplemental "
    "supporting appendix appendices".split()
)
# What such a file has.
LINKED_CONTENT_WORDS: Final[frozenset[str]] = frozenset(
    "currently its their evidence information material materials data text "
    "note notes".split()
)

# "the Smith paper", "the 2020 review", "smith20deep.pdf" style references
# to one document, used when the model names none.
DOCUMENT_PHRASE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:in|from|of|within|inside)\s+(the\s+(?:[\w.-]+\s+){1,4}?"
    r"(?:paper|article|document|report|review|manuscript|thesis|book|"
    r"chapter|tutorial|guide|file|readme|notebook|script))\b",
    flags=re.I,
)

# In front of what is searched, which can look like a file name: "mentions of
# notes.txt".
MENTIONS_OF: Final[str] = (
    r"\b(?:mentions?|occurrences?|instances?)\s+of\s+")
# What is searched shall be written as in the question: "every exact occurrence
# of Ebb", "exactly as I typed it", "in capitals"; not "how often exactly".
# Only the group ``always`` also says so for a word without capitals.
AS_WRITTEN: Final[re.Pattern[str]] = re.compile(
    r"\b(?:exact|literal|verbatim)\s+(?:same\s+)?"
    r"(?:(?:occurrence|mention|match|spelling|word|phrase|name|term|string"
    r"|text|form|use)(?:e?s)?\b|(?=[\"\u201c`]))"
    r"|\bexactly\s+(?:as|like|this)\b"
    r"|\bas\s+(?:I\s+|it\s+is\s+|it's\s+)?"
    r"(?:written|wrote|typed|spelled|spelt)\b"
    r"|\bcapitals\b|\bcapital\s+letters?\b|\bcapitali[sz]ed\b"
    r"|\bupper[- ]?case\b"
    r"|(?<!\bnot\s)\b(?P<always>case[- ]sensitiv)", re.IGNORECASE)

# Words used in plain prose that introduce a code name ("the reply method").
CODE_NOUNS: Final[tuple[str, ...]] = ("function", "method", "class")
# The question is about tests, which are left out otherwise.
TEST_WORDS: Final[frozenset[str]] = frozenset((
    "test", "tests", "tested", "testing"))
