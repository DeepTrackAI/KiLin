"""Recognize the parts of an English paper and its citations.

Key Features
------------
- Headings of sections, and where the list of references begins and ends.
- What a paper says about its methods, data, results and limitations.
- Captions and page numbers between two halves of a sentence.
- Names of organizations among the authors, and words that are no names.
- Words that turn the meaning of a quote around.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.papers import REFERENCES_HEADING
>>> REFERENCES_HEADING.search("References and Notes")[1]
'References and Notes'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ACCESSED", "ADVERB_END", "AFTER_REFERENCES", "AND_COLLEAGUES",
    "BEFORE_A_TABLE_NUMBER",
    "CAPTION", "CAPTION_AFTER_REFERENCES", "CARD_QUERIES", "CITED_THINGS",
    "CRITICAL_WORDS", "EDITORS", "FIGURE_CAPTION", "JUNIOR",
    "LITERATURE_HEADING", "MONTHS", "NAMED_HEADING",
    "NOTES_AFTER_REFERENCES", "NOT_NAMES", "OF", "ORGANIZATION_LINKS",
    "ORGANIZATION_SMALL_WORDS", "ORGANIZATION_WORDS", "PAGE_NUMBER",
    "PARTS_AFTER_REFERENCES", "PLACEHOLDER_TITLE", "PLACES_IN_A_WORK",
    "REFERENCES_HEADING",
    "SPACED_WORDS", "TABLE_CAPTION", "TABLE_CAPTION_WITHOUT_TITLE", "THE",
    "UNDATED",
]

# Section names that stand alone on their line, optionally numbered.
NAMED_HEADING: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:[1-9]\d?\.)+\s*|[1-9]\d?\s+)?"
    r"(?:abstract|introduction|background|results?(?: and discussion)?"
    r"|discussion|conclusions?|methods?|materials and methods|methodology"
    r"|experimental(?: section| procedures)?|related work|references"
    r"|bibliography|acknowledg(?:e)?ments?"
    r"|supplementary (?:information|materials?|figures|tables)"
    r"|data availability|code availability|limitations"
    r"|future (?:work|developments?)|motivation and significance|impact"
    r"|summary|keywords)\.?$",
    re.IGNORECASE,
)
# Metadata titles that name a tool or a file rather than the document.
PLACEHOLDER_TITLE: Final[re.Pattern[str]] = re.compile(
    r"^(?:untitled|title|microsoft word\b.*|.*\.(?:pdf|docx?|tex|dvi|ps))$",
    re.IGNORECASE,
)

# A page number printed alone between the halves of a sentence that runs
# onto the next page ("13", "Page 13", "– 13 –").
PAGE_NUMBER: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:page\s*\d{1,4}|([–—-]?)\s*\d{1,4}\s*\1)\s*$", re.I
)
# A figure or table caption printed at the top of a page, between the
# halves of a sentence that runs onto it ("Fig. 2. Standard ...",
# "Figure 3:", "Table 1.", "Supplementary Fig. S2 |").
CAPTION: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:Supplementary\s+)?(?:Fig(?:ure)?s?|Table|Scheme|Box)\.?\s*"
    r"[A-Z]?\d+[a-z]?\s*[.:|]"
)
# How the caption of a table begins, where a table stands beside it: "Table
# 1.", "TABLE IV", "Extended Data Table 2 |", "Table S3". TeX can print the
# letters of "TABLE" apart.
TABLE_CAPTION: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:(?:Extended Data|Supplementary|Supplemental|Suppl\."
    r"|Appendix)\s+)?(?:Table|TABLE|Tab\.|T\s?A\s?B\s?L\s?E)\s*"
    r"(?:S?\d+|[IVX]+|[A-Z]\d+)\b"
)
# The same with nothing after it, so that the title stands somewhere else.
TABLE_CAPTION_WITHOUT_TITLE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:Table|TABLE)\s+\w+[.:]?\s*$"
)
# The end of a line after which "Table 1" is no caption but goes on with the
# text: "as shown in", "see".
BEFORE_A_TABLE_NUMBER: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:in|Supplementary|see|and|of)|,)$"
)
# How the caption of a figure begins.
FIGURE_CAPTION: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:Fig(?:ure|\.)|FIG(?:URE|\.)|Scheme|Box)\s*\d"
)

# Words of the next heading. Some journals print them with space between the
# letters: "RE FE RENCES AND N OT ES".
_REFERENCES: Final[str] = r"r ?e ?f ?e ?r ?e ?n ?c ?e ?s"
_AND: Final[str] = r"a ?n ?d"
_NOTES: Final[str] = r"n ?o ?t ?e ?s"
SPACED_WORDS: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_REFERENCES}|{_AND}|{_NOTES})\b", re.I
)
# The heading that starts a reference list, also for a supplementary or
# methods list ("Supplementary References", "Methods references",
# "References and Notes"). A paper can have several; the caller picks one.
# It can have a number ("8. References", "VI. REFERENCES") and, in Markdown,
# be bold. The pattern stays on its line, because the text of a page can have
# thousands of empty ones.
REFERENCES_HEADING: Final[re.Pattern[str]] = re.compile(
    r"^[^\S\n]*#*[ \t]*\**"
    r"(?:(?:(?:[1-9]\d?\.)+|[1-9]\d?|[IVX]+\.)[ \t]*(?-i:(?=[A-Z])))?"
    r"(?:(?:supplementary|supplemental|additional|online|si|methods?)\s+)?"
    rf"({_REFERENCES}(?:\s+{_AND}\s+{_NOTES})?|notes\s+and\s+references"
    r"|bibliographic(?:al)?\s+references"
    r"|references\s+and\s+(?:recommended|further|suggested)\s+reading"
    r"|references\s+cited|reference\s+list|list\s+of\s+references"
    r"|bibliography|literature\s+cited|works\s+cited)[\s:*]*$",
    flags=re.I | re.M,
)
# A heading that is one only where the text has none of the others: inside a
# list it can stand above some of the references ("Printed sources" and then
# "Literature").
LITERATURE_HEADING: Final[re.Pattern[str]] = re.compile(
    r"^[^\S\n]*#*[ \t]*\**(?:(?:[1-9]\d?\.)+[ \t]*|[1-9]\d?[ \t]+)?"
    r"(literature)[\s:*]*$", flags=re.I | re.M,
)
# Headings behind a reference list, where it ends. They can also begin a line
# in the middle of a title. Not "Methods", which is a part of journal names
# ("Nat.\nMethods 18, ...").
AFTER_REFERENCES: Final[tuple[str, ...]] = (
    "acknowledgements", "acknowledgments", "acknowledgement",
    "acknowledgment", "appendix", "conflict of interest",
    "conflicts of interest", "funding", "online methods", "star methods",
    "star★methods",
)
# Such headings that no title has, and how the notes of a publisher begin.
NOTES_AFTER_REFERENCES: Final[tuple[str, ...]] = (
    "additional information", "address correspondence",
    "author contributions", "code availability", "competing interests",
    "correspondence and requests for materials", "data availability",
    "declaration of competing interest", "declaration of interests",
    "how to cite this article", "key resources table",
    "open access this article", "pre-publication history",
    "publisher's note", "publisher’s note", "supplemental discussion",
    "supplemental method", "supplemental result", "supplementary discussion",
    "supplementary information", "supplementary method",
    "supplementary result", "supporting information",
)
# Headings of what a draft has behind its references. Titles have these words
# too, so each stands alone on its line.
PARTS_AFTER_REFERENCES: Final[tuple[str, ...]] = (
    "appendices", "captions", "figure captions", "figure legends", "figures",
    "figures and tables", "legends", "list of figures", "list of tables",
    "supplemental figures", "supplemental material", "supplemental materials",
    "supplemental tables", "supplementary figures", "supplementary material",
    "supplementary materials", "supplementary tables", "table captions",
    "table legends", "tables", "tables and figures",
)
# A table or figure caption after the list ("Table 1. ...", "Fig. 2 |",
# "Supplementary Figure S3:"), where the list ends: its rows and legend
# are not references.
CAPTION_AFTER_REFERENCES: Final[re.Pattern[str]] = re.compile(
    r"^\s*#*\s*(?:supplementary\s+|extended\s+data\s+)?"
    r"(?:table|fig\.?|figure|box)\s*S?\d+[a-z]?\s*(?:[.:|]|$|\s+[A-Z])",
    flags=re.I,
)

# Behind the name of the first author, besides "et al.": "Smith and colleagues
# (2020)".
AND_COLLEAGUES: Final[str] = (
    r"(?:and|&)\s+(?:colleagues|contributors|co-?workers|others)"
)
# Instead of a year: "in press".
UNDATED: Final[str] = (
    r"n\.\s?d\.|in\s+press|forthcoming|submitted|in\s+preparation"
)
# Before the day on which a page on the web was read, which is not its date,
# and before the day on which an article was first on the web.
ACCESSED: Final[str] = (
    r"accessed|retrieved|cited|viewed|last\s+access|epub"
)
# Before the year, as some journals print it: "Smith, J., Mar. 2020. Ice.".
MONTHS: Final[str] = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
    r"|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
# Behind the names of those who made a book: "Smith, J. (Ed.)".
EDITORS: Final[str] = r"eds?|editors?"
# Behind the name of a son: "King, M. L., Jr.".
JUNIOR: Final[str] = r"Jr|Sr"
# Where in a cited work: "p. 12", "Fig. 3", "Theorem 1.2"; or in what it cites:
# "and references therein".
PLACES_IN_A_WORK: Final[str] = (
    r"pp?\.|ch(?:ap)?\.|chapters?\b|sect?\.|sections?\b|§|appendix\b"
    r"|figs?\.|figures?\b|tables?\b|eqs?\.|equations?\b"
    r"|th(?:eore)?ms?\b\.?|lem(?:mas?\b|\.)|prop(?:ositions?\b|\.)"
    r"|cor(?:ollary\b|\.)|def(?:initions?\b|\.)|remarks?\b|examples?\b"
    r"|and\s+references"
)
# In and in front of the name of an organization: "The National Institutes of
# Health".
THE: Final[str] = "The"
# Words without a capital letter in such a name.
ORGANIZATION_SMALL_WORDS: Final[str] = r"of|for|and|the"
# Those that no list of persons has.
ORGANIZATION_LINKS: Final[frozenset[str]] = frozenset(("of", "for"))
# "Interestingly, Smith (2020)": the end of a word that is no name.
ADVERB_END: Final[str] = "ly"
# Words that start a sentence or a parenthesis without being a surname.
NOT_NAMES: Final[frozenset[str]] = frozenset({
    "and", "or", "in", "on", "the", "a", "an", "since", "from", "until",
    "by", "for", "after", "before", "during", "between", "phase", "figure",
    "fig", "table", "section", "chapter", "step", "version", "eq", "ref",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "spring",
    "summer", "autumn", "fall", "winter", "covid", "sars",
    "however", "moreover", "furthermore", "thus", "therefore", "hence",
    "indeed", "here", "there", "then", "also", "yet", "still", "later",
    "first", "second", "third", "finally", "instead", "conversely",
    "similarly", "likewise", "notably", "previously", "recently", "this",
    "note", "notes", "todo", "nb", "we",
    "these", "that", "those", "as", "but", "while", "whereas", "although",
    "when", "where", "if", "unlike", "like", "following", "according",
})
# A distinctive institutional word also identifies two-word organizations.
# A generic capitalized pair can instead be a compound personal surname.
ORGANIZATION_WORDS: Final[frozenset[str]] = frozenset({
    "academy", "administration", "agency", "association", "authority",
    "bank", "board", "bureau", "center", "centre", "collaboration",
    "commission", "committee", "consortium", "council", "department",
    "federation", "foundation", "government", "institute", "institutes",
    "laboratory", "ministry", "nations", "office", "organisation",
    "organization", "panel", "research",
    "service", "services", "society", "statistics", "team", "union",
    "university",
})

# What the reference is cited for names a source ("a previously
# established tracking method"): the prompt says so.
CITED_THINGS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:method|tool|software|package|dataset|data|algorithm|code|model|"
    r"approach|challenge|library|framework|pipeline|protocol|toolbox|"
    r"database|technique|platform|implementation|benchmark)s?\b",
    flags=re.I,
)
# Terms for which a one-word difference may reverse the scientific
# interpretation even if the remainder of a quotation matches closely.
CRITICAL_WORDS: Final[frozenset[str]] = frozenset((
    "not", "no", "none", "never", "without", "absent", "absence",
    "present", "presence", "increased", "increases", "increase",
    "decreased", "decreases", "decrease", "reduced", "reduces",
    "reduce", "raised", "raises", "lowered", "lowers", "higher",
    "lower", "greater", "less", "more", "positive", "negative",
    "significant", "insignificant", "significantly", "nonsignificant",
    "before", "after", "above", "below", "equal", "unequal",
    "improved", "worsened", "improves", "worsens", "faster", "slower",
    "only", "all", "every", "some", "most", "least", "at", "up", "down",
))

# Between the number of a page and how many there are: "12 of 25".
OF: Final[str] = "of"

# What the passages for a source card are found by: the methods, the data, the
# results and the limitations of a paper.
CARD_QUERIES: Final[tuple[str, ...]] = (
    "methods method approach procedure analysis model algorithm pipeline "
    "we used performed implemented",
    "data dataset participants subjects samples cohort software code "
    "available repository collected recruited",
    "results findings show showed found demonstrate significant "
    "performance improved",
    "limitations limitation future work however caveat cannot restricted",
)
