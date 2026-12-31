"""Recognize in English what a reference is cited for, and report it.

Key Features
------------
- Which list of references a message means, and whether it wants links only.
- Citations that are written out: "see Refs. 4-6".
- The words that a reference is cited for, and sentences that only attribute.
- Lists of other papers on the cover sheet of a publisher.
- The answer and the report: the overview, titles, problems and claims.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.
Words in braces, such as ``{name}``, are filled in. A pair of texts is for one
thing and for several.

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
    "ABOUT_STARS", "ABOUT_TO_CHECK", "AFTER", "AMBIGUOUS", "ANAPHORA",
    "AND_TOO_SHORT", "APPROVED", "ATTEMPTS", "ATTRIBUTION", "BEFORE",
    "BETTER_MATCH", "BEYOND_LIST", "BY_CITATION", "CANCELLED", "CHAT_LISTS",
    "CHECKED", "CHECK_OF", "CITATIONS", "CITED_FOR_START", "CLAIMS",
    "COVER_BOX", "DECLINED", "ENDNOTE", "ENDNOTES", "EVERY_REFERENCE", "FILE",
    "FILES_MISSING", "FIRST_PAGE", "FOUND_LATER", "FROM_DATABASE", "FROM_FILE",
    "IGNORED_IN_ENTRIES", "INFERRED", "IN_PART", "IN_PROJECT", "ITEM", "JOINS",
    "KEYS_MISSING", "LEFT_OUT", "LINK", "LINKS", "LINK_REQUEST", "LIST_CHOSEN",
    "LIST_FIRST", "LIST_NAMED", "LIST_WORDS", "MAIN_LIST_WORDS", "MORE",
    "MORE_CLAIMS", "NEVER_CITED", "NOT_ASKED", "NOT_CITED", "NOT_CONFIRMED",
    "NOT_ELIGIBLE", "NOT_FOUND_LATER", "NOT_IN_LIST", "NOT_IN_TEXT",
    "NOT_ISOLATED", "NOT_NUMBERED", "NO_BIBLIOGRAPHY", "NO_CITATIONS",
    "NO_FILE", "NO_LIST", "NO_LISTS", "NO_MATCH", "NO_REFERENCES", "NUMBERED",
    "NUMBERED_IN_PART", "OFFLINE_LEFT", "ONE_LINE", "OTHER_AUTHOR",
    "OTHER_LINK", "OVERVIEW", "PAPER_SAYS", "PROBLEMS", "PROVISIONAL",
    "PROVISIONAL_MATCH", "PUBLICATION_ATTRIBUTION", "QUERIES", "QUICK",
    "QUOTED", "QUOTE_CLOSE", "REFERENCE", "REFERENCES_SHORT",
    "REFERENCE_NUMBER", "REFERENCE_SHORT", "RELATED_SAYS", "RELATED_SOURCE",
    "REPORT_LISTS", "REPORT_OF", "REQUESTS", "SAVED", "SOME_LINES",
    "SOURCE_KIND", "STATUSES", "STYLES", "TITLE", "TOO_MANY", "TOO_SHORT",
    "UNSURE", "VERDICT", "WHY", "WITHOUT_AUTHOR", "WITH_AUTHOR",
]


# What a message asks for.

# A message that wants links to the missing works, and no check of claims:
# "find links for the missing references", "look up the DOIs".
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
# Words that point back to an earlier sentence: "This method was used ...".
ANAPHORA: Final[re.Pattern[str]] = re.compile(
    r"\b(?:this|these|those|such|its|their|it|they)\b",
    flags=re.I,
)
# A sentence that only says where the study of the sentence before was
# published: "The results of this study were (recently) published [22]".
PUBLICATION_ATTRIBUTION: Final[re.Pattern[str]] = re.compile(
    r"^(?:the\s+)?(?:"
    r"(?:results|findings)\s+of\s+(?:this|the)\s+"
    r"(?:study|analysis|work)\s+(?:were|was|have been|has been)|"
    r"(?:this|the)\s+(?:study|analysis|work)\s+"
    r"(?:was|were|has been|have been)"
    r")(?:\s+(?:recently|first|later|previously|subsequently|originally"
    r"|also|already))?\s+published\b",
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

# Words of an entry that belong to many entries.
IGNORED_IN_ENTRIES: Final[frozenset[str]] = frozenset(
    {"journal", "volume", "press", "article", "research", "issue",
     "pages", "et al", "https", "doi", "the", "with", "from"}
)

# The kind of a source that stands in a reference where a title could stand:
# "GitHub repository", "[Computer software]", "Web page, accessed 2024".
SOURCE_KIND: Final[re.Pattern[str]] = re.compile(
    r"(?:^|(?<=\. )|(?<=\[))(?:"
    r"(?:github|gitlab|bitbucket|zenodo)(?:\s+(?:repository|release))?|"
    r"(?:(?:computer|open-source)\s+)?(?:software|program|source code)"
    r"(?:\s+(?:package|library|repository))?|"
    r"(?:python|r|matlab|julia)\s+package|"
    r"web\s?(?:page|site)|(?:online\s+)?documentation"
    r")(?=\s*(?:[],(\[]|\. |\.?$))",
    flags=re.I,
)


# What the tool answers.

# How a reference was found among the files of the project.
BY_CITATION: Final[str] = "journal citation and first author"
# What was compared with the reference: the title of a file, or its first page.
TITLE: Final[str] = "title"
FIRST_PAGE: Final[str] = "first page"
WITH_AUTHOR: Final[str] = "{what} and first author"
WITHOUT_AUTHOR: Final[str] = "{what} (first author not identified)"
OTHER_AUTHOR: Final[str] = "{what}; first author differs (another version?)"
IN_PART: Final[str] = "part of the {what} and first author"
NO_FILE: Final[str] = "no matching file"
TOO_SHORT: Final[str] = "too short to identify"
BETTER_MATCH: Final[str] = (
    "{reason}; another reference matches this file better ({number})"
)

# Where the references of a LaTeX document come from.
NO_BIBLIOGRAPHY: Final[str] = (
    "No bibliography found: no thebibliography environment, selected .bbl or "
    ".bib source file in the workspace."
)
FROM_DATABASE: Final[str] = (
    "References from {name}, numbered in order of first citation; entries "
    "never cited are not listed."
)
FROM_FILE: Final[str] = "References from {name}."
FILES_MISSING: Final[str] = (
    "Bibliography files unavailable or ambiguous among selected sources: "
    "{names}."
)
KEYS_MISSING: Final[str] = "Cited but not in the bibliography: {keys}."

# Text that stands in the list and is no reference.
LEFT_OUT: Final[tuple[str, str]] = (
    "{number} paragraph in the list does not look like a reference and was "
    "left out: {texts}.",
    "{number} paragraphs in the list do not look like references and were "
    "left out: {texts}.",
)
# The beginning of such a text.
QUOTED: Final[str] = "“{text}”"

# Which paper and which list of references was checked.
NOT_ELIGIBLE: Final[str] = (
    "That paper is no longer an eligible selected source."
)
LIST_NAMED: Final[str] = (
    "{name} has {number} reference lists; the question names {chosen}."
)
LIST_FIRST: Final[str] = (
    "{name} has {number} reference lists; the first, {chosen}, was checked. "
    "Name the list in the question (\"the supplementary references\") to "
    "check another."
)
LIST_CHOSEN: Final[str] = (
    "{name} has {number} reference lists; you chose {chosen}."
)
NO_LIST: Final[str] = (
    "No reference list was chosen, so I stopped. {name} has {number}: {lists}."
)
NOT_ISOLATED: Final[str] = (
    "No reliably isolated indexed citing text for this list; citations and "
    "claims were not assessed."
)

# The first lines: the references, and the citations in the text.
OVERVIEW: Final[tuple[str, str]] = (
    "{number} reference ({numbering}). In the project: {counts}.",
    "{number} references ({numbering}). In the project: {counts}.",
)
NUMBERED: Final[str] = "numbered as printed"
NOT_NUMBERED: Final[str] = "unnumbered, numbered in list order"
NUMBERED_IN_PART: Final[str] = (
    "{number} numbered as printed, the others inferred"
)
IN_PROJECT: Final[str] = (
    "{found} found, {probable} probable, {missing} missing"
)
AND_TOO_SHORT: Final[str] = "{counts}, {number} too short to identify"
CITATIONS: Final[tuple[str, str]] = (
    "{number} {style} citation in the text cites {cited} of them.",
    "{number} {style} citations in the text cite {cited} of them.",
)
# How the text cites: "[3]", "(3)", "³", "ref. 3" or "(Smith 2020)".
STYLES: Final[dict[str, str]] = {
    "brackets": "bracketed",
    "parentheses": "parenthesized",
    "superscript": "superscript",
    "written": "written-out",
    "author_year": "author-year",
}
NO_CITATIONS: Final[str] = (
    "In-text citations were not recognised (only numbered and author-year "
    "citations are, and superscripts only in PDFs)."
)

# The titles of the lists in their order, in the chat and in the report.
CHAT_LISTS: Final[dict[str, str]] = {
    "found": "In the project",
    "probable": "Probably in the project, please check",
    "missing": "Missing from the project",
    "unreadable": "Too short for local matching; search possible",
}
REPORT_LISTS: Final[dict[str, str]] = {
    "found": "In the project",
    "probable": "Probably in the project",
    "missing": "Missing from the project",
    "unreadable": "Entries too short for reliable matching",
}
# The rest of a long list.
MORE: Final[str] = "… and {number} more"
# The text of a link, by what KíLín knows about it.
LINKS: Final[dict[str, str]] = {
    "search": "Search Google Scholar",
    "printed_doi": "DOI (as printed; unverified)",
    "verified_doi": "Crossref-matched publication",
}
OTHER_LINK: Final[str] = "Search publication"

# Problems with the citations.
PROBLEMS: Final[str] = "Citation problems"
NEVER_CITED: Final[str] = "Never cited in the text: {numbers}"
# For citations with a number, and for those with an author and a year.
BEYOND_LIST: Final[str] = (
    "Cited but not in the reference list: {numbers} (the list may have been "
    "split wrongly)"
)
NOT_IN_LIST: Final[str] = "Cited but not in the reference list: {works}"
# The same for what could also be something else: "The Ice Office, 2020".
UNSURE: Final[str] = (
    "These look like citations too, but are not in the reference list: "
    "{works}"
)
AMBIGUOUS: Final[str] = (
    "Ambiguous citation “{work}”: it matches references {numbers} (a year "
    "suffix such as 2020a would tell them apart)"
)

# Claims, each a sentence and a reference that it cites.
CLAIMS: Final[str] = "Claims checked against the cited papers"
CHECKED: Final[tuple[str, str]] = (
    "**{number} claim checked:** {verdicts}",
    "**{number} claims checked:** {verdicts}",
)
ABOUT_STARS: Final[str] = (
    "*Stars and scores in parentheses (out of 100) indicate heuristic "
    "citation suitability, not a probability or journal-quality score. "
    "Unfilled stars marked 'unrated' mean the verdict does not justify a "
    "suitability rating; they do not prove that the cited paper offers no "
    "support.*"
)
ABOUT_TO_CHECK: Final[str] = (
    "*To check: judged supported or partly supported, but no quote from the "
    "cited paper's passages confirms it, so the verdict rests on the model "
    "alone and is not rated.*"
)
# How often the model was asked, and how often it had to answer.
REQUESTS: Final[str] = (
    "**Model requests:** {total} ({focusing} focusing, {initial} initial, "
    "{second_look} second looks)."
)
ATTEMPTS: Final[str] = (
    "**Generation attempts:** {total} ({focusing} focusing, {initial} "
    "initial, {second_look} second looks), counting any recovery."
)
# When not all claims were checked.
QUICK: Final[tuple[str, str]] = (
    "{number} of {total} claims was not checked (the quick version).",
    "{number} of {total} claims were not checked (the quick version).",
)
TOO_MANY: Final[tuple[str, str]] = (
    "{number} of {total} claims was not checked (the checked-claims limit).",
    "{number} of {total} claims were not checked (the checked-claims limit).",
)
CANCELLED: Final[tuple[str, str]] = (
    "The claim was not checked (cancelled).",
    "The {number} claims were not checked (cancelled).",
)
# One claim: the reference, and what the model had to go by.
REFERENCE_NUMBER: Final[str] = "reference {number}"
BEFORE: Final[str] = "*Preceding context used:*"
AFTER: Final[str] = "*Following context used:*"
QUERIES: Final[str] = "*Evidence retrieval queries:*"
PROVISIONAL: Final[str] = (
    "*Provisional: the cited file is only a probable bibliography match; "
    "confirm its identity.*"
)
NOT_CONFIRMED: Final[str] = (
    "*To check: no quote from the cited paper's passages confirms this "
    "verdict, so it rests on the model alone.*"
)
QUOTE_CLOSE: Final[str] = (
    "*Quote close: approximate text match; check source wording.*"
)
WHY: Final[str] = "Why"
VERDICT: Final[str] = "Verdict"
PROVISIONAL_MATCH: Final[str] = "provisional bibliography match"
# In front of a quote, from the paper itself or from a file that belongs to it.
PAPER_SAYS: Final[str] = "The cited paper says"
RELATED_SOURCE: Final[str] = "Related source `{path}`"
RELATED_SAYS: Final[str] = "Related source says"
# Behind the comment of the model.
FOUND_LATER: Final[tuple[str, str]] = (
    "(Found in a second, wider reading of {number} more passage.)",
    "(Found in a second, wider reading of {number} more passages.)",
)
NOT_FOUND_LATER: Final[tuple[str, str]] = (
    "(A second reading of {number} more passage found no support either.)",
    "(A second reading of {number} more passages found no support either.)",
)
# "[40]" in a comment, which would read as a link to a passage.
REFERENCE_SHORT: Final[str] = "ref. {numbers}"
REFERENCES_SHORT: Final[str] = "refs. {numbers}"
# Where a sentence is.
ONE_LINE: Final[str] = "line {number}"
SOME_LINES: Final[str] = "lines {first}-{last}"
MORE_CLAIMS: Final[tuple[str, str]] = (
    "… and {number} more claim in the report.",
    "… and {number} more claims in the report.",
)
# A claim in the list of incomplete items.
ITEM: Final[str] = "Reference {number}, line {line}"

# The search for references on the internet.
NOT_ASKED: Final[str] = (
    "Online lookup was not performed: explicit interactive approval was "
    "unavailable. Search links work offline."
)
DECLINED: Final[str] = "Online lookup declined; offline links shown."
APPROVED: Final[tuple[str, str]] = (
    "Online lookup approved for {number} reference; links are not proof of "
    "download permission.",
    "Online lookup approved for {number} references; links are not proof of "
    "download permission.",
)
OFFLINE_LEFT: Final[tuple[str, str]] = (
    "{number} reference retains an offline link.",
    "{number} references retain offline links.",
)

# The answer in the chat.
NO_REFERENCES: Final[str] = "I found no references in {name}."
# An endnote as KíLín writes it below its paragraph: "Endnote 2: Smith (2020)".
ENDNOTE: Final[re.Pattern[str]] = re.compile(r"^Endnote \d+: (.+)$", re.M)
# If the endnotes of a Word file are its references.
ENDNOTES: Final[str] = (
    "I can't check the references of {name} yet, because they are endnotes of "
    "Word. I need a PDF version: in Word, number the endnotes 1, 2, 3, save "
    "the file as a PDF, and add that PDF to the project. Then ask me again."
)
NO_LISTS: Final[str] = (
    "I found no reference list in {name} that could be reliably identified in "
    "the indexed text."
)
CHECK_OF: Final[str] = "**Reference check of {name}**"
SAVED: Final[str] = (
    "The full report, with every reference, the sentences citing it and their "
    "verdicts, is in `{path}`."
)
# The report.
REPORT_OF: Final[str] = "# Reference check: {name}"
EVERY_REFERENCE: Final[str] = "Every reference"
# Behind a number that is not in the document.
INFERRED: Final[str] = "number inferred"
LINK: Final[str] = "Link"
FILE: Final[str] = "File"
NO_MATCH: Final[str] = "none"
# How sure KíLín is that a file is the reference.
STATUSES: Final[dict[str, str]] = {
    "found": "found",
    "probable": "probable",
}
NOT_IN_TEXT: Final[str] = "**Cited:** not found in the text"
