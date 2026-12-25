"""Choose a paper and a template in English, and present the report.

Key Features
------------
- The user's own paper, in contrast to one that was read.
- Words around the name of a template.
- The year and the authors of a paper on its first page.
- What is missing in a request, and which templates there are.
- The texts around a report: where it is saved, and what it lacks.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.
Words in braces, such as ``{name}``, are filled in. A pair of texts is for one
thing and for several.

Examples
--------
>>> from kilin.tools.generate_paper_summary.languages.en import PUBLISHED
>>> PUBLISHED.search("Published: 3 May 2020")[1]
'2020'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "BROKEN", "CANCELLED", "CITED_FILES", "DONE", "DONE_IN_PART",
    "DONE_WITH_WARNINGS", "FOR_SOMEBODY", "FOR_WORDS", "HEADLINE", "HOW_TO",
    "HOW_TO_SHIPPED", "LIMIT_ITEMS", "LIMIT_WORDS", "LONG_PDF", "NAME_OUTPUT",
    "NOT_COMPLETED", "NOT_USABLE", "NOT_VALID", "NO_CITED_NOTES", "NO_NOTES",
    "NO_PDF", "NO_REFERENCES", "NO_REFERENCES_FOR", "NO_TEMPLATE",
    "NO_TEMPLATES", "NO_TITLE", "ONE_FILE", "OWN_PAPER", "PARTIAL",
    "PDF_FAILED", "PROJECT_TEMPLATE", "PROJECT_TEMPLATES", "PUBLISHED",
    "QUICK", "READ_EVERYTHING", "READ_PART", "SAME_NAME", "SAVED_ANYWAY",
    "SEVERAL_MATCH", "SEVERAL_PDFS", "SEVERAL_TEMPLATES", "SOURCE_OR_OUTPUT",
    "TEMPLATES", "THE_PAPER", "THIS_PDF", "TWO_FILES", "UNREADABLE_TEMPLATE",
    "UNREAD_CITED", "USABLE", "WHICH_TEMPLATE", "WRITE_WORDS", "WRITTEN_BY",
]

# Words that point at the user's own paper in outputs/. "This paper" is
# not among them: it usually means the paper the conversation is about.
OWN_PAPER: Final[re.Pattern[str]] = re.compile(
    r"\b(outputs?|my (paper|manuscript|pdf|draft|article))\b",
    flags=re.I,
)
# "This PDF" can identify a sole PDF in an outputs-only workspace.
THIS_PDF: Final[re.Pattern[str]] = re.compile(r"\bthis pdf\b", flags=re.I)
# "Smith for the ORCHID team" in the metadata: what follows is no author.
FOR_SOMEBODY: Final[str] = "for "
# The year on the first page: "Published: 3 May 2020", "(2020)".
PUBLISHED: Final[re.Pattern[str]] = re.compile(
    r"(?:Published|Accepted)[^\n]{0,30}?\b((?:19|20)\d\d)\b"
    r"|\(((?:19|20)\d\d)\)")
# Words asking to write a report, in front of a template's name: "write a
# journal club of smith20".
WRITE_WORDS: Final[str] = (
    r"\b(?:write|prepare|make|generate|create|produce|draft|fill(?:\s+in)?|"
    r"do|give\s+me|turn)\b[^\n]{0,60}?"
)
# What stands behind it then.
FOR_WORDS: Final[str] = r"\s+(?:of|for|on|from|about)\b"

# What the tool answers.

# Which file in outputs/ or in the project is meant.
NAME_OUTPUT: Final[str] = (
    "Name one saved file in outputs/, including its relative path."
)
SAME_NAME: Final[str] = (
    "Several files in outputs/ have that name. Include the relative path to "
    "select one."
)
SOURCE_OR_OUTPUT: Final[str] = "Name the source or its exact outputs/ path."
ONE_FILE: Final[str] = "Name one saved output or one source document to read."
SEVERAL_PDFS: Final[str] = "Several PDFs are in outputs/. Name the one to use."

# Which template is meant, and which ones there are.
SEVERAL_TEMPLATES: Final[str] = (
    "Several report templates match this question: {options}. Name exactly "
    "one template by its filename."
)
UNREADABLE_TEMPLATE: Final[str] = (
    "Cannot read report template {name!r}: {error}"
)
PROJECT_TEMPLATE: Final[str] = (
    "Template {name!r} is for project reports, not individual papers."
)
WHICH_TEMPLATE: Final[str] = (
    "Which template? Name one in the question, for example “write a {title} "
    "of smith20”."
)
NO_TEMPLATE: Final[str] = "No template was chosen."
SEVERAL_MATCH: Final[str] = (
    "Several report templates match: {paths}. Name exactly one template by "
    "its qualified path."
)
USABLE: Final[str] = "**{title}** (`{path}`) can be used."
NOT_USABLE: Final[str] = "`{path}` cannot be used: {error}"
# How long a section is.
LIMIT_WORDS: Final[str] = "{low}–{high} words"
LIMIT_ITEMS: Final[str] = "{low}–{high} items"
# Titles of the lists, or what stands there instead.
TEMPLATES: Final[str] = "**Report templates in this project**"
NO_TEMPLATES: Final[str] = "This project has no usable report template."
PROJECT_TEMPLATES: Final[str] = "**Report templates for the whole project**"
READ_EVERYTHING: Final[str] = "These read every document of the project."
BROKEN: Final[str] = "**Templates with problems**"
# The last line, with the guide of the project or the one of KíLín.
HOW_TO: Final[str] = (
    "Name a template by title, filename, or qualified path. For "
    "individual-document reports, "
    "`templates/generate_paper_summary/README.md` explains how to write one. "
    "For project reports see the `project_summary` template guide."
)
HOW_TO_SHIPPED: Final[str] = (
    "Name a template by title, filename, or qualified path. For "
    "individual-document reports, the guide shipped with KíLín "
    "(`kilin/tools/generate_paper_summary/templates/README.md`) explains how "
    "to write one. For project reports see the `project_summary` template "
    "guide."
)

# When there is no report.
CANCELLED: Final[str] = (
    "Cancelled before summarizing {name}; no model calls were made."
)
NO_NOTES: Final[str] = (
    "No usable notes are available. No report file was saved."
)
NO_CITED_NOTES: Final[str] = (
    "No usable cited notes were produced for the report."
)
NOT_VALID: Final[str] = (
    "The report could not be completed because its validation failed. No "
    "report file was saved."
)

# In front of the report in the chat.
DONE: Final[str] = "Done: the {report} of {name} is saved as {files}."
DONE_IN_PART: Final[str] = (
    "Partial report: the {report} of {name} is saved as {files}."
)
DONE_WITH_WARNINGS: Final[str] = (
    "Saved with validation warnings: the {report} of {name} is saved as "
    "{files}."
)
TWO_FILES: Final[str] = "`{file}` and `{pdf}`"
QUICK: Final[str] = (
    "It is based on {read} of {number} passages (quick version: the first "
    "part)."
)
READ_PART: Final[str] = (
    "It is based on {read} of {number} passages (reading coverage is "
    "incomplete)."
)
NO_PDF: Final[str] = "No PDF was produced for this partial report."
LONG_PDF: Final[str] = "The PDF needed {pages} pages, even at a small font."
PDF_FAILED: Final[str] = "The PDF could not be written: {error}"

# In the report.
# In place of the citation of the paper.
NO_TITLE: Final[str] = "{name} (the file has no title metadata)."
THE_PAPER: Final[str] = "The paper"
# In place of a section, and why.
NOT_COMPLETED: Final[str] = "Not completed: {why}"
UNREAD_CITED: Final[str] = "Section cites unread or nonexistent passages."
NO_REFERENCES: Final[str] = (
    "Not available: the paper's reference list could not be read."
)
NO_REFERENCES_FOR: Final[str] = (
    "{section}: the paper's reference list could not be read."
)
# The last line.
WRITTEN_BY: Final[str] = (
    "Source: {name}. Written by KíLín from the paper's text; check important "
    "details against the paper."
)
# Which numbers are passages of which file.
CITED_FILES: Final[str] = "Passage citation sources:"
# Below the headline.
PARTIAL: Final[str] = (
    "**Partial report:** incomplete items are marked below. Do not treat "
    "omissions as negative evidence."
)
SAVED_ANYWAY: Final[str] = (
    "Validation warning: this report was saved with user approval despite the "
    "following problems."
)
# What could not be done, in the list of incomplete items.
HEADLINE: Final[str] = "Headline"
