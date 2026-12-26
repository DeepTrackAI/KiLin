"""Tell in English why an answer is missing or incomplete.

Key Features
------------
- A question that does not tell which documents it means.
- Evidence that does not cover what was asked for.
- A reply of the model that is empty, cut off or does not have the form that
  a tool needs.

Module Structure
----------------
The comment above a group of constants tells when they are used. Words in
braces, such as ``{names}``, are filled in.

Examples
--------
>>> from kilin.languages.en.incomplete_answers import NOT_SELECTED
>>> NOT_SELECTED.format(names="smith2020.pdf")
'Source smith2020.pdf is no longer selected.'

"""

from __future__ import annotations

from typing import Final

__all__ = [
    "ABOUT_THE_ANSWER", "AFTER_REPETITION", "AFTER_THINKING", "AMBIGUOUS_NAME",
    "AND_NAMED", "CANCELLED", "CONTENT_LIMITED", "DESCRIBED",
    "DISCUSSED_EARLIER", "FEWER_SOURCES", "FOR_EXAMPLE", "GROUPS_INCOMPLETE",
    "GUESSED", "INCOMPLETE", "INCOMPLETE_ITEMS", "INVALID_PATH", "MAIN_READ",
    "MODEL_ERROR", "NAMED", "NAMED_EARLIER", "NAME_DOCUMENTS", "NAME_ONE",
    "NAME_ONE_LIKE", "NONE_CHOSEN", "NOTHING_TO_REVISE", "NOT_A_CHOICE",
    "NOT_COMPLETED", "NOT_ELIGIBLE", "NOT_LINKED", "NOT_READABLE",
    "NOT_SELECTED", "NO_ANSWER", "NO_DOCUMENT", "NO_DOCUMENTS",
    "NO_DOCUMENTS_THERE", "NO_EARLIER_DOCUMENT", "NO_EVIDENCE",
    "NO_FITTING_PASSAGES", "NO_HEADLINE", "NO_NOTES", "NO_NUMBERS", "NO_PAPER",
    "NO_PASSAGES", "NO_REFERENCES", "NO_RESULT", "NO_SOURCES_THERE", "NO_TEXT",
    "NO_TEXT_THERE", "NO_USABLE_NOTES", "NO_WORDS", "OTHER_NUMBER",
    "OUTSIDE_SOURCES", "PARTS_OMITTED", "POSSIBLE_FILES", "READING_COVERAGE",
    "READING_FAILED", "READING_PART", "RELATED_READ", "REPEATED",
    "REPEATED_THINKING", "SCANNED_ONLY", "SELECT_SOURCE", "SEVERAL_DOCUMENTS",
    "SEVERAL_FILES", "SOURCES_INCOMPLETE", "STILL_THINKING", "TEXT_KEPT",
    "THINKING_KEPT", "TOO_LONG", "UNCLEAR_ADDITION", "UNCLEAR_COMPARISON",
    "UNCLEAR_SECOND", "UNKNOWN_DOCUMENT", "UNKNOWN_SOURCE", "WITHOUT_TEXT",
]

# When a question does not tell which documents it means: first the reason,
# then what the user can do.
NO_EARLIER_DOCUMENT: Final[str] = "No unambiguous earlier document was found."
SEVERAL_DOCUMENTS: Final[str] = "Turn {number} concerns several documents."
UNKNOWN_DOCUMENT: Final[str] = "Turn {number} names an unresolved document."
UNKNOWN_SOURCE: Final[str] = (
    "A named or described source could not be identified: {names}."
)
SEVERAL_FILES: Final[str] = "A source mention identifies multiple files."
NOT_SELECTED: Final[str] = "Source {names} is no longer selected."
NOT_ELIGIBLE: Final[str] = "Source {names} is not eligible for this operation."
UNCLEAR_ADDITION: Final[str] = (
    "The comparison has an unresolved additional operand."
)
OTHER_NUMBER: Final[str] = (
    "The earlier source set does not match the requested set."
)
UNCLEAR_SECOND: Final[str] = "The comparison has an unresolved second operand."
UNCLEAR_COMPARISON: Final[str] = "The comparison operands are unclear."
NO_DOCUMENT: Final[str] = "The document is unspecified."
SELECT_SOURCE: Final[str] = "Re-select or name an available source."
NAME_ONE: Final[str] = "Please specify the exact relative filename."
POSSIBLE_FILES: Final[str] = "Possible files: {names}."
NAME_DOCUMENTS: Final[str] = "Please name the document(s) to use."
# For a request to change the last answer.
ABOUT_THE_ANSWER: Final[str] = (
    "This request concerns the previous answer, not sources."
)
NOTHING_TO_REVISE: Final[str] = "There is no earlier answer to revise."

# When a tool needs one document, and none was chosen.
NONE_CHOSEN: Final[str] = "No single document was chosen."
NAME_ONE_LIKE: Final[str] = (
    "No single document was chosen. Name one, for example: {example}. Best "
    "matches: {names}."
)
FOR_EXAMPLE: Final[str] = "For example: {example}."
NO_DOCUMENTS: Final[str] = (
    "The project has no eligible indexed document to select."
)
NOT_A_CHOICE: Final[str] = "The named file is not an eligible document."
NO_PAPER: Final[str] = "A bibliography is not an independent paper."
# Below an answer about a document that KíLín chose.
GUESSED: Final[str] = (
    "This is about {name}; name the paper if you meant another one."
)

# When a tool finds nothing to read in the documents that the question
# means, or the user stops it.
NO_DOCUMENTS_THERE: Final[str] = (
    "The requested scope has no eligible indexed documents."
)
NO_USABLE_NOTES: Final[str] = "No usable notes are available to answer."
CANCELLED: Final[str] = "Cancelled; no model calls were made."
NO_SOURCES_THERE: Final[str] = (
    "The requested scope has no eligible sources to scan."
)
NO_TEXT_THERE: Final[str] = (
    "The requested scope has no searchable indexed text; the presence or "
    "absence of the terms cannot be established."
)
NO_PASSAGES: Final[str] = "No indexed passages to read."
# They are too long for the reading limit.
NO_FITTING_PASSAGES: Final[str] = "No fitting indexed passages to read."
# Behind an answer: files that a tool could not read.
NOT_READABLE: Final[str] = "No searchable text: {names}."

# When a tool looks for exact words.
# The files that the question means.
SCANNED_ONLY: Final[str] = "Scanned only {names}, {reason}."
# How KíLín knows it.
NAMED: Final[str] = "named in the question"
# "The paper about BRAPH 2".
DESCRIBED: Final[str] = "described in the question"
NAMED_EARLIER: Final[str] = "named in turn {number}"
DISCUSSED_EARLIER: Final[str] = "the file discussed in turn {number}"
AND_NAMED: Final[str] = "{reason} and named in the question"
NO_WORDS: Final[str] = (
    "I couldn't tell which exact words to look for. Put them in double "
    "quotes, for example: list all mentions of \"gradient descent\"."
)

# Files of references that a LaTeX document names, but that KíLín cannot use.
INVALID_PATH: Final[str] = "{name} (invalid path)"
OUTSIDE_SOURCES: Final[str] = "{name} (outside sources)"
AMBIGUOUS_NAME: Final[str] = "{name} (ambiguous)"
NOT_LINKED: Final[str] = "{name} (not linked)"

# When the evidence does not cover what was asked for.
NO_EVIDENCE: Final[str] = (
    "The requested documents have no current searchable evidence for this "
    "operation. Their contents cannot be assessed. Refresh or re-select the "
    "sources."
)
NO_REFERENCES: Final[str] = (
    "No previous references match the current source view and indexed "
    "content. Search again for evidence."
)
GROUPS_INCOMPLETE: Final[str] = (
    "Coverage incomplete: original anchor evidence represents {represented} "
    "of {requested} requested logical documents. Supporting passages do not "
    "establish that an unrepresented anchor was read."
)
PARTS_OMITTED: Final[str] = (
    "Some physical evidence members were omitted or unavailable."
)
SOURCES_INCOMPLETE: Final[str] = (
    "Coverage incomplete: evidence was included from {represented} of "
    "{requested} requested sources. The remaining sources were not "
    "represented in this answer."
)
WITHOUT_TEXT: Final[str] = "Some sources had no searchable text."
# The number is one that the question names: "compare 12 papers".
FEWER_SOURCES: Final[str] = (
    "The question requested {specified} sources; evidence represents only "
    "{represented}. Unrepresented sources have not been assessed."
)
INCOMPLETE: Final[str] = "Coverage incomplete: {what}"
# The prompt has this sentence as well.
CONTENT_LIMITED: Final[str] = (
    "Content coverage limited: the evidence budget excluded passages. "
    "Represented sources do not establish a complete inventory of people or "
    "items within those files."
)

# How much a tool has read of a document and its supplements.
READING_COVERAGE: Final[str] = (
    "Reading coverage: {details}. Unread or unavailable material is not "
    "negative evidence."
)
MAIN_READ: Final[str] = (
    "{path} (anchor): {read}/{passages} indexed passages read"
)
RELATED_READ: Final[str] = (
    "{path} (related source): {read}/{passages} indexed passages read"
)

# Above a list of what a tool could not do, each with one of the reasons
# below.
INCOMPLETE_ITEMS: Final[str] = "**Incomplete items** (not negative findings):"
# What is in such a list: here a part of a file.
READING_PART: Final[str] = "{name}, reading part {number}"

# What went wrong with a reply of the model.
REPEATED: Final[str] = (
    "The model kept repeating itself and was stopped before it finished."
)
REPEATED_THINKING: Final[str] = (
    "The model kept repeating itself while thinking and was stopped before it "
    "finished."
)
TOO_LONG: Final[str] = (
    "The model reached its output-token limit before finishing."
)
STILL_THINKING: Final[str] = "The model did not finish its thinking block."
NO_ANSWER: Final[str] = "The model returned no final answer text."
NO_TEXT: Final[str] = "The model returned no text."
NO_NUMBERS: Final[str] = "The model did not return valid item numbers or NONE."
NO_NOTES: Final[str] = "The model returned neither cited notes nor NOTHING."
READING_FAILED: Final[str] = (
    "Document reading failed in part {number}: {error}"
)
NO_HEADLINE: Final[str] = "No usable headline was produced."
# The item, instead of its result.
NOT_COMPLETED: Final[str] = "Not completed ({reason}): {error}"
MODEL_ERROR: Final[str] = "Model error: {error}"

# What the user can do about it. The titles are those of the app.
THINKING_KEPT: Final[str] = (
    "Its thinking so far is under **Thinking from incomplete generation**."
)
TEXT_KEPT: Final[str] = (
    "The text written so far is under **Partial answer from incomplete "
    "generation**. It is an unchecked draft, and later answers do not use it."
)
AFTER_THINKING: Final[str] = (
    "Ask again with thinking off, ask for less at once, or choose a higher "
    "effort level."
)
AFTER_REPETITION: Final[str] = (
    "For a complete answer, ask for less at once or choose a higher effort "
    "level."
)
# For any other reason.
NO_RESULT: Final[str] = (
    "This operation could not be completed. {error} No reliable result was "
    "produced; this is not a finding that no matches or supporting evidence "
    "exist. Check the tool's output-token limit and thinking setting before "
    "retrying."
)
