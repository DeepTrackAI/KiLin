"""Tell in English why an answer is missing or incomplete.

Key Features
------------
- A question that does not tell which documents it means.
- Files that a request names without a clear need, or never reads.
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
    "AND_NAMED", "CANCELLED", "CHANGED_SINCE", "CONTENT_LIMITED", "DESCRIBED",
    "DISCUSSED_EARLIER", "DISCUSSED_TOGETHER", "FEWER_SOURCES",
    "FILE_UNAVAILABLE", "FOR_EXAMPLE", "GROUPS_INCOMPLETE", "INCOMPLETE",
    "INCOMPLETE_ITEMS", "INVALID_PATH", "JUST_ANSWER", "LINKED_FILE",
    "MODEL_ERROR", "NAMED", "NAMED_EARLIER", "NAME_DOCUMENTS", "NAME_ONE",
    "NAME_ONE_LIKE",
    "NONE_CHOSEN", "NOTHING_TO_REVISE", "NOT_A_CHOICE", "NOT_COMPLETED",
    "NOT_ELIGIBLE", "NOT_ENOUGH", "NOT_LINKED", "NOT_READABLE", "NOT_READ",
    "NOT_SELECTED", "NO_ANSWER",
    "NO_DOCUMENT", "NO_DOCUMENTS", "NO_DOCUMENTS_THERE", "NO_DOCUMENTS_YET",
    "NO_EARLIER_DOCUMENT",
    "NO_EVIDENCE", "NO_FITTING_PASSAGES", "NO_HEADLINE", "NO_NOTES",
    "NO_NUMBERS", "NO_PAPER", "NO_PASSAGES", "NO_RESULT",
    "NO_SOURCES_THERE", "NO_TEXT", "NO_TEXT_THERE", "NO_USABLE_NOTES",
    "NO_WORDS", "ONLY_DOCUMENT", "ONLY_SEARCHED", "OTHER_NUMBER",
    "OTHER_SPELLINGS", "OUTSIDE_SOURCES",
    "PARTS_OMITTED", "PARTS_UNREAD", "PASSAGES_READ", "POSSIBLE_FILES",
    "READING_COVERAGE", "READING_FAILED", "READING_PART", "READ_FILES",
    "READ_THEM", "REPEATED", "REPEATED_FROM_HERE",
    "REPEATED_THINKING", "SCANNED_ONLY", "SELECT_SOURCE", "SEVERAL_DOCUMENTS",
    "SEVERAL_FILES", "SOURCES_INCOMPLETE", "STILL_THINKING", "TEXT_KEPT",
    "THINKING_KEPT", "TOO_LONG", "UNCLEAR_SECOND", "UNKNOWN_DOCUMENT",
    "UNKNOWN_SOURCE", "WHY_UNAVAILABLE", "WITHOUT_TEXT",
]

# When a question does not tell which documents it means: first the reason,
# then what the user can do.
NO_EARLIER_DOCUMENT: Final[str] = "No unambiguous earlier document was found."
NO_DOCUMENTS_YET: Final[str] = "This project has no documents yet."
SEVERAL_DOCUMENTS: Final[str] = "Turn {number} concerns several documents."
UNKNOWN_DOCUMENT: Final[str] = (
    "Turn {number} names a document that could not be identified."
)
UNKNOWN_SOURCE: Final[str] = (
    "A named or described source could not be identified: {names}."
)
SEVERAL_FILES: Final[str] = "A source mention identifies multiple files."
NOT_SELECTED: Final[str] = "Source {names} is no longer selected."
NOT_ELIGIBLE: Final[str] = "Source {names} is not eligible for this operation."
OTHER_NUMBER: Final[str] = (
    "The earlier turn is about another number of documents."
)
UNCLEAR_SECOND: Final[str] = (
    "The comparison refers to a document that could not be identified."
)
NO_DOCUMENT: Final[str] = "The document is unspecified."
SELECT_SOURCE: Final[str] = "Re-select or name an available source."
NAME_ONE: Final[str] = "Please specify the exact relative filename."
POSSIBLE_FILES: Final[str] = "Possible files: {names}."
NAME_DOCUMENTS: Final[str] = "Please name the document(s) to use."
# When a request names files, but does not tell whether it needs what is in
# them: the question to the user, and its two buttons. The first one is for one
# file or for several.
READ_FILES: Final[str] = "Should I read {names} for this?"
READ_THEM: Final[tuple[str, str]] = ("Read it", "Read them")
JUST_ANSWER: Final[str] = "Just answer"
# When this kind of request never reads a file that it names, below the answer,
# for one file and for several.
NOT_READ: Final[tuple[str, str]] = (
    "{names} was not read: this kind of request only reads files with the "
    "role {roles}.",
    "{names} were not read: this kind of request only reads files with the "
    "role {roles}.",
)
# When a file no longer says what an earlier answer cites from it, below the
# next one, for one file and for several.
CHANGED_SINCE: Final[tuple[str, str]] = (
    "{names} has changed since the earlier answer.",
    "{names} have changed since the earlier answer.",
)
# When a question points back to a document of an earlier answer ("Who funded
# it?"), which does not answer it, and the answer comes from others. Below the
# answer, for one document and for several.
NOT_ENOUGH: Final[tuple[str, str]] = (
    "{names}, {reason}, does not seem to say this, so all files were "
    "searched.",
    "{names} do not seem to say this, so all files were searched.",
)
# When only this document was searched, and the answer tells that something is
# not stated. Another question with the words in quotation marks searches all.
ONLY_SEARCHED: Final[tuple[str, str]] = (
    "Only {names} was searched, {reason}. To search the others too, ask again "
    "with \"in all files\".",
    "Only {names} were searched. To search the others too, ask again with "
    "\"in all files\".",
)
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
    "The project has no document with text to choose from."
)
NOT_A_CHOICE: Final[str] = "The named file cannot be used for this request."
NO_PAPER: Final[str] = "The named file is a list of references, not a paper."

# When a tool finds nothing to read in the documents that the question
# means, or the user stops it.
NO_DOCUMENTS_THERE: Final[str] = (
    "The documents for this question have no text that can be searched."
)
NO_USABLE_NOTES: Final[str] = (
    "The model wrote no notes that can be used, so there is no answer."
)
CANCELLED: Final[str] = "Cancelled; no model calls were made."
NO_SOURCES_THERE: Final[str] = (
    "There are no files to search for this question."
)
NO_TEXT_THERE: Final[str] = (
    "The files for this question have no text that can be searched, so KíLín "
    "cannot tell whether the words are in them."
)
NO_PASSAGES: Final[str] = "The document has no text that can be read."
NO_FITTING_PASSAGES: Final[str] = (
    "Every passage is longer than the reading limit, so nothing was read."
)
# Behind an answer: files that a tool could not read.
NOT_READABLE: Final[str] = "No searchable text: {names}."

# When a tool looks for exact words.
# The same words with other spaces, hyphens or underscores, or with other
# capitals if these count, each of them with its number: "“peak level” (5),
# “peak-level” (2)".
OTHER_SPELLINGS: Final[str] = (
    "Other spellings, not counted here: {spellings}."
)
# The files that the question means.
SCANNED_ONLY: Final[str] = "Scanned only {names}, {reason}."
# How KíLín knows it.
NAMED: Final[str] = "named in the question"
# "The paper about BRAPH 2".
DESCRIBED: Final[str] = "described in the question"
NAMED_EARLIER: Final[str] = "named in turn {number}"
DISCUSSED_EARLIER: Final[str] = "the file discussed in turn {number}"
DISCUSSED_TOGETHER: Final[str] = "the files discussed in turn {number}"
ONLY_DOCUMENT: Final[str] = "the only document of the project"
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
    "No usable text was found in the requested documents, so this question "
    "cannot be answered from them. For example, a file is a scan without "
    "text. Please choose other documents."
)
# Documents with the files that are linked to them, such as a supplement.
GROUPS_INCOMPLETE: Final[str] = (
    "Not all documents were read: this answer uses {represented} of "
    "{requested}. A passage from a supplement does not mean that its paper "
    "was read."
)
PARTS_OMITTED: Final[str] = (
    "Some linked files were left out or could not be read."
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
READING_COVERAGE: Final[str] = "Reading coverage: {details}."
# Behind it, if only a part was read.
PARTS_UNREAD: Final[str] = (
    "What is missing here can still be in a part that was not read."
)
PASSAGES_READ: Final[str] = "{path}: {read} of {passages} passages read"
FILE_UNAVAILABLE: Final[str] = "{path}: {why}"
# In place of the path of a supplement.
LINKED_FILE: Final[str] = "{path} (linked file)"
# Why nothing of a file could be read.
WHY_UNAVAILABLE: Final[dict[str, str]] = {
    "unselected": "not selected",
    "unresolved": "not found",
    "unindexed": "no searchable text",
}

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
# Behind the part of an answer that stands before the repetition.
REPEATED_FROM_HERE: Final[str] = (
    "The model repeated itself from here on and was stopped, so this answer "
    "may be incomplete."
)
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
