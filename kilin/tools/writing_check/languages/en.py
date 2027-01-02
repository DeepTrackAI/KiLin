"""Recognize in English what to check in a text, and report it.

Key Features
------------
- The part to check: lines, a paragraph, a section, the abstract.
- A request to rewrite a sentence that an earlier check listed.
- Headings, captions and front matter of a paper.
- Words that a suggestion may not change: negations, hedges and claims.
- The answer and the report: the parts of a document, reasons, notes, titles.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.
Words in braces, such as ``{name}``, are filled in. A pair of texts is for one
thing and for several.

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
    "ABOUT_LENGTH", "ABSTRACT", "ABSTRACT_HEADING", "ABSTRACT_PART",
    "AFTER_THE", "ALL_FINDINGS", "ALL_LISTED", "ALL_OF_IT", "ASKS_STYLE",
    "BEFORE_HEADINGS", "BY_MODEL", "BY_RULES", "CANCELLED", "CANNOT_REWRITE",
    "CAPTION", "CHECKED", "CHECK_ANSWER", "CHECK_OF_FILE", "CHECK_OF_TEXT",
    "CHILD_FILES", "CLAIM_TERMS", "COLUMNS", "CUT_SHORT", "DEFINED_AGAIN",
    "DEFINED_LATER", "DETERMINER", "DROPPED", "DROPPED_COLUMNS",
    "DROPPED_REWRITE", "DROPPED_TEXT", "DROPPED_TITLE", "EXTRACTED_LINE",
    "FINDINGS", "FRONT_MATTER", "FUNCTION_WORDS", "GIVE_LINES", "HEDGE",
    "IN_QUESTION", "ITEM", "JOINING", "KEYWORDS", "KINDS", "LEVELS", "LINE",
    "LINES", "LINES_OF_TEXT", "LONG", "LONG_SENTENCE", "MAYBE_NAMES", "MORE",
    "NAMED_SECTION", "NAMES_ABSTRACT", "NAME_HEADING", "NEGATION", "NEW_WORDS",
    "NONE_SAFE", "NOT_CHECKED", "NOT_READABLE", "NOT_SECTIONS", "NO_ABSTRACT",
    "NO_CALL", "NO_DESCRIPTION", "NO_FINDINGS", "NO_PROSE", "NO_PROSE_AT",
    "NO_REWRITE", "NO_SECTION", "NO_SECTION_NUMBER", "OLD_TEXT",
    "ONE_FILE_ONLY", "ONE_LINE", "ONLY_IN_ABSTRACT", "ONLY_IN_CAPTION",
    "ONLY_IN_TEXT", "ORDER_CHANGED", "ORDINALS", "OTHERS_LISTED",
    "OTHER_SPELLING", "OTHER_TERM", "OWN_TEXT", "PART_CHECKED", "PART_OF",
    "PDF_HEADING_NAMES", "PLACEHOLDER", "PLACES", "POSITION",
    "POSITION_SECTION", "PROMOTIONAL", "PROMPTS_TOO_LONG", "PROMPT_TOO_LONG",
    "QUICK", "QUOTED_TEXT", "REASONS", "REPEAT_ALLOWED", "REPLY_NOT_READ",
    "REPORT_OF_FILE", "REPORT_OF_TEXT", "REWRITE", "REWRITING",
    "REWRITING_TEXT", "ROLE_WORDS", "SAVED", "SECTION", "SECTION_NUMBER",
    "SECTION_TITLE", "SENTENCE_END", "SEVERAL_SECTIONS", "SHOWN",
    "SKIPPED_WORDS", "SOME_LINES", "SUBJECT_CHANGED", "SUBJECT_SWAPPED",
    "TERM_NOT_USED", "TERM_REMOVED", "THE", "THE_DOCUMENT", "THE_PARAGRAPH",
    "TOO_FEW", "TOO_MANY_CALLS", "TWICE", "UNDEFINED", "UNDEFINED_COLUMNS",
    "VERIFY", "VERIFY_REWRITE", "WHICH_SECTION", "WHOLE_DOCUMENT",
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
# What stands in the checked text in place of a citation or a reference.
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
# Words that give a claim its direction or its verdict: "increased", "higher",
# "safe", "confirmed". A suggestion may not change them either.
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
# Small words that do not tell what a claim is about.
FUNCTION_WORDS: Final[frozenset[str]] = frozenset({
    "a", "an", "the", "and", "or", "but", "of", "for", "to", "from",
    "in", "on", "at", "by", "with", "as", "is", "are", "was", "were",
    "be", "been", "being", "it", "its", "that", "this", "these", "those",
    "which", "who", "whom", "we", "they", "their", "our", "has", "have",
    "had", "do", "does", "did",
})

# A list of keywords: "Keywords: nets, ice" or "Key words nets, ice", but not
# "Keywords were drawn". IEEE calls them index terms.
KEYWORDS: Final[re.Pattern[str]] = re.compile(
    r"^(?:key\s?words?|index terms)\b"
    rf"(?!\s+(?:{'|'.join(sorted(FUNCTION_WORDS))})\b)", re.IGNORECASE
)

# What a section is for, by a word in its title.
ROLE_WORDS: Final[dict[str, str]] = {
    "abstract": "abstract", "introduction": "introduction",
    "background": "background", "method": "methods", "material": "methods",
    "result": "results", "discussion": "discussion",
    "conclusion": "conclusions",
}
# The title of the section with the abstract.
ABSTRACT: Final[str] = "abstract"

# What the tool answers.

# The part of the document that is checked, as the answer calls it.
ALL_OF_IT: Final[str] = "the whole document"
QUOTED_TEXT: Final[str] = "the quoted text (line {line})"
OWN_TEXT: Final[str] = "the text in the question"
ONE_LINE: Final[str] = "line {number}"
SOME_LINES: Final[str] = "lines {start}–{end}"
# A section with a number, and one without.
SECTION: Final[str] = "section {number} {title}"
SECTION_TITLE: Final[str] = "section \"{title}\""
ABSTRACT_PART: Final[str] = "the abstract (line {line})"
THE_DOCUMENT: Final[str] = "the document"
# "The second paragraph" of the document or of a section.
THE_PARAGRAPH: Final[str] = "the {position}"
PART_OF: Final[str] = "{part} of {where}"

# When the message names a part that the document does not have, and what
# the user can write then.
TOO_FEW: Final[tuple[str, str]] = (
    "{where} has {number} paragraph.", "{where} has {number} paragraphs.")
NO_SECTION_NUMBER: Final[str] = "There is no section {number}."
NO_SECTION: Final[str] = "There is no section called “{name}”."
SEVERAL_SECTIONS: Final[str] = "Several sections match “{name}”."
WHICH_SECTION: Final[str] = "Which section should I check?"
NO_ABSTRACT: Final[str] = "I could not find the abstract."
GIVE_LINES: Final[str] = (
    "Quote the text to check, or give its lines, for example: check lines "
    "30-45 of {name}."
)
NAME_HEADING: Final[str] = (
    "The headings of {name} are: {headings}. Name one, for example: check the "
    "grammar of section {example}."
)

# When there is nothing to check.
NOT_READABLE: Final[str] = (
    "I could not read {name}. Please check that the file opens in another "
    "program, then ask again."
)
CHILD_FILES: Final[str] = (
    "{name} contains LaTeX child-file directives but no prose in this "
    "selected file. KíLín does not assemble multi-file manuscripts: select "
    "and check the indexed child .tex files individually."
)
NO_PROSE: Final[str] = "There is no prose to check in {part} of {name}."
NO_PROSE_AT: Final[str] = "Line {line} of {name} holds no prose to rewrite."

# The kinds of findings, in an answer and in the report.
LEVELS: Final[dict[str, str]] = {
    "grammar": "grammar",
    "consistency": "consistency",
    "style": "style",
}
# The reason of a finding that needs no model.
DEFINED_AGAIN: Final[str] = (
    "{short} is already defined (line {line}); use the acronym alone."
)
DEFINED_LATER: Final[str] = (
    "{short} is used before its definition (line {line}); define it here."
)
# The document explains it, but not in the part that is read here.
ONLY_IN_TEXT: Final[str] = (
    "{short} is explained only in the text (line {line}); spell it out here "
    "too."
)
ONLY_IN_ABSTRACT: Final[str] = (
    "{short} is explained only in the abstract (line {line}); define it here "
    "again."
)
ONLY_IN_CAPTION: Final[str] = (
    "{short} is explained only in a caption (line {line}); define it here."
)
OTHER_TERM: Final[str] = "the document mostly writes “{term}”."
# The spelling is US or UK.
OTHER_SPELLING: Final[str] = "the document uses {spelling} spelling."
PROMOTIONAL: Final[str] = "promotional; let the results show it, or remove it."
TWICE: Final[str] = "the word is written twice."

# Why a suggestion of the model is dropped, by the kind that the note counts,
# and how the note names the kind.
REASONS: Final[dict[str, str]] = {
    "context quoted": "it quotes the context, not the paragraph",
    "words not found": "the words are not in the paragraph",
    "no change": "nothing changes",
    "numbers changed": "it changes numbers",
    "citations changed": "it changes citations",
    "negations changed": "it changes a negation",
    "hedges changed": "it changes a hedge or modal verb",
    "claim terms changed": "it changes a claim-sensitive term",
    "words left out": "it is only a piece of the original",
}
KINDS: Final[dict[str, str]] = {
    "context quoted": "context quoted",
    "words not found": "words not found",
    "no change": "no change",
    "numbers changed": "numbers changed",
    "citations changed": "citations changed",
    "negations changed": "negations changed",
    "hedges changed": "hedges changed",
    "claim terms changed": "claim terms changed",
    "words left out": "words left out",
    "terms changed": "terms changed",
}
# Further reasons. The note counts them as "terms changed".
ORDER_CHANGED: Final[str] = (
    "it relocates a negation, hedge or claim-sensitive term"
)
SUBJECT_CHANGED: Final[str] = "it changes a scientific subject identifier"
SUBJECT_SWAPPED: Final[str] = (
    "it moves claim-sensitive language between subjects"
)
TERM_REMOVED: Final[str] = "it removes “{term}”"
TERM_NOT_USED: Final[str] = (
    "it writes “{term}”, which the document does not use"
)
CUT_SHORT: Final[str] = "it is cut short with an ellipsis"
NEW_WORDS: Final[str] = "it adds words the paragraph does not have: {words}"
# The note, and what the report has of them.
DROPPED: Final[tuple[str, str]] = (
    "1 suggested change was dropped ({reasons})",
    "{number} suggested changes were dropped ({reasons})",
)
OTHERS_LISTED: Final[str] = "the others are listed in the report"
ALL_LISTED: Final[str] = "they are listed in the report"

# How the check went.
# In an answer without findings: how much was checked, and how.
CHECKED: Final[tuple[str, str]] = (
    "Checked {number} paragraph ({words} words): {what}.",
    "Checked {number} paragraphs ({words} words): {what}.",
)
BY_RULES: Final[str] = "acronyms, terms, spelling and sentence length by rules"
BY_MODEL: Final[str] = "{levels} by the model; {rules}"
QUICK: Final[tuple[str, str]] = (
    "Quick version: grammar of the first paragraph of {total}.",
    "Quick version: grammar of the first {number} paragraphs of {total}.",
)
CANCELLED: Final[str] = (
    "The model checks were cancelled; only the checks done without the model "
    "are shown."
)
LINES_OF_TEXT: Final[str] = (
    "Line numbers refer to extracted text, not native PDF or Word document "
    "line numbers."
)
ONE_FILE_ONLY: Final[str] = (
    "Referenced LaTeX child files were not assembled; only this selected file "
    "was checked."
)
NO_DESCRIPTION: Final[str] = (
    "The optional document description was skipped: its prompt exceeded the "
    "size limit."
)
PROMPTS_TOO_LONG: Final[tuple[str, str]] = (
    "{number} model check was skipped because its prompt exceeded the "
    "configured size limit. No source text was truncated.",
    "{number} model checks were skipped because their prompts exceeded the "
    "configured size limit. No source text was truncated.",
)
TOO_MANY_CALLS: Final[tuple[str, str]] = (
    "{number} model check was not run because the limit of model calls "
    "({limit}) was reached.",
    "{number} model checks were not run because the limit of model calls "
    "({limit}) was reached.",
)
# What was left out, in the list of incomplete items.
NOT_CHECKED: Final[str] = "Unreviewed paragraphs or levels"
ITEM: Final[str] = "Paragraph at line {line} ({level})"
# Why such a paragraph was not checked, or not completely.
REPLY_NOT_READ: Final[str] = (
    "The model's reply could not be read, so findings may be missing here."
)
PROMPT_TOO_LONG: Final[str] = (
    "Prompt has {number} characters (limit {limit}); the model was not called "
    "and the text was not truncated."
)

# The answer in the chat. SHOWN above reads its lines again.
NO_FINDINGS: Final[str] = "No findings"
# "3 grammar, 1 style findings".
FINDINGS: Final[tuple[str, str]] = ("{counts} finding", "{counts} findings")
# In place of the title of a section.
BEFORE_HEADINGS: Final[str] = "Before the first heading"
# Where a finding is, if not in a line of the file.
IN_QUESTION: Final[str] = "question text"
EXTRACTED_LINE: Final[str] = "extracted-text line {number}"
MORE: Final[str] = "… and {number} more in the report."
# The list of acronyms for which the document has no definition, in the answer
# and in the report, and what the user can do with one or several of them.
UNDEFINED: Final[str] = "No definition found"
MAYBE_NAMES: Final[tuple[str, str]] = (
    "It may be a name; check whether your readers know it.",
    "Some may be names; check which ones your readers know.",
)
VERIFY: Final[str] = (
    "Suggested edits require author verification for scientific meaning."
)
SAVED: Final[str] = "The full report is saved as `{name}` in outputs/."

# The report.
REPORT_OF_TEXT: Final[str] = "# Writing check: text supplied in the question"
REPORT_OF_FILE: Final[str] = "# Writing check: {name}"
PART_CHECKED: Final[str] = "Checked: {part}. {findings}."
# The title of a table, if the document has no sections.
ALL_FINDINGS: Final[str] = "Findings"
# The columns of the tables. The first one tells which lines are counted.
PLACES: Final[dict[str, str]] = {
    "question": "Question line",
    "extracted": "Extracted-text line",
    "file": "Line",
}
COLUMNS: Final[str] = "Level | Original | Suggestion | Reason"
UNDEFINED_COLUMNS: Final[str] = "Acronyms | Sentence"
DROPPED_COLUMNS: Final[str] = "Level | Original | Suggestion | Why dropped"
DROPPED_TITLE: Final[str] = "Dropped suggestions"
DROPPED_TEXT: Final[str] = (
    "Suggestions the model made that were not kept. The line is the "
    "paragraph's first line."
)

# The rewrite of a line.
REWRITING: Final[str] = "**Rewriting line {line} of {name}**"
REWRITING_TEXT: Final[str] = (
    "**Rewriting extracted-text line {line} of {name}**"
)
OLD_TEXT: Final[str] = "Text: “{text}”"
NO_CALL: Final[str] = "The model call failed; no rewrite was produced."
NONE_SAFE: Final[str] = "No rewrite passed the automated safeguards."
NO_REWRITE: Final[str] = "The model gave no rewrite."
CANNOT_REWRITE: Final[str] = "Cannot rewrite line {line}: {why}"
DROPPED_REWRITE: Final[str] = "Dropped: “{text}” ({why})."
VERIFY_REWRITE: Final[str] = (
    "Verify that each rewrite preserves the scientific meaning before using "
    "it."
)
