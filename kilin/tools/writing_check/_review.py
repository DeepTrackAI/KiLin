"""Check the grammar and style of one paragraph with the model.

Private to ``writing_check``. Each paragraph is sent to the answering
model on its own, once for grammar and, when asked, once for style, with
what the model needs to judge it:

1. **The document**: its card (title, venue, aim, methods, findings), or
   when it has none a short brief written by one model call from its
   abstract, introduction and headings.
2. **The glossary** from the code checks: the authors' acronyms, preferred
   terms and spelling, which the model must keep.
3. **The section** and what it is for ("methods: what was done, usually
   in the past tense").
4. **The paragraph**, with the sentence before and the sentence after it.

The model answers with blocks of ORIGINAL, SUGGESTION and REASON. These
labels are read in a slightly different form too, such as "**Original:**" or
"SUGGESTED:". A reply that cannot be read completely is asked for once more;
if this does not help, the paragraph is reported as not checked.

Every finding is checked before it is kept: the original words must be in the
paragraph, and the suggestion must keep its numbers, negations,
citation placeholders and author-year citations ("(Smith et al., 2020)"),
and the glossary's acronyms and terms. A finding
that fails is dropped, not reported, so invented errors do not reach the
user.

Key Features
------------

- **One paragraph per call**

    The prompt stays small whatever the document's length.

- **Checked suggestions**

    Obvious high-risk edits are rejected before a suggestion is shown;
    semantic equivalence cannot be established by these checks alone.

Module Structure
----------------

- ``document_context``, ``brief_prompt`` and ``document_brief``

    What every call is told about the document.

- ``paragraph_prompt`` and ``neighbours``

    One paragraph's prompt with its context.

- ``parse_findings`` and ``repeat_prompt``

    The findings in the reply, and the prompt that asks once more for a
    reply that could not be read.

- ``trim_change``

    A change cut to the words it changes.

- ``locate``, ``rejection``, ``CONTEXT_QUOTED`` and ``meaning_change``

    The paragraph's own words for a quote, why a suggested change cannot
    be kept, and the changes of meaning no suggestion may make.

- ``Dropped``

    A suggested change that was not kept, and why.

- ``review_paragraph``

    Check one paragraph at one level, with the model.

Examples
--------
>>> from kilin.tools.writing_check._review import parse_findings
>>> parse_findings("ORIGINAL: the data shows\\nSUGGESTION: the data show\\n"
...                "REASON: plural")
([('the data shows', 'the data show', 'plural')], True)

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Final

from kilin._model_completion import IncompleteModelResponse, strip_thinking
from kilin.languages import MESSAGES
from kilin.tools._shared.author_year import find_markers
from ._checks import (
    LEVEL_GRAMMAR,
    LEVEL_STYLE,
    Finding,
    Glossary,
    make_finding,
    sentences,
)
from ._document import Document
from .languages import DOCUMENTS as _PAPER, MESSAGES as _WORDS

__all__ = [
    "CONTEXT_QUOTED",
    "Dropped",
    "brief_prompt",
    "document_brief",
    "document_context",
    "locate",
    "meaning_change",
    "neighbours",
    "paragraph_prompt",
    "parse_findings",
    "rejection",
    "repeat_prompt",
    "review_paragraph",
    "trim_change",
]

_TEXTS: Final = MESSAGES.incomplete_answers

# Why a suggestion quoting the context, not the paragraph, is dropped.
CONTEXT_QUOTED: Final[str] = _WORDS.REASONS["context quoted"]

# Card fields shown to the model, in order, each cut to a length.
_CARD_FIELDS: Final[tuple[str, ...]] = (
    "title", "venue", "aim", "methods", "findings",
)
_FIELD_CHARACTERS: Final[int] = 300
# Text from the document given to the brief call.
_BRIEF_CHARACTERS: Final[int] = 4000
# Style suggestions asked for, at most, per paragraph.
_STYLE_MAX: Final[int] = 5
# Surrounding sentences are optional context, not text being checked.
_NEIGHBOUR_MAX_CHARACTERS: Final[int] = 500
# What each kind of section is for, as the prompt says it.
_ROLES: Final[dict[str, str]] = {
    "abstract": "abstract: the whole work in brief",
    "introduction": "introduction: background in the present tense, the aim "
    "of this work",
    "background": "background: established knowledge, present tense",
    "methods": "methods: what was done, usually in the past tense",
    "results": "results: what was found, past tense, without "
    "interpretation",
    "discussion": "discussion: interpretation and limitations",
    "conclusions": "conclusions: what the work shows",
}
# The lines in which the model writes a change.
_FORM: Final[str] = (
    "ORIGINAL: <the shortest exact words from the paragraph that need the "
    "change, a few words, not the whole sentence>\n"
    "SUGGESTION: <those words changed>\n"
    "REASON: <a few words, on one line>"
)
# The beginning of such a line, also as "**Original:**", "2. ORIGINAL:",
# "- SUGGESTED:" or "REASON 1:". Any other label is not guessed.
_LABEL: Final[re.Pattern[str]] = re.compile(
    r"^[^\w\n]*(?:\d+[.)][^\w\n]*)?(ORIGINAL|SUGGEST|REASON)[A-Z]*"
    r"[^\w\n:：\"]*(?:\d+[^\w\n:：\"]*)?[:：]\**",
    re.IGNORECASE | re.MULTILINE,
)
# The initials of the labels of a change.
_CHANGE: Final[str] = "OSR"
# Nothing needs changing: "None.", or NONE behind an explanation.
_NONE: Final[re.Pattern[str]] = re.compile(r"\A[\W_]*(?i:none)\b|\bNONE\b")
# NONE in a place of the form.
_ONLY_NONE: Final[re.Pattern[str]] = re.compile(r"\W*none\W*", re.IGNORECASE)
_ARROW: Final[re.Pattern[str]] = re.compile("→|->")
# What a model puts around its words: quotation marks of several languages,
# the sign of code, and the brackets of the form.
_MARKS: Final[str] = "\"'“”„‘’‚«»`<>"
_NUMBER: Final[re.Pattern[str]] = re.compile(r"\d+(?:[.,]\d+)*")
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+")
# Unchanged content words anchor sensitive claims to their subjects.
# Grammar and style may change function words without moving these anchors.
_ANCHOR_WORD: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
# Common scientific subject identifiers: A/B, strain A1, GPU, SPT.
_SUBJECT_ID: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z][0-9]*|[A-Z]{2,}[A-Z0-9]*)"
    r"(?![A-Za-z0-9])"
)
# Words of shared context kept on each side of a trimmed change.
_TRIM_CONTEXT: Final[int] = 2
_WORD: Final[re.Pattern[str]] = re.compile(r"\w+(?:[-']\w+)*")
# A suggestion with so many words less can be a piece of the original.
_WORDS_LEFT_OUT: Final[int] = 3
# Characters a model may write differently when it quotes the text; each
# is replaced by one character, so positions are kept.
_SAME: Final[dict[int, str]] = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "′": "'", "“": '"', "”": '"', "„": '"',
    "″": '"', "–": "-", "—": "-", "‐": "-", "‑": "-", "−": "-",
    "\u00a0": " ",
})
# Ends a model may add to a quote: a full stop, a comma, an ellipsis.
_QUOTE_ENDS: Final[re.Pattern[str]] = re.compile(r"^(?:\.\.\.|…)\s*|"
                                                r"\s*(?:\.\.\.|…|[.,;:])$")


@dataclass(frozen=True, slots=True)
class Dropped:
    """A suggested change that was not kept.

    Attributes
    ----------
    original: str
        The words the model quoted.
    suggestion: str
        The words it suggested.
    why: str
        Why it was dropped (``rejection``).

    """

    original: str
    suggestion: str
    why: str


def document_context(
    card: Mapping[str, str] | None, brief: str, glossary: Glossary
) -> str:
    """Return what every paragraph call is told about the document.

    Parameters
    ----------
    card: Mapping[str, str] | None
        The document's card fields (``ToolContext.card``), or None.
    brief: str
        A brief of the document, used without a card.
    glossary: Glossary
        The code checks' glossary.

    Returns
    -------
    str
        Lines naming the document (card fields, each cut short, or the
        brief) and the glossary; ``""`` when there is nothing to say.

    """

    lines = []
    if card:
        for name in _CARD_FIELDS:
            value = " ".join(str(card.get(name, "")).split())
            if value:
                lines.append(f"{name.capitalize()}: "
                             f"{value[:_FIELD_CHARACTERS]}")
    elif brief:
        lines.append(f"About the document: {brief}")
    described = glossary.describe()
    if described:
        lines.append(described)
    return "\n".join(lines)


def brief_prompt(document: Document) -> tuple[str, str]:
    """Return the prompts for a brief of a document without a card.

    Parameters
    ----------
    document: Document
        The document.

    Returns
    -------
    tuple[str, str]
        System and user prompt asking for two or three sentences on the
        field, the kind of document and its aim, from its headings and
        first paragraphs.

    """

    headings = "; ".join(
        f"{section.number} {section.title}".strip()
        for section in document.sections
    )
    opening = ""
    for paragraph in document.paragraphs:
        if len(opening) >= _BRIEF_CHARACTERS:
            break
        opening += paragraph.text + "\n"
    system = "You describe documents briefly and factually."
    user = (
        f"Headings: {headings or 'none'}\n\nBeginning of the document:\n"
        f"{opening[:_BRIEF_CHARACTERS]}\n\nIn two or three sentences, "
        "say what field this document is in, what kind of document it is "
        "(for example a research article or a thesis chapter), and what "
        "it is about. Write only those sentences."
    )
    return system, user


def document_brief(
    document: Document, ask_model: Callable[[str, str, int | None], str]
) -> str:
    """Return a brief of a document, written by one model call.

    Parameters
    ----------
    document: Document
        The document.
    ask_model: Callable[[str, str, int | None], str]
        The answering model.

    Returns
    -------
    str
        The brief on one line, or ``""`` when the call fails: the checks
        then go on without it.

    """

    try:
        reply = ask_model(*brief_prompt(document), None)
    except Exception:  # Without a brief, the paragraphs are still checked.
        return ""
    return " ".join(strip_thinking(reply).split())


def paragraph_prompt(
    level: str,
    document: Document,
    index: int,
    context: str,
) -> tuple[str, str]:
    """Return the prompts that check one paragraph at one level.

    Parameters
    ----------
    level: str
        ``grammar`` or ``style``.
    document: Document
        The document.
    index: int
        The paragraph.
    context: str
        ``document_context``.

    Returns
    -------
    tuple[str, str]
        System and user prompt: the document, its section and role, the
        sentences around the paragraph, and the instructions for the
        level, asking for ORIGINAL, SUGGESTION and REASON blocks or NONE.

    """

    paragraph = document.paragraphs[index]
    section = ""
    if paragraph.section is not None:
        found = document.sections[paragraph.section]
        section = f"{found.number} {found.title}".strip()
        role = _role(found.title)
        if role:
            section += f" ({role})"
    before, after = neighbours(document, index)
    if level == LEVEL_GRAMMAR:
        system = (
            "You are a careful copy editor of scientific writing. You "
            "correct only clear errors; you never rewrite for taste."
        )
        task = (
            "Find the grammar errors in the paragraph: agreement, verb "
            "forms, wrong tense, articles, prepositions, punctuation, "
            "spelling, missing or extra words. Do not report style or "
            "wording choices, and never replace a correct word with "
            "another."
        )
    else:
        system = (
            "You are an experienced editor of scientific writing. You "
            "suggest few changes, each clearly improving the text."
        )
        task = (
            "Suggest at most "
            f"{_STYLE_MAX} changes, and only where a reader would "
            "stumble: a wordy phrase, an ambiguous reference (\"it\", "
            "\"this\"), an awkward or hard-to-follow construction. Give "
            "the most useful first; suggesting nothing is often right. "
            "Never replace a correct word with a synonym or to sound more "
            "formal, never add, remove or soften a claim, a hedge "
            "(\"virtually\", \"approximately\") or a modal verb "
            "(\"would\", \"could\", \"may\"), and do not report grammar "
            "errors."
        )
    parts = []
    if context:
        parts.append(f"The document:\n{context}")
    if section:
        parts.append(f"Section: {section}")
    if before or after:
        lines = ["Context, for reference only (do not check or quote it):"]
        if before:
            lines.append(f"Sentence before the paragraph: {before}")
        if after:
            lines.append(f"Sentence after the paragraph: {after}")
        parts.append("\n".join(lines))
    parts.append(
        f'Paragraph to check:\n"""\n{paragraph.text}\n"""'
    )
    if paragraph.caption:
        parts.append(
            "The paragraph is a figure or table caption. A single letter "
            "such as a, b or c before a capital starts the description of "
            "a panel: keep these letters as written. A panel's description "
            "may be a phrase without a verb, as usual in captions: do not "
            "report that."
        )
    parts.append(
        f"{task} Check only the paragraph between the triple quotes. "
        "Keep the authors' acronyms, terms and spelling, field "
        "terminology and names in the software, numbers, and the "
        "placeholders [cite], [author], [year] and (ref), and citations "
        "such as (Smith et al., 2020).\n\nFor each "
        f"change, write exactly:\n{_FORM}\n\nWrite NONE if nothing "
        "needs changing."
    )
    return system, "\n\n".join(parts)


def neighbours(document: Document, index: int) -> tuple[str, str]:
    """Return the sentences around a paragraph, given as context.

    Parameters
    ----------
    document: Document
        The document.
    index: int
        The paragraph.

    Returns
    -------
    tuple[str, str]
        The last sentence of the paragraph before and the first sentence
        of the paragraph after, ``""`` where there is none. A sentence of
        more than ``_NEIGHBOUR_MAX_CHARACTERS`` characters is cut and marked
        as abbreviated.

    """

    before = (
        _SENTENCE_END.split(document.paragraphs[index - 1].text)[-1]
        if index > 0 else ""
    )
    after = (
        _SENTENCE_END.split(document.paragraphs[index + 1].text)[0]
        if index + 1 < len(document.paragraphs) else ""
    )
    if len(before) > _NEIGHBOUR_MAX_CHARACTERS:
        before = (
            "[context abbreviated] "
            + before[-_NEIGHBOUR_MAX_CHARACTERS:]
        )
    if len(after) > _NEIGHBOUR_MAX_CHARACTERS:
        after = (
            after[:_NEIGHBOUR_MAX_CHARACTERS]
            + " [context abbreviated]"
        )
    return before, after


def trim_change(words: str, suggestion: str) -> tuple[str, str, int]:
    """Return a change cut to its changed words, with a little context.

    Parameters
    ----------
    words: str
        The paragraph's words the change replaces.
    suggestion: str
        The suggested words.

    Returns
    -------
    tuple[str, str, int]
        The original and suggested words without the words they share
        at the start and the end, keeping up to two of those words on
        each side for context, and how many characters were cut from the
        start of the original.

    """

    old, new = words.split(), suggestion.split()
    start = 0
    while start < min(len(old), len(new)) and old[start] == new[start]:
        start += 1
    end = 0
    while (
        end < min(len(old), len(new)) - start
        and old[-1 - end] == new[-1 - end]
    ):
        end += 1
    keep_start = max(0, start - _TRIM_CONTEXT)
    keep_end = max(0, end - _TRIM_CONTEXT)
    original = " ".join(old[keep_start:len(old) - keep_end])
    changed = " ".join(new[keep_start:len(new) - keep_end])
    cut = len(" ".join(old[:keep_start])) + (1 if keep_start else 0)
    return original, changed, cut


def _role(title: str) -> str:
    """Return what a section is for, from its title.

    Parameters
    ----------
    title: str
        The section's title.

    Returns
    -------
    str
        A short description, or ``""`` for a title of no known kind.

    """

    folded = title.casefold()
    for word, role in _PAPER.ROLE_WORDS.items():
        if word in folded:
            return _ROLES[role]
    return ""


def parse_findings(
    reply: str, paragraph: str = ""
) -> tuple[list[tuple[str, str, str]], bool]:
    """Return the changes a model reply suggests, and whether it was read.

    Parameters
    ----------
    reply: str
        The model's reply.
    paragraph: str, optional
        The text that was checked. Signs of bold type in the reply are the
        model's own, unless this text has such signs too. Defaults to
        ``""``.

    Returns
    -------
    tuple[list[tuple[str, str, str]], bool]
        Original words, suggestion and reason of each complete block, with
        surrounding quotation marks removed (``_unquoted``) and the reason
        cut to its first line (a NONE the model adds after it is not part
        of it). A block with NONE for both the words and the suggestion
        asks for no change.
        And True when the reply was read completely: there is such a block,
        or the reply is NONE, and no other label has words behind it.

    """

    text = strip_thinking(reply)
    if "**" not in paragraph:
        text = text.replace("**", "")
    _, *parts = _LABEL.split(text)
    labels = "".join(label[0].upper() for label in parts[::2])
    texts = parts[1::2]
    complete = _CHANGE in labels or _NONE.search(text) is not None
    found = []
    for block in re.finditer(_CHANGE, labels):
        place = slice(*block.span())
        original, suggestion, reason = texts[place]
        texts[place] = [""] * len(_CHANGE)
        reason = reason.strip().split("\n", 1)[0]
        reason = re.sub(r"\s*\bNONE\s*$", "", reason)
        original, suggestion = _unquoted(original), _unquoted(suggestion)
        if _ONLY_NONE.fullmatch(original) and _ONLY_NONE.fullmatch(suggestion):
            continue
        # "a owl → an owl" is a note about the change, not the new wording.
        note = _ARROW.search(suggestion) and not _ARROW.search(original)
        if original and not note:
            found.append((original, suggestion,
                          _unquoted(reason, only_pair=True)))
        else:
            complete = False
    # What is left has the label of no change. A heading has no words there.
    if re.search(r"\w", "".join(texts)):
        complete = False
    return found, complete


def repeat_prompt(paragraph: str, reply: str) -> str:
    """Return the prompt that asks once more for the changes in a reply.

    The same prompt again would mostly get the same reply. So the model gets
    its reply as notes, which only have to be written in the right form.

    Parameters
    ----------
    paragraph: str
        The paragraph's readable text.
    reply: str
        The reply that could not be read.

    Returns
    -------
    str
        The user prompt, for the same system prompt as before.

    """

    return (
        f'Paragraph:\n"""\n{paragraph}\n"""\n\n'
        f'Notes on this paragraph:\n"""\n{reply}\n"""\n\n'
        "The notes do not have the form that is needed. For each change that "
        f"they ask for, write exactly:\n{_FORM}\n\n"
        "Add no other changes. Write NONE if the notes ask for no change."
    )


def _unquoted(text: str, *, only_pair: bool = False) -> str:
    """Return text on one line, without surrounding quotation marks.

    Parameters
    ----------
    text: str
        A field of a reply.
    only_pair: bool, optional
        Whether marks that stand inside as well are kept: in '"bark" does
        not agree with "dog"' the outer ones belong to two words. Defaults
        to False.

    Returns
    -------
    str
        The text with spaces collapsed and outer quotes removed, also the
        signs of code and the brackets of the form.

    """

    text = " ".join(text.split())
    while len(text) >= 2 and text[0] in _MARKS and text[-1] in _MARKS:
        inner = text[1:-1]
        if only_pair and (text[0] in inner or text[-1] in inner):
            break
        text = inner.strip()
    return text


def _comparable(text: str) -> str:
    """Return text with quotes, dashes and case made alike.

    Parameters
    ----------
    text: str
        Text with single spaces.

    Returns
    -------
    str
        The same length of text: curly quotes straight, dashes as "-",
        letters in lower case where that keeps the length.

    """

    text = text.translate(_SAME)
    lowered = text.lower()
    return lowered if len(lowered) == len(text) else text


def locate(original: str, paragraph: str) -> tuple[str, int] | None:
    """Return the paragraph's own words for a quote, and where they are.

    Parameters
    ----------
    original: str
        The words the model quotes.
    paragraph: str
        The paragraph's readable text.

    Returns
    -------
    tuple[str, int] | None
        The words as the paragraph writes them and their position, found
        with spaces, quotation marks, dashes and case ignored, and without
        a full stop, comma or ellipsis the model added at either end; None
        when the words are not in the paragraph as whole words (a quote
        cut inside a word, "statisti" for "statistical", is not).

    """

    text = " ".join(paragraph.split())
    comparable = _comparable(text)
    quote = " ".join(original.split())
    for candidate in (quote, _QUOTE_ENDS.sub("", quote).strip()):
        if not candidate:
            continue
        wanted = _comparable(candidate)
        where = comparable.find(wanted)
        while where >= 0:
            end = where + len(candidate)
            if not (
                candidate[0].isalnum() and where
                and text[where - 1].isalnum()
                or candidate[-1].isalnum() and end < len(text)
                and text[end].isalnum()
            ):
                return text[where:end], where
            where = comparable.find(wanted, where + 1)
    return None


def rejection(
    level: str,
    original: str,
    suggestion: str,
    paragraph: str,
    glossary: Glossary,
) -> str:
    """Return why a suggested change cannot be kept, or ``""``.

    Parameters
    ----------
    level: str
        ``grammar`` or ``style``.
    original: str
        The words the model quotes.
    suggestion: str
        The words it suggests.
    paragraph: str
        The paragraph's readable text.
    glossary: Glossary
        The code checks' glossary.

    Returns
    -------
    str
        ``""`` when the change can be kept; otherwise the first reason it
        cannot: the words are not in the paragraph (``locate``), nothing
        changes, or the suggestion changes numbers, negations, citation
        placeholders or author-year citations, a hedge or modal verb
        ("virtually", "would"), a defined acronym or a preferred term,
        brings back a form the document does not use, or is only a piece of
        the words (``_is_piece``). The suggestion is compared with the
        paragraph's own words.

    """

    found = locate(original, paragraph)
    if found is None:
        return _WORDS.REASONS["words not found"]
    original = found[0]
    if " ".join(suggestion.split()) == original:
        return _WORDS.REASONS["no change"]
    why = meaning_change(original, suggestion, glossary)
    if not why and _is_piece(level, original, suggestion):
        return _WORDS.REASONS["words left out"]
    return why


def _is_piece(level: str, original: str, suggestion: str) -> bool:
    """Tell whether a suggestion is only a piece of what it would replace.

    A model can quote a whole sentence and suggest only the words with the
    error, or those that are right. Whoever takes this over loses the rest.
    A shorter wording is no such piece, so the two checks differ.

    Parameters
    ----------
    level: str
        ``grammar`` or ``style``.
    original: str
        The paragraph's words.
    suggestion: str
        The suggested words.

    Returns
    -------
    bool
        True when the suggestion is a run of the original words, at least
        three words shorter, and leaves out what it should not. A grammar
        check may remove a repetition, but no word with a content that is
        then gone. A style check may shorten the beginning or the end, but
        not both, so that a middle is left.

    """

    old, new = (
        _WORD.findall(_comparable(text)) for text in (original, suggestion)
    )
    size = len(new)
    if not new or len(old) - size < _WORDS_LEFT_OUT or not any(
        old[start:start + size] == new for start in range(len(old))
    ):
        return False
    if level == LEVEL_STYLE:
        return new not in (old[:size], old[-size:])
    return bool(set(old) - set(new) - _PAPER.FUNCTION_WORDS)


def _cited_works(text: str) -> Counter[tuple[str, str, int, str, str]]:
    """Return the works the author-year citations of a text cite.

    Parameters
    ----------
    text: str
        Words of a paragraph, or a suggestion.

    Returns
    -------
    Counter[tuple[str, str, int, str, str]]
        Each cited work's first and second author, author count, year and
        suffix, counted; so "(Smith et al., 2020)" and "Smith et al.
        (2020)" cite the same work, and a changed name or a dropped
        citation differ.

    """

    return Counter(
        (work.first, work.second, work.authors, work.year, work.suffix)
        for marker in find_markers(text)
        for work in marker.works
    )


def meaning_change(original: str, changed: str, glossary: Glossary) -> str:
    """Return how changed words alter the meaning, or ``""``.

    Parameters
    ----------
    original: str
        The words as the document writes them.
    changed: str
        The words as suggested.
    glossary: Glossary
        The code checks' glossary.

    Returns
    -------
    str
        ``""`` when none of the rules finds a change; the meaning can still
        differ. Otherwise the first change found: of citations
        (placeholders, or the works that author-year citations cite),
        numbers, negations, claim terms or hedges, of their order or their
        subjects (``_claims_moved``), or of an acronym or a preferred term.
        A new order of a sentence without such a claim is no change.

    """

    # Citations first: a dropped "(Smith 2020)" also drops a number.
    if _cited_works(original) != _cited_works(changed):
        return _WORDS.REASONS["citations changed"]
    for pattern, kind in (
        (_NUMBER, "numbers changed"),
        (_PAPER.PLACEHOLDER, "citations changed"),
        (_PAPER.NEGATION, "negations changed"),
        (_PAPER.CLAIM_TERMS, "claim terms changed"),
        (_PAPER.HEDGE, "hedges changed"),
    ):
        before, after = (
            Counter(word.casefold() for word in pattern.findall(text))
            for text in (original, changed)
        )
        if before != after:
            return _WORDS.REASONS[kind]
    if _protected_order(original):
        # A text can have another order in a sentence without a claim.
        moved = _claims_moved([(original, changed)]) and _claims_moved(
            _sentence_pairs(original, changed)
        )
        if moved:
            return moved
    kept = [*glossary.acronyms, *set(glossary.terms.values())]
    for term in kept:
        pattern = rf"(?<![\w-]){re.escape(term)}(?![\w-])"
        if re.search(pattern, original, re.IGNORECASE) and not re.search(
            pattern, changed, re.IGNORECASE
        ):
            return _WORDS.TERM_REMOVED.format(term=term)
    for form in glossary.terms:
        pattern = rf"(?<![\w-]){re.escape(form)}(?![\w-])"
        if re.search(pattern, changed, re.IGNORECASE):
            return _WORDS.TERM_NOT_USED.format(term=form)
    return ""


def _protected_order(text: str) -> tuple[str, ...]:
    """Return the ordered negations, hedges and claim-sensitive terms.

    Parameters
    ----------
    text: str
        Original or proposed wording.

    Returns
    -------
    tuple[str, ...]
        Protected expressions in reading order, ignoring case.

    """

    found = [
        (match.start(), match.group(0).casefold())
        for pattern in (_PAPER.NEGATION, _PAPER.HEDGE, _PAPER.CLAIM_TERMS)
        for match in pattern.finditer(text)
    ]
    return tuple(word for _, word in sorted(found))


def _sentence_pairs(original: str, changed: str) -> list[tuple[str, str]]:
    """Return each sentence with its new wording.

    Parameters
    ----------
    original: str
        Wording before the edit.
    changed: str
        Wording after the edit.

    Returns
    -------
    list[tuple[str, str]]
        The sentences in their order, without an article at their
        beginning (``_without_article``); the two whole texts when they
        have different numbers of sentences.

    """

    old, new = (
        [_without_article(sentence) for _, sentence in sentences(text)]
        for text in (original, changed)
    )
    return list(zip(old, new)) if len(old) == len(new) else [
        (original, changed)
    ]


def _without_article(sentence: str) -> str:
    """Return a sentence without an article that looks like a subject.

    Parameters
    ----------
    sentence: str
        A sentence.

    Returns
    -------
    str
        The sentence without an "A" at its beginning, unless a small word
        follows: "A drake was" has an article, "A was" and "A and B" name
        treatment A.

    """

    first, _, rest = sentence.partition(" ")
    small = _PAPER.FUNCTION_WORDS
    if (
        len(first) == 1 and first.casefold() in small
        and rest.partition(" ")[0].casefold() not in small
    ):
        return rest
    return sentence


def _claims_moved(pairs: Sequence[tuple[str, str]]) -> str:
    """Return how the claims of a text got another place, or ``""``.

    Parameters
    ----------
    pairs: Sequence[tuple[str, str]]
        The parts of the text, each with its new wording.

    Returns
    -------
    str
        ``""`` when each part has the same negations, hedges and claim
        terms and the same subject identifiers in the same order, and a
        part with such a claim keeps its content words in their order.
        Words that only one of the two texts has do not count; those of
        another part do, so that no claim gets a subject from there.

    """

    old, new = (
        {word for pair in pairs for word in _anchors(pair[side])}
        for side in (0, 1)
    )
    for before, after in pairs:
        claims = _protected_order(before)
        if claims != _protected_order(after):
            return _WORDS.ORDER_CHANGED
        if _SUBJECT_ID.findall(before) != _SUBJECT_ID.findall(after):
            return _WORDS.SUBJECT_CHANGED
        if claims and (
            [word for word in _anchors(before) if word in new]
            != [word for word in _anchors(after) if word in old]
        ):
            return _WORDS.SUBJECT_SWAPPED
    return ""


def _anchors(text: str) -> list[str]:
    """Return the words that tell what a statement is about.

    Parameters
    ----------
    text: str
        Words of a passage.

    Returns
    -------
    list[str]
        The content words in reading order, ignoring case. Uppercase
        single-letter identifiers such as treatment A are kept.

    """

    return [
        word.casefold() for word in _ANCHOR_WORD.findall(text)
        if word.casefold() not in _PAPER.FUNCTION_WORDS
        or (len(word) == 1 and word.isupper())
    ]


def review_paragraph(
    level: str,
    document: Document,
    index: int,
    context: str,
    glossary: Glossary,
    ask_model: Callable[[str, str, int | None], str],
) -> tuple[list[Finding], list[Dropped], str]:
    """Check one paragraph at one level with the model.

    Parameters
    ----------
    level: str
        ``grammar`` or ``style``.
    document: Document
        The document.
    index: int
        The paragraph.
    context: str
        ``document_context``.
    glossary: Glossary
        The code checks' glossary.
    ask_model: Callable[[str, str, int | None], str]
        The answering model (``ToolContext.ask_model``).

    Returns
    -------
    tuple[list[Finding], list[Dropped], str]
        The kept findings (level ``grammar`` or ``style``, check
        ``model``, quoting the paragraph's own words, cut to the changed
        words by ``trim_change``), the suggestions dropped by
        ``rejection`` with the reason (``CONTEXT_QUOTED`` for words from
        the surrounding sentences), and why the check is not complete
        (``""`` when it is): the call failed, or its reply could not be
        read, also when the model was asked once more. This is reported,
        not fatal; what could be read is kept.

    """

    system, user = paragraph_prompt(level, document, index, context)
    try:
        reply = ask_model(system, user, None)
    except IncompleteModelResponse as error:
        return [], [], _TEXTS.NOT_COMPLETED.format(
            reason=error.reason, error=error)
    except Exception as error:  # A failed call is reported, not fatal.
        return [], [], _TEXTS.MODEL_ERROR.format(error=error)
    text = document.paragraphs[index].text
    found, complete = parse_findings(reply, text)
    if not complete:
        again, complete = _ask_again(system, text, reply, ask_model)
        known = {change[:2] for change in found}
        found += [change for change in again if change[:2] not in known]
    if level == LEVEL_STYLE:
        found = found[:_STYLE_MAX]
    context_text = " ".join(neighbours(document, index))
    kept: list[Finding] = []
    dropped: list[Dropped] = []
    for original, suggestion, reason in found:
        why = rejection(level, original, suggestion, text, glossary)
        located = locate(original, text)
        if located is None and locate(original, context_text) is not None:
            why = CONTEXT_QUOTED
        if why or located is None:
            dropped.append(Dropped(original, suggestion, why))
            continue
        words, offset = located
        words, suggestion, cut = trim_change(words, suggestion)
        kept.append(make_finding(
            document.paragraphs, index, level, "model", words,
            suggestion, reason, offset + cut,
        ))
    return kept, dropped, "" if complete else _WORDS.REPLY_NOT_READ


def _ask_again(
    system: str,
    paragraph: str,
    reply: str,
    ask_model: Callable[[str, str, int | None], str],
) -> tuple[list[tuple[str, str, str]], bool]:
    """Ask once more for the changes of a reply that could not be read.

    Parameters
    ----------
    system: str
        The system prompt of the first request.
    paragraph: str
        The paragraph's readable text.
    reply: str
        The reply.
    ask_model: Callable[[str, str, int | None], str]
        The answering model.

    Returns
    -------
    tuple[list[tuple[str, str, str]], bool]
        The changes in the second reply, and whether it was read
        completely (``parse_findings``); none and False when the call
        fails, also because no more calls are allowed.

    """

    try:
        again = ask_model(system, repeat_prompt(paragraph, reply), None)
    except Exception:  # The paragraph is reported as not checked.
        return [], False
    return parse_findings(again, paragraph)
