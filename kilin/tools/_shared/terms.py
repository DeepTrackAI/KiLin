"""Extract and validate exact search terms for registered tools.

Term-based tools share model prompts, deterministic validation, and
flexible matching. These routines live in private infrastructure so
no tool must import another executable tool for them.

Key Features
------------

- **Terms from user text**

    Accept only terms and document names the user actually supplied.

- **Deterministic matching**

    Match exact terms in every form in which a file can print them.

Module Structure
----------------

- ``MAX_TERMS``, ``TERMS_REPLY_TOKENS`` and
  ``CATEGORIES_REPLY_TOKENS``

    Stable extraction limits and model reply budgets.

- ``quoted_terms`` and ``terms_prompt``

    Read user-quoted terms or request terms from the router.

- ``validated_terms``, ``validated_document``, ``document_phrase``

    Validate the reply and recognize named documents.

- ``comparable``

    Write the user's words and those of a model in the same way.

- ``term_pattern`` and ``other_spelling``

    Compile a robust exact-term search pattern, and tell if what it finds is
    spelled in another way.

- ``either``

    Write the terms in an answer.

Examples
--------
>>> from kilin.tools._shared.terms import quoted_terms
>>> quoted_terms('list "MRI"')
('MRI',)

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import re
from typing import Final

from kilin.languages import MESSAGES
from kilin.sources.typed_signs import (
    DASHES, HYPHENS, INVISIBLE, JOINED_LETTERS, SAME_SIGNS, as_typed,
)
from kilin.tools._shared.code_text import code_in_line
from kilin.tools._shared.model_results import reply_object

__all__ = [
    "CATEGORIES_REPLY_TOKENS",
    "MAX_TERMS",
    "TERMS_REPLY_TOKENS",
    "comparable",
    "document_phrase",
    "either",
    "other_spelling",
    "quoted_terms",
    "term_pattern",
    "terms_prompt",
    "validated_document",
    "validated_terms",
]

_WORDS: Final = MESSAGES.document_names

# More terms would make one answer hard to read; ask again for others.
MAX_TERMS: Final[int] = 5

# Phrases in double quotes, curly quotes, or backticks. Single quotes are
# not used because they also serve as apostrophes.
_QUOTED: Final[re.Pattern[str]] = re.compile(
    r'"([^"\n]{1,80})"|“([^”\n]{1,80})”|`([^`\n]{1,80})`'
)

# What Markdown or the chat would change in a term: "__init__" would be bold,
# and the number of "rows[1]" that of a source.
_CHANGED: Final[re.Pattern[str]] = re.compile(
    r"[*`<$\\]|\[\d|(?<!\w)_|_(?!\w)")

# Quotes and punctuation a model may leave around a term it copied.
_TERM_EDGES: Final[str] = " '\"`“”?.,;:"

# The parts of a term: letters, digits, and other signs. Spaces, hyphens and
# underscores between them say nothing, but those at an end belong to a name,
# as in "__init__", and a minus belongs to its number.
_PARTS: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w)\]])-(?=\.?\d)|[^\W\d_]+|\d+|[^\w\s-]+"
)
# Patterns for what a file can have between two parts. A dash with a space
# before it separates, except between two numbers, or if it was typed so.
_SPACE: Final[str] = r"\s_" + re.escape(HYPHENS + INVISIBLE)
_BETWEEN: Final[str] = rf"(?:[{DASHES}]\s*|[{_SPACE}]*)"
_WITH_DASH: Final[str] = rf"[{_SPACE}{DASHES}]*"
# Behind a hyphen, the end of a line is no space.
_HYPHEN_AT_END: Final[re.Pattern[str]] = re.compile(r"-\s*\n\s*")
# A word can be divided at the end of a line.
_DIVIDED: Final[str] = (
    rf"(?:[{re.escape(HYPHENS + INVISIBLE)}]\n\s*|[{INVISIBLE}])?"
)
_PRINTED: Final[Mapping[str, str]] = {
    "-": HYPHENS[1:] + DASHES, **SAME_SIGNS,
}
_JOINED: Final[re.Pattern[str]] = re.compile(
    "|".join(sorted(JOINED_LETTERS, key=len, reverse=True)) + "|.", re.I,
)

# Router-model reply budgets: terms and a document, or also categories.
TERMS_REPLY_TOKENS: Final[int] = 128
CATEGORIES_REPLY_TOKENS: Final[int] = 256

# Extra field of the terms prompt when ``batch_classify`` needs categories.
_CATEGORY_FIELD: Final[str] = """
"categories": 2 to 6 short labels for the groups the user wants each mention
sorted into, taken from the message (for example "own code" and "citation
of other work")."""


def either(terms: Iterable[str]) -> str:
    """Write terms for an answer, in quotation marks and joined by "or".

    Parameters
    ----------
    terms: Iterable[str]
        The terms.

    Returns
    -------
    str
        For example "“MRI” or “EEG”". A term that would not be shown as it
        is, such as "__init__", stands there as code.

    """

    return f" {MESSAGES.common_words.OR} ".join(
        code_in_line(term) if _CHANGED.search(term) else f"“{term}”"
        for term in terms)


def quoted_terms(text: str) -> tuple[str, ...]:
    """Return phrases the user put in double quotes or backticks.

    Parameters
    ----------
    text: str
        The question.

    Returns
    -------
    tuple[str, ...]
        Distinct quoted phrases, at most ``MAX_TERMS``, in order. Single
        quotes are ignored because they also serve as apostrophes.

    """

    found = [
        " ".join(next(group for group in match.groups() if group).split())
        for match in _QUOTED.finditer(text)
    ]
    return tuple(dict.fromkeys(term for term in found if term))[:MAX_TERMS]


def terms_prompt(
    text: str, *, categories: bool = False
) -> tuple[str, str]:
    """Return the system and user prompts that ask a model for terms.

    Parameters
    ----------
    text: str
        The user's message (with earlier questions it refers to).
    categories: bool, optional
        Also ask for the categories the user wants mentions sorted into
        (for ``batch_classify``). Defaults to ``False``.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt. The reply is checked with
        ``validated_terms``, ``validated_document``, and (for categories)
        ``kilin.tools.batch_classify.validated_categories``.

    """

    system = (
        "You pick search terms. You never answer questions. You reply with "
        "one line of JSON only."
    )
    user = f"""Message: {text}

Return one line of JSON with:
"terms": the exact words or phrases (at most {MAX_TERMS}) whose every mention
the user wants listed or counted, copied exactly from the message. Use the
shortest phrase that names the thing; leave out words such as "mentions",
"all", "times", "paper", or "file".
"document": the words naming one particular document to search, copied
exactly from the message (for example "the Smith paper"), or null when all
sources should be searched.{_CATEGORY_FIELD if categories else ""}

Examples:
"list all mentions of gradient descent" -> \
{{"terms": ["gradient descent"], "document": null}}
"how often does the Smith paper say MRI?" -> \
{{"terms": ["MRI"], "document": "the Smith paper"}}
"go through that paper and tell me if MRI is mentioned" -> \
{{"terms": ["MRI"], "document": "that paper"}}"""
    if categories:
        user += """
"which uses of MRI in the Smith paper are clinical and which are research?" \
-> {"terms": ["MRI"], "document": "the Smith paper", "categories": \
["clinical use", "research use"]}"""

    return system, user


def comparable(text: str) -> str:
    """Leave out what can differ when a model copies the user's words.

    Parameters
    ----------
    text: str
        The user's words, or a part of a reply.

    Returns
    -------
    str
        The text in small letters, with single spaces and with the signs that
        people type.

    """

    return " ".join(as_typed(text).split()).casefold()


def validated_terms(reply: str, text: str) -> tuple[str, ...]:
    """Accept a model's suggested terms only when the user wrote them.

    Parameters
    ----------
    reply: str
        Model reply containing JSON such as ``{"terms": ["MRI"]}``.
    text: str
        The user's text the terms must come from.

    Returns
    -------
    tuple[str, ...]
        Distinct terms that occur in ``text`` (ignoring case, spacing and
        the form of a sign), at most ``MAX_TERMS``; empty when the reply is
        unusable.

    """

    value = reply_object(reply)
    if not isinstance(value.get("terms"), list):
        return ()

    source = comparable(text)
    accepted: list[str] = []
    for item in value["terms"]:
        if not isinstance(item, str):
            continue
        term = " ".join(item.split()).strip(_TERM_EDGES)
        if term and comparable(term) in source and term not in accepted:
            accepted.append(term)

    return tuple(accepted[:MAX_TERMS])


def validated_document(reply: str, text: str) -> str | None:
    """Accept a model's document phrase only when the user wrote it.

    Parameters
    ----------
    reply: str
        Model reply containing JSON such as ``{"document": "the Smith
        paper"}``.
    text: str
        The user's text the phrase must come from.

    Returns
    -------
    str | None
        The phrase, when it occurs in ``text`` (ignoring case, spacing and
        the form of a sign); otherwise None.

    """

    phrase = reply_object(reply).get("document")
    if not isinstance(phrase, str):
        return None

    phrase = " ".join(phrase.split()).strip(_TERM_EDGES)
    is_written = phrase and comparable(phrase) in comparable(text)
    return phrase if is_written else None


def document_phrase(text: str) -> str | None:
    """Find words naming one document, such as "the Smith paper".

    Parameters
    ----------
    text: str
        The user's words.

    Returns
    -------
    str | None
        The first phrase like "in the Smith paper" (without "in"), or None.
        Used when the model names no document.

    """

    match = _WORDS.DOCUMENT_PHRASE.search(text)
    return " ".join(match.group(1).split()) if match else None


def term_pattern(term: str, whole_words: bool) -> re.Pattern[str]:
    """Match a term in every form in which a file can print it.

    The term is split into runs of letters, runs of digits, and runs of
    other characters. Between these parts, spaces, hyphens, and underscores
    are optional: "XYZ2", "XYZ 2", "xyz-2" are one term. Those at an end of
    the term are not: "_xyz" is another name than "xyz". A sign can be another
    one that means the same (``kilin.sources.typed_signs``), and a word can
    be divided at the end of a line. Upper and lower case can differ.

    Parameters
    ----------
    term: str
        The term as the user wrote it.
    whole_words: bool
        Whether the match must not continue into adjacent word characters
        (checked only at an end of the term that is a word character or a
        minus).

    Returns
    -------
    re.Pattern[str]
        Compiled pattern for the term. Its groups are what stands between the
        parts.

    """

    typed = " ".join(as_typed(term).split())
    parts, around = _divide(term)
    body = "".join(map(_sign, around[0]))
    for part, following, signs in zip(parts, [*parts[1:], ""], around[1:]):
        body += _letters(part) if part.isalpha() else (
            "".join(map(_sign, part))
        )
        if following:
            numbers = part.isdigit() and following.isdigit()
            body += (
                f"({_WITH_DASH if numbers or ' -' in signs else _BETWEEN})")
    body += "".join(map(_sign, around[-1]))
    if whole_words:
        if re.match(r"\w|-.", typed):
            body = rf"(?<!\w){body}"
        if re.search(r"\w$", typed):
            body = rf"{body}(?!\w)"

    return re.compile(body, re.IGNORECASE)


def other_spelling(
    term: str, match: re.Match[str], case_sensitive: bool
) -> str | None:
    """Return how a file spells a term, if it is not as in the question.

    Parameters
    ----------
    term: str
        The term as the user wrote it.
    match: re.Match[str]
        A place that the pattern of ``term_pattern`` has found.
    case_sensitive: bool
        Whether it is another spelling too if only the capitals differ.

    Returns
    -------
    str | None
        The term with the spaces, hyphens and underscores of the file, and
        with its capitals if they count: "peak-level" for "peak level". None
        if it is spelled as in the question. Only the form of a sign, a line
        break, and capitals that do not count can differ then.

    """

    parts, around = _divide(term)
    found = [
        re.sub(r"\s+", " ", _HYPHEN_AT_END.sub("-", as_typed(signs)))
        for signs in match.groups()
    ]
    words = parts
    if case_sensitive:
        letters = filter(str.isalpha, as_typed(match[0]))
        words = [
            "".join(next(letters, sign) if sign.isalpha() else sign
                    for sign in part)
            for part in parts
        ]
    if found == around[1:-1] and words == parts:
        return None
    signs = [around[0], *found]
    return "".join(map("".join, zip(signs, words))) + around[-1]


def _divide(term: str) -> tuple[list[str], list[str]]:
    """Divide a term into its parts and what stands around them.

    Parameters
    ----------
    term: str
        The term as the user wrote it.

    Returns
    -------
    tuple[list[str], list[str]]
        The letters, numbers and other signs of the term, and the spaces,
        hyphens and underscores before each of them and behind the last one.

    """

    typed = " ".join(as_typed(term).split())
    parts = list(_PARTS.finditer(typed))
    if not parts:
        # A term can also be a hyphen, a dash or an underscore alone.
        return [term], ["", ""]
    ends = [0, *(part.end() for part in parts)]
    starts = [*(part.start() for part in parts), len(typed)]
    return [part[0] for part in parts], [
        typed[end:start] for end, start in zip(ends, starts)]


def _sign(typed: str) -> str:
    """Return a pattern for one character that people type.

    Parameters
    ----------
    typed: str
        A letter, a digit or a sign.

    Returns
    -------
    str
        It matches the character, and the signs that files have for it.

    """

    printed = _PRINTED.get(typed)
    return f"[{re.escape(typed + printed)}]" if printed else re.escape(typed)


def _letters(letters: str) -> str:
    """Return a pattern for letters without a space between them.

    Parameters
    ----------
    letters: str
        A word, or a part of one.

    Returns
    -------
    str
        It also matches a word that is divided at the end of a line, and one
        with letters that are joined to one sign.

    """

    pattern = []
    for part in _JOINED.findall(letters):
        ways = [_DIVIDED.join(map(_sign, part))]
        for joined, signs in JOINED_LETTERS.items():
            before, found, after = part.lower().partition(joined)
            if found:
                ways.append(_DIVIDED.join((*before, f"[{signs}]", *after)))
        pattern.append(ways[0] if len(ways) == 1 else f"(?:{'|'.join(ways)})")
    return _DIVIDED.join(pattern)
