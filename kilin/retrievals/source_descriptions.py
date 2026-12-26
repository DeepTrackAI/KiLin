"""Resolve papers a question describes instead of naming.

"The 2017 paper", "the BRAPH 2 paper", "the Smith paper" or "the earlier
BRAPH framework" can describe indexed documents without naming their files.
Source cards record each source's title, authors and year; ambiguous
descriptions do not match.
Explicit versioned names ("BRAPH 2", "BRAPH2") also resolve when a
unique source-card title starts with that name.

Key Features
------------

- **Year, title words and authors**

    "The 2017 paper" matches the card year; "the BRAPH 2 paper" matches
    every word against the card title, and "the Smith paper" against its
    authors and the beginning of the file name.

- **Earlier and later**

    "The earlier BRAPH framework" picks the oldest source whose title has
    the words; "the newer one" picks the most recent.

- **No guessing**

    Ambiguous or unmatched descriptions resolve to nothing.

- **Determiners, not pronouns**

    "This" or "that" before an article, preposition or verb ("identify
    this as a synthetic study") is a pronoun and starts no description.

Module Structure
----------------

- ``described_sources``

    Return unambiguous described or version-named sources.

Examples
--------
>>> from pathlib import Path
>>> cards = {
...     Path("a.pdf"): {"title": "BRAPH: graph software", "year": "2017"},
...     Path("b.pdf"): {"title": "BRAPH 2: a framework", "year": "2026"},
... }
>>> described_sources("How does it compare with the 2017 paper?", cards)
[PosixPath('a.pdf')]

"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import re
from typing import Final

from kilin.languages import MESSAGES
from kilin.source_eligibility import document_candidate

__all__ = ["described_sources"]

_WORDS: Final = MESSAGES.document_names

_YEAR: Final[re.Pattern[str]] = re.compile(r"^(?:19|20)\d\d$")
# Recognize an explicitly mentioned versioned title, with or without
# a space before the version ("BRAPH 2", "BRAPH2"). Match the start
# of a title, not arbitrary topical words within it.
_VERSION_NAME: Final[re.Pattern[str]] = re.compile(
    r"(?<!\w)(?P<name>[a-z][a-z_-]{2,})[\s-]*"
    r"(?P<version>[1-9]\d?)(?!\w)", re.IGNORECASE,
)
# The first author of a file name: "smith2017", "smith_nature".
_STEM_NAME: Final[re.Pattern[str]] = re.compile(r"^[^\W\d_]+(?=[\d_-]|$)")
# Behind the first of several authors.
_BETWEEN_AUTHORS: Final[re.Pattern[str]] = re.compile(
    rf"[,;&]|\s{MESSAGES.common_words.AND}\s", re.IGNORECASE)
# An author-year file name: "smith2017", "patil25deep".
_STEM_YEAR: Final[re.Pattern[str]] = re.compile(
    r"^[a-z]+(?P<year>\d{4}|\d{2})(?![0-9])"
)


def described_sources(
    question: str, cards: Mapping[Path, Mapping[str, str]]
) -> list[Path]:
    """Return the sources a question describes by year or title.

    Parameters
    ----------
    question: str
        The user's question.
    cards: Mapping[pathlib.Path, Mapping[str, str]]
        For each source with a card, its metadata; ``title``, ``authors``
        and ``year`` are used.

    Returns
    -------
    list[pathlib.Path]
        In question order, each uniquely matched source. Descriptions
        match card years (or author-year stems), title words and authors,
        with "earlier" or "newer" selecting a unique oldest or newest paper.
        Versioned names can match a unique card-title prefix without a
        document noun; joined and spaced version numbers are equivalent.
        Uninformative descriptions ("the earlier paper") match nothing.

    """

    found: list[Path] = []
    for _, _, candidates in _description_mentions(question, cards):
        if len(candidates) == 1 and candidates[0] not in found:
            found.append(candidates[0])
    return found


def _description_mentions(
    question: str, cards: Mapping[Path, Mapping[str, str]],
) -> list[tuple[int, int, tuple[Path, ...]]]:
    """Retain informative descriptions, even with zero or many matches.

    Parameters
    ----------
    question: str
        User wording.
    cards: Mapping[pathlib.Path, Mapping[str, str]]
        Accepted document-description metadata.

    Returns
    -------
    list of tuple
        Text spans and all fitting candidates. Uninformative demonstratives
        are left to the antecedent resolver.

    """
    cards = {path: card for path, card in cards.items()
             if document_candidate(path)}
    matches = []
    for pattern in (_WORDS.DESCRIPTION, _WORDS.YEAR_AFTER):
        for match in pattern.finditer(question):
            words = (_tokens(match.group("words"))
                     if pattern is _WORDS.DESCRIPTION
                     else [match.group("year")])
            candidates = _resolve_candidates(words, cards)
            if candidates is not None:
                matches.append((*match.span(), tuple(candidates)))
    for match in _VERSION_NAME.finditer(question):
        name = match.group("name").strip("-_").casefold()
        version = match.group("version")
        candidates = tuple(
            path for path, card in cards.items()
            if _version_prefix(card.get("title", ""), name, version)
        )
        if candidates:
            matches.append((*match.span(), candidates))
    return sorted(matches, key=lambda item: item[:2])


def _resolve_candidates(
    words: list[str], cards: Mapping[Path, Mapping[str, str]]
) -> list[Path] | None:
    """Return fitting sources, or None for an uninformative description.

    Parameters
    ----------
    words: list[str]
        The description's words, lowercase.
    cards: Mapping[pathlib.Path, Mapping[str, str]]
        Source metadata.

    Returns
    -------
    list[pathlib.Path] | None
        Candidate alternatives; None when no identifying words occur.

    """

    order = (
        "oldest" if _WORDS.OLDEST & set(words)
        else "newest" if _WORDS.NEWEST & set(words) else None
    )
    years = [word for word in words if _YEAR.match(word)]
    title_words = [
        word for word in words
        if word not in _WORDS.OLDEST | _WORDS.NEWEST | _WORDS.IGNORED
        and word not in years
    ]
    if not years and not title_words:
        return None

    known = {path: _year(path, card) for path, card in cards.items()}

    def named(path: Path, *, first: bool = False) -> bool:
        """Tell whether the title or the authors have all words.

        Parameters
        ----------
        path: pathlib.Path
            A source with a card.
        first: bool, optional
            Only the first author counts. Defaults to ``False``.

        Returns
        -------
        bool
            True if no word is missing.

        """

        return (set(title_words) <= _title_terms(cards[path].get("title", ""))
                | _author_names(path, cards[path], first=first))

    # A source without a known year may be the one meant, so it stays a
    # candidate for any year and keeps the description ambiguous.
    fitting = [
        path for path in cards
        if all(known[path] in (None, int(year)) for year in years)
        and named(path)
    ]
    if len(fitting) > 1:
        # The paper of Smith and Lee is "the Smith paper", even if Smith has
        # also written one with Jones as the first author.
        fitting = [path for path in fitting
                   if named(path, first=True)] or fitting
    if len(fitting) > 1 and order is not None:
        dated = [
            (known[path], path) for path in fitting
            if known[path] is not None
        ]
        if len(dated) == len(fitting):
            dated.sort(key=lambda item: item[0])
            pick = dated[0] if order == "oldest" else dated[-1]
            same = [item for item in dated if item[0] == pick[0]]
            fitting = [pick[1]] if len(same) == 1 else fitting
    return fitting


def _author_names(
    path: Path, card: Mapping[str, str], *, first: bool = False,
) -> set[str]:
    """Return the names that a paper can be called by.

    Parameters
    ----------
    path: pathlib.Path
        The source, whose file name can begin with the first author.
    card: Mapping[str, str]
        Its metadata.
    first: bool, optional
        Only the first author. Defaults to ``False``.

    Returns
    -------
    set[str]
        Lowercase words of two or more letters, without the numbers of
        affiliations.

    """

    authors = card.get("authors", "")
    if first:
        authors = _BETWEEN_AUTHORS.split(authors, maxsplit=1)[0]
    stem = _STEM_NAME.match(path.stem.casefold())
    names = ["".join(filter(str.isalpha, token)) for token in _tokens(authors)]
    return {name for name in (*names, stem[0] if stem else "")
            if len(name) > 1}


def _version_prefix(title: str, name: str, version: str) -> bool:
    """Match an exact versioned name at the start of a document title.

    Parameters
    ----------
    title: str
        Source-card title.
    name: str
        Mentioned name, case-folded.
    version: str
        Mentioned version number.

    Returns
    -------
    bool
        Whether the title starts with that versioned name.

    """

    tokens = _tokens(title)
    return bool(
        tokens[:2] == [name, version]
        or (tokens and tokens[0] == name + version)
    )


def _title_terms(title: str) -> set[str]:
    """Return title words with conservative version-number aliases.

    Parameters
    ----------
    title: str
        The source-card title.

    Returns
    -------
    set[str]
        Exact words plus joined/spaced variants for numbered names.

    """

    tokens = _tokens(title)
    terms = set(tokens)
    for word, number in zip(tokens, tokens[1:]):
        if word.isalpha() and number.isdigit() and len(number) <= 2:
            terms.add(word + number)
    for token in tokens:
        match = re.fullmatch(r"([a-z]+)([1-9]\d?)", token)
        if match:
            terms.update(match.groups())
    return terms


def _year(path: Path, card: Mapping[str, str]) -> int | None:
    """Return a source's year: from its card, else from its file name.

    Parameters
    ----------
    path: pathlib.Path
        The source.
    card: Mapping[str, str]
        Its card metadata.

    Returns
    -------
    int | None
        The card's year; otherwise the year an author-year file name
        starts with ("smith2017.pdf", "patil25deep.pdf" is 2025, a
        two-digit year below 50 being in the 2000s); otherwise None.

    """

    year = card.get("year", "").strip()
    if _YEAR.match(year):
        return int(year)
    stem = _STEM_YEAR.match(path.stem.casefold())
    if stem is None:
        return None
    digits = stem.group("year")
    if len(digits) == 4:
        return int(digits) if _YEAR.match(digits) else None
    return 2000 + int(digits) if int(digits) < 50 else 1900 + int(digits)


def _tokens(text: str) -> list[str]:
    """Return lowercase words, splitting at hyphens and punctuation.

    Parameters
    ----------
    text: str
        Any text.

    Returns
    -------
    list[str]
        Its words and numbers.

    """

    return re.findall(r"[^\W_]+", text.casefold())
