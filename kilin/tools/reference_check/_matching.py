"""Match a paper's reference entries to the files of a project.

Private to ``reference_check``. The checker must know which cited works
are in the project, and which file each one is. Reference entries rarely
carry a DOI (Nature and Vancouver styles print none), so entries are
matched mainly by words:

1. **DOI**: the file's DOI, printed on its first page, appears in the
   entry. This settles the match. Likewise the **journal citation**: the
   entry's year and article or page number are printed on the file's
   first page with its first author (for entries without a title).
2. **Title**: when the file's PDF metadata title is trustworthy (enough
   distinctive words, most of them printed on the first page, so not
   "Microsoft Word - draft.docx"), the share of its words that the entry
   contains.
3. **First page**: otherwise, the share of the entry's words found on the
   file's first page, where title, authors and journal are printed.

The entry's first-author surname must also be printed among the file's
metadata authors or on its first page. A title match whose first author
differs is only *probable*: usually another version of the same work,
such as the preprint of a published paper. Names are compared without
spaces, accents or punctuation, because PDF text often letter-spaces them
("L u d v i gS t o r m").

Everything here is deterministic and model-free; nothing is invented, and
every decision records its reason. The thresholds come from the tool's
validated ``defaults.json`` as ``MatchRules``.

Key Features
------------

- **No title parsing**

    The entry is compared with the file's title and first page as a whole,
    so citation styles do not need to be recognised.

- **Honest uncertainty**

    Each entry is ``found``, ``probable`` (with the reason), ``missing``,
    or ``unreadable`` when it is too short to identify (usually a
    fragment of a badly split reference list).

- **Several candidates reported**

    Other files that also match (duplicates, versions) are listed.

Module Structure
----------------

- ``MatchRules``

    The caller's thresholds and vocabulary.

- ``PaperIdentity`` and ``paper_identity``

    What identifies a project file: title, authors, DOI, first page.

- ``first_author``

    The first author's surname as an entry prints it.

- ``ReferenceMatch`` and ``match_reference``

    Match entries to files, with a status and a reason.

- ``MATCH_FOUND``, ``MATCH_PROBABLE``, ``MATCH_MISSING`` and
  ``MATCH_UNREADABLE``

    The statuses.

- ``settle_duplicates``

    Keep one found reference per file.

Examples
--------
>>> from pathlib import Path
>>> from kilin.tools.reference_check._matching import (
...     MatchRules,
...     PaperIdentity,
...     match_reference,
... )
>>> rules = MatchRules(
...     first_characters=1500, title_words_min=3, title_on_page=0.6,
...     title_found=0.8, title_probable=0.5, page_found=0.85,
...     page_probable=0.65, entry_words_min=4,
...     common_words=frozenset({"journal"}),
... )
>>> paper = PaperIdentity(
...     path=Path("smith.pdf"),
...     title="Counting cells in growing tissue",
...     authors="Jane Smith", doi="",
...     first_page="Counting cells in growing tissue Jane Smith",
... )
>>> entry = "Smith, J. Counting cells in growing tissue. Cell 1, 2 (2020)."
>>> match_reference(entry, 1, [paper], rules).status
'found'

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
import re
from typing import Final
import unicodedata

from kilin.chunking import Chunk
from kilin.languages import DOCUMENTS
from .languages import DOCUMENTS as _PAPER, MESSAGES as _TEXTS

__all__ = [
    "MATCH_FOUND",
    "MATCH_MISSING",
    "MATCH_PROBABLE",
    "MATCH_UNREADABLE",
    "MatchRules",
    "PaperIdentity",
    "ReferenceMatch",
    "first_author",
    "match_reference",
    "settle_duplicates",
    "paper_identity",
]

_WORDS: Final = DOCUMENTS.common_words

MATCH_FOUND: Final[str] = "found"
MATCH_PROBABLE: Final[str] = "probable"
MATCH_MISSING: Final[str] = "missing"
MATCH_UNREADABLE: Final[str] = "unreadable"

# A DOI as printed on a first page: "https://doi.org/10.1038/s41...",
# "doi: 10.1371/journal.pone.0178798", or bare.
_DOI: Final[re.Pattern[str]] = re.compile(
    r"\b(10\.\d{4,9}/[^\s\"<>]+)", flags=re.I
)
# How much text a cover box spans at most, in characters.
_COVER_CHARACTERS: Final[int] = 3000
# A year, and an article or page number (four or more digits), for
# matching an entry by its journal citation.
_YEAR: Final[re.Pattern[str]] = re.compile(r"\b(?:19|20)\d\d\b")
_ARTICLE_NUMBER: Final[re.Pattern[str]] = re.compile(r"\b\d{4,}\b")
# Fewest characters of a DOI (without punctuation) to compare it safely.
_DOI_MIN_CHARACTERS: Final[int] = 10
# Distinctive words: four letters or more, after accents are removed.
_WORD: Final[re.Pattern[str]] = re.compile(r"[a-z]{4,}")
# Where the first author's name ends: a comma, a sentence end ("Smith J.
# Title"), "&" or "and" before a second author, or an APA year "(2020)".
_AUTHOR_END: Final[re.Pattern[str]] = re.compile(
    rf",|\.\s|\s&\s|\s{_WORDS.AND}\s|\s\("
)
# Initials after a surname ("M", "MP", "Y.-W.", "J.A."), without accents.
_INITIALS: Final[re.Pattern[str]] = re.compile(
    r"[A-ZÆØŒŁ][A-ZÆØŒŁ.\-]{0,5}"
)
# Most words of a surname ("van den Heuvel"); more is not a person.
_SURNAME_WORDS: Final[int] = 3


@dataclass(frozen=True, slots=True)
class MatchRules:
    """The caller's thresholds and vocabulary for matching.

    The tool builds one from its validated ``defaults.json``; this
    module has no defaults of its own.

    Attributes
    ----------
    first_characters: int
        Characters at the start of a file read as its first page.
    title_words_min: int
        Fewest distinctive words of a metadata title worth trusting.
    title_on_page: float
        Share of the metadata title's words that must be printed on the
        first page for the title to be trusted (0-1).
    title_found: float
        Share of a trusted title's words an entry must contain to be
        ``found`` (0-1).
    title_probable: float
        Lower share that makes the file ``probable`` (0-1).
    page_found: float
        Without a trusted title: share of the entry's words that must be
        on the first page to be ``found`` (0-1).
    page_probable: float
        Lower share that makes the file ``probable`` (0-1).
    entry_words_min: int
        Fewest distinctive words of an entry for its words to be compared;
        shorter ones match only by DOI or journal citation, else are
        ``unreadable``.
    common_words: frozenset[str]
        Lowercase words that do not tell works apart ("journal").

    """

    first_characters: int
    title_words_min: int
    title_on_page: float
    title_found: float
    title_probable: float
    page_found: float
    page_probable: float
    entry_words_min: int
    common_words: frozenset[str]


@dataclass(frozen=True, slots=True)
class PaperIdentity:
    """What identifies a project file.

    Attributes
    ----------
    path: pathlib.Path
        The file, as indexed.
    title: str
        The trusted metadata title, or empty.
    authors: str
        The metadata authors, as one string, or empty.
    doi: str
        The DOI printed on the first page, or empty.
    first_page: str
        The start of the file's text.
    letters: str
        Letters and digits of the authors and the first page, to look for
        a surname.
    words: frozenset[str]
        Words of the title, or of the first page of a file without one.
    numbers: frozenset[str]
        Numbers printed on the first page.

    """

    path: Path
    title: str
    authors: str
    doi: str
    first_page: str
    # Every reference is compared with these, so they are prepared once.
    letters: str = field(init=False, repr=False, compare=False)
    words: frozenset[str] = field(init=False, repr=False, compare=False)
    numbers: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Prepare what references are compared with."""
        for name, value in (
            ("letters", _flat(self.authors + self.first_page)),
            ("words", frozenset(
                _WORD.findall(_plain(self.title or self.first_page)))),
            ("numbers", frozenset(re.findall(r"\d+", self.first_page))),
        ):
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class _Entry:
    """What a reference entry is compared by.

    Attributes
    ----------
    words: set[str]
        Its distinctive words.
    letters: str
        Its letters and digits, to look for a DOI.
    surname: str | None
        Letters of the first author's surname; None when it has none.
    years: set[str]
        The years in it.
    numbers: set[str]
        Its article and page numbers: four or more digits, no year.

    """

    words: set[str]
    letters: str
    surname: str | None
    years: set[str]
    numbers: set[str]


@dataclass(frozen=True, slots=True)
class ReferenceMatch:
    """How one reference entry matches the project's files.

    Attributes
    ----------
    position: int
        The entry's position in the reference list, from one. It equals
        the printed number when the list was split correctly.
    entry: str
        The entry, as printed.
    status: str
        ``found``, ``probable``, ``missing``, or ``unreadable``.
    path: pathlib.Path | None
        The best-matching file; None when missing or unreadable.
    score: float
        The share behind the decision (1.0 for a DOI), 0 when missing.
    reason: str
        Why, in a few words ("DOI", "title and first author", "title;
        first author differs (another version?)").
    alternatives: tuple[pathlib.Path, ...]
        Other files that also match at least as ``probable``.

    """

    position: int
    entry: str
    status: str
    path: Path | None
    score: float
    reason: str
    alternatives: tuple[Path, ...] = ()


def paper_identity(
    path: Path,
    passages: Sequence[Chunk],
    file: Path | bytes | None,
    rules: MatchRules,
) -> PaperIdentity:
    """Return what identifies a project file.

    Parameters
    ----------
    path: pathlib.Path
        The file, as indexed (``Chunk.path``).
    passages: Sequence[Chunk]
        The file's passages, in order.
    file: pathlib.Path | bytes | None
        The PDF or its content, for its metadata; None for other files.
    rules: MatchRules
        The caller's thresholds.

    Returns
    -------
    PaperIdentity
        The first page leaves out a publisher's list of other papers ("You
        may also like ... This content was downloaded from ..."). The
        metadata title only when it has at least
        ``rules.title_words_min`` distinctive words and at least
        ``rules.title_on_page`` of them are printed on the first page;
        otherwise an empty title. Unreadable metadata gives an empty title
        and authors.

    """

    first_page = "\n".join(chunk.text for chunk in passages)
    start = first_page[: rules.first_characters + _COVER_CHARACTERS]
    first_page = _PAPER.COVER_BOX.sub(" ", start, count=1)
    first_page = first_page[: rules.first_characters]
    title, authors = _metadata(file)

    title_words = set(_words(title, rules))
    if len(title_words) < rules.title_words_min or (
        len(title_words & set(_words(first_page, rules)))
        < rules.title_on_page * len(title_words)
    ):
        title = ""

    doi = _DOI.search(first_page)
    return PaperIdentity(
        path=path,
        title=title,
        authors=authors,
        doi=doi.group(1).rstrip(".,;)") if doi else "",
        first_page=first_page,
    )


def first_author(entry: str) -> str | None:
    """Return the first author's surname as an entry prints it.

    Parameters
    ----------
    entry: str
        A reference entry, as printed.

    Returns
    -------
    str | None
        The last word of the first name before a comma, sentence end, or
        second author, without initials: "Mijalkov" for "Mijalkov, M. et
        al." and "Mijalkov M, Kakaei E", "Heuvel" for "van den Heuvel MP".
        None when that name has more than three words (an organization,
        or a fragment of a badly split entry).

    """

    head = _AUTHOR_END.split(entry.strip(), maxsplit=1)[0]
    words = [
        word for word in head.split()
        if not _INITIALS.fullmatch(_without_accents(word))
    ]
    if not 0 < len(words) <= _SURNAME_WORDS:
        return None

    return words[-1]


def match_reference(
    entry: str,
    position: int,
    papers: Sequence[PaperIdentity],
    rules: MatchRules,
) -> ReferenceMatch:
    """Match one reference entry to the project's files.

    Parameters
    ----------
    entry: str
        The entry, as printed.
    position: int
        Its position in the reference list, from one.
    papers: Sequence[PaperIdentity]
        The candidate files (the citing paper itself excluded).
    rules: MatchRules
        The caller's thresholds.

    Returns
    -------
    ReferenceMatch
        The best candidate: a ``found`` match before a ``probable`` one,
        then the higher score; the others that match are listed as
        alternatives. ``unreadable`` when the entry has fewer than
        ``rules.entry_words_min`` distinctive words and matches neither by
        DOI nor by journal citation.

    """

    surname = first_author(entry)
    compared = _Entry(
        words=set(_words(entry, rules)),
        letters=_flat(entry),
        surname=_flat(surname) if surname else None,
        years=set(_YEAR.findall(entry)),
        numbers={number for number in _ARTICLE_NUMBER.findall(entry)
                 if not _YEAR.fullmatch(number)},
    )
    candidates = [
        candidate
        for paper in papers
        if (candidate := _candidate(compared, paper, rules))
    ]
    if not candidates and len(compared.words) < rules.entry_words_min:
        return ReferenceMatch(
            position, entry, MATCH_UNREADABLE, None, 0.0,
            _TEXTS.TOO_SHORT,
        )

    if not candidates:
        return ReferenceMatch(
            position, entry, MATCH_MISSING, None, 0.0, _TEXTS.NO_FILE
        )

    candidates.sort(
        key=lambda c: (c[0] == MATCH_FOUND, c[1], str(c[3])), reverse=True
    )
    status, score, reason, path = candidates[0]
    return ReferenceMatch(
        position, entry, status, path, round(score, 3), reason,
        tuple(c[3] for c in candidates[1:]),
    )


def settle_duplicates(
    matches: Sequence[ReferenceMatch],
) -> tuple[ReferenceMatch, ...]:
    """Keep one found reference per file.

    Two references are rarely the same file: when several are found in
    one file, the best match keeps it and the others become probable.

    Parameters
    ----------
    matches: Sequence[ReferenceMatch]
        One match per reference entry, in order.

    Returns
    -------
    tuple[ReferenceMatch, ...]
        The matches, in order; for each file found by several entries,
        the one with the highest score (a DOI first, then the earliest)
        stays found, and the others are probable with the reason "another
        reference matches this file better (12)".

    """

    best: dict[Path, ReferenceMatch] = {}
    for match in matches:
        if match.status != MATCH_FOUND or match.path is None:
            continue
        kept = best.get(match.path)
        if kept is None or (match.reason == "DOI", match.score) > (
            kept.reason == "DOI", kept.score
        ):
            best[match.path] = match

    settled: list[ReferenceMatch] = []
    for match in matches:
        kept = best.get(match.path) if match.path is not None else None
        if match.status == MATCH_FOUND and kept is not None and (
            kept is not match
        ):
            match = replace(
                match,
                status=MATCH_PROBABLE,
                reason=_TEXTS.BETTER_MATCH.format(
                    reason=match.reason, number=kept.position),
            )
        settled.append(match)
    return tuple(settled)


def _candidate(
    entry: _Entry,
    paper: PaperIdentity,
    rules: MatchRules,
) -> tuple[str, float, str, Path] | None:
    """Return how well one file matches an entry, or None.

    Parameters
    ----------
    entry: _Entry
        The entry.
    paper: PaperIdentity
        The candidate file.
    rules: MatchRules
        The caller's thresholds.

    Returns
    -------
    tuple[str, float, str, pathlib.Path] | None
        Status, score, reason and file; None below ``probable``.

    """

    doi = _flat(paper.doi)
    if len(doi) >= _DOI_MIN_CHARACTERS and doi in entry.letters:
        return MATCH_FOUND, 1.0, "DOI", paper.path

    author = (None if entry.surname is None
              else entry.surname in paper.letters)
    # Entries in some styles have no title ("Muñoz-Gil G et al 2020 New J.
    # Phys. 22 013010"), but first pages print the paper's own citation.
    if author and entry.years & paper.numbers and (
        entry.numbers & paper.numbers
    ):
        return MATCH_FOUND, 1.0, _TEXTS.BY_CITATION, paper.path

    if len(entry.words) < rules.entry_words_min:
        # Too few words to compare: only a DOI or citation matches.
        return None

    if paper.title:
        title = paper.words - rules.common_words
        score = len(title & entry.words) / len(title)
        found, probable, what = (
            rules.title_found, rules.title_probable, _TEXTS.TITLE
        )
    else:
        if not entry.words:
            return None
        score = len(entry.words & paper.words) / len(entry.words)
        found, probable, what = (
            rules.page_found, rules.page_probable, _TEXTS.FIRST_PAGE
        )

    if score >= found and author is not False:
        reason = (
            _TEXTS.WITH_AUTHOR.format(what=what) if author
            else _TEXTS.WITHOUT_AUTHOR.format(what=what)
        )
        return MATCH_FOUND, score, reason, paper.path

    if score >= found:
        return (
            MATCH_PROBABLE, score,
            _TEXTS.OTHER_AUTHOR.format(what=what), paper.path,
        )

    if score >= probable and author:
        return (
            MATCH_PROBABLE, score, _TEXTS.IN_PART.format(what=what),
            paper.path,
        )

    return None


def _metadata(file: Path | bytes | None) -> tuple[str, str]:
    """Return a PDF's metadata title and authors, or empty strings.

    Parameters
    ----------
    file: pathlib.Path | bytes | None
        The PDF or its content.

    Returns
    -------
    tuple[str, str]
        Title and authors with whitespace joined; empty for other file
        types and unreadable metadata.

    """

    if file is None or (isinstance(file, Path) and (
        file.suffix.lower() != ".pdf" or not file.is_file()
    )):
        return "", ""

    try:
        from pypdf import PdfReader

        metadata = PdfReader(
            BytesIO(file) if isinstance(file, bytes) else file
        ).metadata or {}
    except Exception:  # Unreadable metadata: identify by text only.
        return "", ""

    return (
        " ".join(str(metadata.get("/Title") or "").split()),
        " ".join(str(metadata.get("/Author") or "").split()),
    )


def _without_accents(text: str) -> str:
    """Return text without accents and ligatures.

    Parameters
    ----------
    text: str
        Any text.

    Returns
    -------
    str
        NFKD-decomposed ("ﬂ" becomes "fl"), combining marks and spacing
        diacritics ("Lundstr¨om") removed.

    """

    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch) and ch not in "¨´`^~¸˚"
    )


def _plain(text: str) -> str:
    """Return case-folded text without accents and ligatures.

    Parameters
    ----------
    text: str
        Any text.

    Returns
    -------
    str
        ``_without_accents``, case-folded.

    """

    return _without_accents(text).casefold()


def _flat(text: str) -> str:
    """Return letters and digits only, for names and DOIs.

    Parameters
    ----------
    text: str
        Any text.

    Returns
    -------
    str
        ``_plain`` text without spaces or punctuation, so letter-spaced
        names ("S t o r m") and broken DOIs ("doi. org/10.") compare.

    """

    return re.sub(r"[^a-z0-9]", "", _plain(text))


def _words(text: str, rules: MatchRules) -> list[str]:
    """Return the distinctive words of a text.

    Parameters
    ----------
    text: str
        Any text.
    rules: MatchRules
        For the caller's common words.

    Returns
    -------
    list[str]
        Words of four or more letters, in order, without common words.

    """

    return [
        word for word in _WORD.findall(_plain(text))
        if word not in rules.common_words
    ]
