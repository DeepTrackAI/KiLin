"""Find author-year citations and resolve them to reference-list entries.

Papers in author-year styles cite "(Smith 2020)", "(Smith et al., 2020;
Lee and Wu 2019a)" or "Smith et al. (2020)" instead of numbers, also in
square brackets, with an unnumbered, alphabetical reference list. This
module, shared by ``reference_check`` (which cites by entry number) and
``writing_check`` (which must not let a suggestion change a citation),
reads both sides:

1. ``find_markers`` finds parenthetical and narrative markers in a text,
   each with the works it cites (authors as cited, year, suffix).
2. ``read_head`` reads the authors with which a reference begins, in every
   form that lists have ("Smith, J. A.", "Smith JA", "Smith, John A.",
   "John A. Smith", an organization), and the date behind them.
   ``entry_keys`` reads each entry's first and second author, number of
   authors and year, and gives entries of the same first author and year
   the suffixes "a", "b", ... in list order when none is printed.
3. ``resolve`` returns the entries a cited work can be: one when it is
   resolved, several when ambiguous, none when not in the list.

Personal names are compared by their last word, without accents and
case, so "(van den Heuvel 2020)" and "van den Heuvel MP" agree. Known
author counts and second authors must also agree; an incomplete entry
may remain a candidate, but a conflicting one cannot. Organization names
with institutional cues retain all their words, so two development teams
or commissions remain distinct; they can also be cited by their short
name ("WHO 2020"). Unmarked multiword personal names retain surname
matching; institutional detection is heuristic. Anything that only looks
like a citation ("(Phase 2020)") may be found: callers count only
markers that resolve.

Key Features
------------

- **Parenthetical and narrative markers**

    Several works per marker (";" or ","), several years per author
    ("Smith 2020a, b, 2021"), prefixes ("e.g.", "see"), locators
    ("p. 5"), "et al.", "and colleagues", "and"/"&", "n.d." and "in press".

- **Entry keys**

    First and second surname, author count and year from the usual entry
    styles (APA, Harvard, Chicago, MLA, Nature, Vancouver, natbib, ...).
    Where the year stands at the end, the day on which a page was read does
    not count.

Module Structure
----------------

- ``CitedWork`` and ``AuthorYearMarker``

    One work a marker cites, and one marker with its works.

- ``EntryHead``, ``read_head`` and ``usual_form``

    The authors at the beginning of an entry, the date behind them, and the
    form that most entries of a list have.

- ``SAME_AUTHORS`` and ``with_authors``

    A dash for the authors of the entry before, and entries with their names
    in its place.

- ``EntryKey``, ``entry_key`` and ``entry_keys``

    What an entry is cited by.

- ``find_markers`` and ``resolve``

    Markers in a text, and the entries a work can be.

- ``normalized_name``

    A surname's last word as compared.

Examples
--------
>>> from kilin.tools._shared.author_year import (
...     entry_keys, find_markers, resolve)
>>> keys = entry_keys([(1, "Lee, B. (2019). T. J 1, 2."),
...                    (2, "Smith, J., Wu, C., & Ode, D. (2020). T.")])
>>> [m.text for m in find_markers("As shown (Smith et al., 2020).")]
['(Smith et al., 2020)']
>>> work = find_markers("As shown (Smith et al., 2020).")[0].works[0]
>>> resolve(work, keys)
(2,)

"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
import re
from typing import Final
import unicodedata

from kilin.languages import DOCUMENTS

__all__ = [
    "AuthorYearMarker",
    "CitedWork",
    "EntryHead",
    "EntryKey",
    "SAME_AUTHORS",
    "entry_key",
    "entry_keys",
    "find_markers",
    "normalized_name",
    "only_head",
    "organizations_in",
    "read_head",
    "resolve",
    "usual_form",
    "with_authors",
    "without_first",
]

_WORDS: Final = DOCUMENTS.papers
_COMMON: Final = DOCUMENTS.common_words

# A capital letter, including accented and other Latin ones: any letter
# that is not a lowercase ASCII or Latin-1 letter.
_UPPER: Final[str] = r"[^\W\d_a-zß-ÿ]"
_WORD: Final[str] = rf"{_UPPER}(?:[\w'’]|[¨´`ˆ˜¸]\s?(?=\w)|-\s*(?=\w))*"
_PARTICLES: Final[str] = (
    r"(?i:van|von|der|den|de|del|della|des|di|da|dos|du|la|le|ten|ter|"
    r"al|el|bin|ibn|mac|st\.?)"
)
_PARTICLE: Final[str] = (
    rf"(?:{_PARTICLES}\s+|['’]t\s+|(?:dell|dall|[dl])['’])"
)
# One surname, possibly with particles; in parentheses also of two words
# ("García López", "Ponce de León"), which in running text would take the
# word before.
_NAME_ONE: Final[str] = rf"{_PARTICLE}*{_WORD}"
_NAME_TWO: Final[str] = rf"{_NAME_ONE}(?:\s+{_NAME_ONE})?"
_ET_AL: Final[str] = rf"\s+(?:et\s+al\.?|{_WORDS.AND_COLLEAGUES})"


def _authors(name: str) -> str:
    """Return the pattern of an author group built from one name pattern.

    Parameters
    ----------
    name: str
        The pattern of one surname.

    Returns
    -------
    str
        "Smith", "Smith et al.", "Smith and Lee", "Smith & Lee",
        "Smith, Lee and Wu", each name a ``name`` match.

    """

    return (
        rf"{name}(?:\s*[,/]\s*{name})*"
        rf"(?:\s*,?\s+(?:{_COMMON.AND}|&)\s+{name})?"
        rf"(?:,?{_ET_AL})?"
    )


# "2020", also with the year of the first edition: "1950/2020".
_YEAR_NUMBER: Final[str] = r"(?:1[5-9]|20)\d\d(?:/(?:1[5-9]|20)\d\d)?"
_YEAR: Final[str] = rf"(?:{_YEAR_NUMBER}[a-z]?|{_WORDS.UNDATED})"
_YEARS: Final[str] = rf"{_YEAR}(?:\s*,\s*(?:{_YEAR}|[a-z]\b(?!\.)))*"
_LOCATOR: Final[str] = (
    rf"(?:\s*[,:]\s*(?i:{_WORDS.PLACES_IN_A_WORK})\s*"
    r"[\w.–\-]+(?:\s*[–\-]\s*\w+)?"
    r"|\s*:\s*\d+(?:\s*[–\-]\s*\d+)?(?:\s?ff?\b\.?)?)"
)
_WORK: Final[re.Pattern[str]] = re.compile(
    rf"(?P<authors>{_authors(_NAME_TWO)})\s*,?\s+(?P<years>{_YEARS})"
    rf"(?:{_LOCATOR})?"
)
_GROUP_WORK: Final[re.Pattern[str]] = re.compile(
    rf"(?:^|(?<=[\s,]))(?:{_WORK.pattern})(?=\s*(?:,|$)|\s+[a-z])"
)
# Corporate names can be two words ("European Commission") or contain
# lowercase connectors ("National Institutes of Health"). These forms
# are considered before ordinary personal-author citation markers.
_ORGANIZATION: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\w(])(?P<authors>(?:{_WORDS.THE}\s+)?{_UPPER}[\w-]*"
    rf"(?:\s+[\w-]+){{1,8}}),?\s+(?P<years>{_YEARS})"
)
_ORGANIZATION_NARRATIVE: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\w(])(?P<authors>"
    rf"{_WORDS.THE}\s+[\w-]+(?:\s+[\w-]+){{1,8}}"
    rf"|{_WORD}(?:\s+(?:{_WORD}"
    rf"|(?i:{_WORDS.ORGANIZATION_SMALL_WORDS}))){{1,8}})\s+"
    rf"[(\[](?P<years>{_YEARS})(?:{_LOCATOR})?[)\]]"
)
# What stands in brackets: first in those without others inside, "(as in the
# first study [Smith 2020])", then in those around other ones.
_BRACKETS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"[(\[](?P<inner>[^()\[\]]{4,400})[)\]]"),
    re.compile(r"\((?P<inner>[^()]{4,400})\)"),
    re.compile(r"\[(?P<inner>[^\[\]]{4,400})\]"),
)
_NARRATIVE: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\w(])(?P<authors>{_authors(_NAME_ONE)})(?:['’]s)?\s*"
    rf"[(\[](?P<years>{_YEARS})(?:{_LOCATOR})?[)\]]"
)
# The short name behind the name of an organization: "World Health Organization
# [WHO], 2020".
_SHORT_NAME: Final[re.Pattern[str]] = re.compile(
    rf"\s*\[{_UPPER}[^\[\]\d]{{1,11}}\](?=\s*,?\s*{_YEAR}|$)")
# The country in front of it: "U.S. Census Bureau".
_COUNTRY: Final[re.Pattern[str]] = re.compile(
    rf"^{_UPPER}\.?\s?{_UPPER}\.?\s+")
_NAME_SPLIT: Final[re.Pattern[str]] = re.compile(
    rf"\s*[,/]\s*(?:(?:{_COMMON.AND}|&)\s+)?"
    rf"|\s*,?\s+(?:{_COMMON.AND}|&)\s+"
)
_YEAR_ITEM: Final[re.Pattern[str]] = re.compile(
    rf"(?P<year>{_YEAR_NUMBER}|{_WORDS.UNDATED})?"
    r"(?P<suffix>[a-z])?$"
)

# Entries: the authors, in the forms in which lists print them.
_AND: Final[str] = rf"(?:&|(?i:{_COMMON.AND})\b)"
# "J. A.", "J.-P.", "J-P.", "Yu. A."
_INITIAL: Final[str] = rf"{_UPPER}[a-z]?(?:-{_UPPER})?\."
_POINTED: Final[str] = rf"{_INITIAL}(?:\s*-?\s*{_INITIAL})*"
# "JA", "J A", "J-P"
_PLAIN: Final[str] = rf"{_UPPER}{{1,4}}(?:[ -]{_UPPER}{{1,2}}){{0,3}}"
# One surname, as _NAME_ONE and _NAME_TWO; "JA" is none.
_NO_INITIALS: Final[str] = r"(?![A-ZÀ-ÖØ-Þ]{1,3}(?![\w'’]))"
_FAMILY: Final[str] = rf"{_NAME_ONE}(?:\s+{_NO_INITIALS}{_NAME_ONE})?"
_JUNIOR: Final[str] = (
    rf"(?:,?\s+(?:(?i:{_WORDS.JUNIOR})\b\.?|(?:II|III|IV)\b))"
)
# What comes behind a name. Any other word behind it is one of a title, and a
# full name right before a year can be a journal: "Sci Rep 2015".
_NAME_STOP: Final[str] = (
    rf"(?=\s*(?:[,;.:()\[“\"‘]|/\s*{_NAME_TWO},|{_AND}|et\s+al\b|$))"
)
_INITIALS_STOP: Final[str] = rf"(?:{_NAME_STOP}|(?=\s+{_YEAR}))"
# "Smith, J. A." (APA, Nature), also "Smith, JA" and "Heuvel, M. van den".
_COMMA_AUTHOR: Final[re.Pattern[str]] = re.compile(
    rf"(?P<name>{_FAMILY}){_JUNIOR}?,\s*"
    rf"(?:{_POINTED}|{_PLAIN}{_INITIALS_STOP})"
    rf"(?:(?:\s+{_PARTICLES}){{1,2}}{_NAME_STOP})?{_JUNIOR}?"
)
# "Smith JA" (Vancouver), also "Smith J. A.". A PDF can lose the space behind
# an accent: "RenéR".
_SPACE_AUTHOR: Final[re.Pattern[str]] = re.compile(
    rf"(?P<name>{_FAMILY}){_JUNIOR}?(?:\s+|(?<=[ß-ÿ]))"
    rf"(?:{_POINTED}|{_PLAIN}){_JUNIOR}?{_INITIALS_STOP}"
)
# "Smith, John A." (Chicago), also "Kolk, Jan van der" and "Smith, John 2020.".
_GIVEN_AUTHOR: Final[re.Pattern[str]] = re.compile(
    rf"(?P<name>{_FAMILY}){_JUNIOR}?,\s+(?!{_INITIAL}){_WORD}"
    rf"(?:\s+(?:{_POINTED}|{_WORD})){{0,2}}(?:\s+{_PARTICLES}){{0,2}}"
    rf"{_JUNIOR}?(?:{_NAME_STOP}|(?=\s+{_YEAR}\.))"
)
# "J. A. Smith", "John A. Smith" (natbib); not "Smith JA".
_SPOKEN_AUTHOR: Final[re.Pattern[str]] = re.compile(
    rf"(?:{_POINTED}\s*|{_WORD}\s+){{1,4}}?"
    rf"(?:(?<=\.)|(?<=\.\s)|{_NO_INITIALS})(?!{_UPPER}(?:-{_UPPER})?\.)"
    rf"(?P<name>{_NAME_ONE})"
    rf"{_JUNIOR}?{_NAME_STOP}"
)
# The form of the first author, and those that the others can have: "Smith,
# J. A., and B. Lee", "Smith, John A., and Bo Lee".
_FORMS: Final[
    dict[str, tuple[re.Pattern[str], tuple[re.Pattern[str], ...]]]
] = {
    "comma": (
        _COMMA_AUTHOR, (_COMMA_AUTHOR, _SPOKEN_AUTHOR, _GIVEN_AUTHOR)),
    "space": (_SPACE_AUTHOR, (_SPACE_AUTHOR, _SPOKEN_AUTHOR)),
    "given": (
        _GIVEN_AUTHOR, (_SPOKEN_AUTHOR, _GIVEN_AUTHOR, _COMMA_AUTHOR)),
    "spoken": (_SPOKEN_AUTHOR, (_SPOKEN_AUTHOR, _SPACE_AUTHOR)),
}
# Between two authors, also where some are left out: "Lee, B., . . . Wu, C.".
_BETWEEN: Final[re.Pattern[str]] = re.compile(
    r"\.?\s*(?:[,;/]\s*(?:(?:…|\.\s?\.\s?\.)\s*,?\s*)?"
    rf"(?:{_AND}\s*)?|{_AND}\s*)"
)
# An author in none of the forms, between others: "deBrook, A.,".
_ODD_AUTHOR: Final[re.Pattern[str]] = re.compile(
    r"(?P<name>[^\W\d_][^\s,;.()\d]*(?:\s+[^\s,;.()\d]+){0,2})\s?,\s*"
    r"(?:\w\.(?:\s?\w\.)*,\s*)?"
)
# The beginning of an author at the end of a line: "and V. M.", "Smith,".
_CUT_AUTHOR: Final[re.Pattern[str]] = re.compile(
    rf"(?:{_BETWEEN.pattern}(?:{_POINTED}|{_FAMILY})?)?[\s.,:;]*"
)
_OTHERS: Final[re.Pattern[str]] = re.compile(rf"[,;]?{_ET_AL}")
# Authors without their first names: "Smith et al.", "Smith, & Lee".
_SURNAMES: Final[re.Pattern[str]] = re.compile(_authors(_NAME_ONE))
# More authors in a form that is not read, up to the date if there is one:
# "Smith, J., and the Ice Study Group (2020)". The last word is a name, and
# not one of a title.
_UNREAD: Final[re.Pattern[str]] = re.compile(
    rf"\s*(?:[,;]|{_AND})\s*[^\W\d_]"
    rf"(?:[^()\d.]{{2,120}}?\b{_UPPER}[\w'’-]*,?\s*"
    rf"(?P<date>\({_YEAR}[^()]{{0,20}}\)|(?<=,\s){_YEAR}(?=[.,:])))?"
)
_JUNIOR_END: Final[re.Pattern[str]] = re.compile(rf"{_JUNIOR}$")
# A dash for the authors of the entry before: "———, 2016.", "---. Ice.".
SAME_AUTHORS: Final[re.Pattern[str]] = re.compile(
    r"[—⸺⸻–_-]+(?:\s[—–_-]+)*(?=\s*(?:[.,:(]|(?:19|20)\d\d))"
)
# A name that stands right before the date: "The pandas development team.
# 2020.", "Ministry of Food, Farms and Forests (2020)", "van den Heuvel. 2020."
_GROUP_WORD: Final[str] = rf"(?:(?:{_UPPER}\.)+|[^\W\d][\w'’-]*|&)"
_BEFORE_DATE: Final[re.Pattern[str]] = re.compile(
    rf"{_PARTICLE}*(?={_UPPER}){_GROUP_WORD}(?:,?\s+{_GROUP_WORD}){{0,9}}"
    rf"(?=[.,:]?\s+(?:\({_YEAR}|{_YEAR}(?:[.,:]|\s+{_UPPER})))"
)
_SMALL_WORD: Final[re.Pattern[str]] = re.compile(
    rf"{_WORDS.ORGANIZATION_SMALL_WORDS}|{_PARTICLES}")
# A name up to the first stop: "World Bank. Water in cities. 2020."
_BEFORE_STOP: Final[re.Pattern[str]] = re.compile(
    rf"(?={_UPPER})[^.,:;()\d]{{2,100}}(?=[.,:;(]|$)"
)
# A name in capitals up to a colon: "KITE: Report of 2020", "KO/SB: Winds".
_BEFORE_COLON: Final[re.Pattern[str]] = re.compile(
    rf"{_UPPER}{{2,}}(?:[/-]{_UPPER}{{2,}})*(?=:\s)")
# The second name of an organization in brackets: "Kite Office (KO)", "KO (Kite
# Office)".
_SECOND_NAME: Final[re.Pattern[str]] = re.compile(
    rf"(?:{_UPPER}{{2,}}(?=\s*\({_UPPER}[^()\d]{{3,80}}\))"
    rf"|{_UPPER}[^(),.;:\d]{{3,80}}?(?=\s*\({_UPPER}{{2,}}\)))"
    r"(?P<second>\s*\([^()]*\))")
# A name that is no organization: "van den Heuvel", "P. van Emde Boas".
_PERSON: Final[re.Pattern[str]] = re.compile(rf"{_INITIAL}|{_NAME_ONE}$")
# What a list can print in front of an entry: "[Smith et al., 2020]".
_ENTRY_LABEL: Final[re.Pattern[str]] = re.compile(r"\[[^\[\]]+\]")
# The date behind the authors, or behind "(Eds.)": "(2020, May)", "2020a.",
# "Mar. 2020."; not in a title, "Smith, J. (1733) and his readers".
_DATE: Final[re.Pattern[str]] = re.compile(
    rf"(?:[.,]?\s*\(?(?i:{_WORDS.EDITORS})\b\.?\)?)?[.,:]?\s*"
    rf"(?:(?i:{_WORDS.MONTHS})\.?\s+)?"
    rf"(?P<date>\({_YEAR}[^()]{{0,20}}\)|{_YEAR}(?![\w–/-]))"
    rf"(?!\s+{_COMMON.AND}\s+(?!{_YEAR}))"
)
_YEAR_AND_SUFFIX: Final[re.Pattern[str]] = re.compile(
    rf"(?P<year>{_YEAR_NUMBER}|{_WORDS.UNDATED})(?P<suffix>[a-z]?)",
    re.I,
)
# Otherwise the last year in the entry. In a number, a range or an address it
# is none, and the day on which a page was read is not its date.
_ENTRY_YEAR: Final[re.Pattern[str]] = re.compile(
    rf"(?:^|(?<=[\s.,;(]))(?:1[89]\d{{2}}|20\d{{2}})[a-z]?(?=[.;:,)\s]|$)"
    rf"|\((?i:{_WORDS.UNDATED})\)"
)
_OTHER_DATES: Final[re.Pattern[str]] = re.compile(
    rf"\b(?i:{_WORDS.ACCESSED})\b[^()\[\]]{{0,20}}?(?:19|20)\d\d\b"
    r"|(?:https?://|\bdoi\b|\b10\.\d{4,9}/)\S+"
)
_AUTHORS_MANY: Final[int] = 3


@dataclass(frozen=True, slots=True)
class CitedWork:
    """One work an author-year marker cites.

    Attributes
    ----------
    first: str
        The first author's normalized surname, or the complete normalized
        name of an organization.
    second: str
        The second author's, when two are cited ("Smith and Lee"); else
        ``""``.
    authors: int | None
        Authors named: 1, 2, or 3 for three or more ("et al.", or three
        names); None for "and colleagues", who can also be one.
    year: str
        "2020", "n.d.", "in press" or "forthcoming".
    suffix: str
        The letter after the year ("a"), or ``""``.
    cited_as: str
        The work as printed ("Smith et al., 2020a").

    """

    first: str
    second: str
    authors: int | None
    year: str
    suffix: str
    cited_as: str


@dataclass(frozen=True, slots=True)
class AuthorYearMarker:
    """One author-year citation in a text.

    Attributes
    ----------
    start: int
        Where it starts: at "(" for a parenthetical marker, at the first
        name for a narrative one.
    end: int
        Where it ends, after ")".
    text: str
        The marker as printed.
    works: tuple[CitedWork, ...]
        The works it cites, in order.

    """

    start: int
    end: int
    text: str
    works: tuple[CitedWork, ...]


@dataclass(frozen=True, slots=True)
class EntryKey:
    """What a reference-list entry is cited by.

    Attributes
    ----------
    number: int
        The entry's number (printed or inferred).
    first: str
        The first author's normalized surname, or an organization's name.
    second: str
        The second author's, or ``""`` (one author, or not read).
    authors: int | None
        1, 2, or 3 for three or more; None when not read.
    year: str
        "2020", "n.d.", "in press" or "forthcoming".
    suffix: str
        The letter after the year, printed or given in list order
        (``entry_keys``), or ``""``.

    """

    number: int
    first: str
    second: str
    authors: int | None
    year: str
    suffix: str


@dataclass(frozen=True, slots=True)
class EntryHead:
    """The authors with which a reference begins, and the date behind them.

    Attributes
    ----------
    names: tuple[str, ...]
        The surnames as printed, or the one name of an organization.
    form: str
        How the first one is printed: "Smith, J. A." (``"comma"``), "Smith
        JA" (``"space"``), "Smith, John A." (``"given"``), "John A. Smith"
        or "J. A. Smith" (``"spoken"``), or any other name right before the
        date and organizations (``"group"``).
    authors: int | None
        1, 2, or 3 for three or more; None when not all are read, and for
        an organization.
    year: str
        The year right behind them, "n.d." or the like; ``""`` when the
        title or something else follows.
    suffix: str
        The letter after the year, or ``""``.
    names_end: int
        Where the authors end in the text.
    end: int
        Where the authors and the date end.

    """

    names: tuple[str, ...]
    form: str
    authors: int | None
    year: str
    suffix: str
    names_end: int
    end: int


def normalized_name(name: str) -> str:
    """Return a surname's last word, as compared between text and list.

    Parameters
    ----------
    name: str
        A surname as printed ("van den Heuvel", "García-López", "O’Brien").

    Returns
    -------
    str
        Its last word, without accents (also printed apart from the
        letter, "Fu¨ rth"), apostrophes, hyphens or case ("heuvel",
        "garcialopez", "obrien", "furth"). A line can end at a hyphen
        ("García- López") and put one into a name ("Mc- Lennan").
        ``""`` for an empty name.

    """

    name = re.sub(r"[¨´`ˆ˜¸]\s*", "", name.replace("’s", "").replace("'s", ""))
    name = re.sub(r"-\s+", "-", name)
    words = name.split()
    if not words:
        return ""
    plain = unicodedata.normalize("NFKD", words[-1].replace("ı", "i"))
    plain = re.sub(r"[¨´`ˆ˜¸]", "", plain)
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.sub(r"['’.-]", "", plain).casefold()


def _normalized_organization(name: str) -> str:
    """Compare every word of an organization's name, not just its last.

    Parameters
    ----------
    name: str
        The organization as printed, including optional leading "The".

    Returns
    -------
    str
        Its complete normalized name, with collapsed whitespace, and without
        a country in front of it or a short name behind it, which citations
        often leave out.

    """

    name = _COUNTRY.sub("", _SHORT_NAME.sub("", name))
    return " ".join(normalized_name(word) for word in name.split())


_PERSONAL_PARTICLES: Final[frozenset[str]] = frozenset({
    "van", "von", "de", "del", "den", "der", "di", "da", "du", "la", "le",
})


def _organization_name(name: str) -> bool:
    """Identify a corporate author without confusing personal name groups.

    Parameters
    ----------
    name: str
        Candidate author name, without its publication year.

    Returns
    -------
    bool
        True for institutional words (including two-word names), a
        corporate connective such as "of", a leading "The", or three
        title-case words without a personal-author conjunction. Personal
        surname particles and "Smith and Lee" are excluded.

    """

    words = name.split()
    lower = [word.casefold() for word in words]
    if len(words) < 2 or lower[0] in _PERSONAL_PARTICLES:
        return False
    return (
        lower[0] == _WORDS.THE.casefold()
        or bool(_WORDS.ORGANIZATION_WORDS.intersection(lower))
        or any(word in _WORDS.ORGANIZATION_LINKS for word in lower[1:-1])
        or (
            len(words) >= 3
            and all(word[0].isupper() for word in words)
            and _COMMON.AND not in lower
        )
    )


def _organization_author(name: str) -> str:
    """Return a corporate author without introductory prose, if present.

    Parameters
    ----------
    name: str
        A candidate organization, potentially preceded by "In" or "See".

    Returns
    -------
    str
        A recognized organization's name, or an empty string.

    """

    words = name.split()
    while len(words) > 2 and words[0].casefold() in _WORDS.NOT_NAMES:
        if words[0].casefold() == _WORDS.THE.casefold():
            break
        words.pop(0)
    candidate = " ".join(words)
    return candidate if _organization_name(candidate) else ""


def find_markers(
    text: str, organizations: Sequence[str] = (),
) -> list[AuthorYearMarker]:
    """Return the author-year markers in a text.

    Parameters
    ----------
    text: str
        A sentence or passage.
    organizations: Sequence[str], optional
        Names of several words that the list has (``organizations_in``), such
        as "Kite contributors", which nothing else tells from other words.
        Defaults to none.

    Returns
    -------
    list[AuthorYearMarker]
        Parenthetical markers ("(Smith 2020; Lee et al., 2019a, b)", with
        an optional prefix such as "e.g." and locators such as "p. 5", and
        words after the last work ignored: "(Smith 2020 for a review)")
        and narrative ones ("Smith et al. (2020)", "Smith and Lee
        (2020a, 2021)"), also with square brackets ("[Smith 2020]",
        "Smith et al. [2020]"), in order. A name that is a common word
        ("Phase", "Figure", a month) is not taken for an author.

    """

    found: list[AuthorYearMarker] = []

    def taken(match: re.Match[str]) -> bool:
        """Return whether a marker was found there already.

        Parameters
        ----------
        match: re.Match[str]
            What could be a marker.

        Returns
        -------
        bool
            Whether it shares letters with one in ``found``.

        """

        return any(marker.start < match.end() and match.start() < marker.end
                   for marker in found)

    known = r"(?<!\w)(?P<authors>(?i:" + "|".join(
        r"\s+".join(map(re.escape, name.split()))
        for name in sorted(organizations, key=len, reverse=True)
    ) + "))" if organizations else r"(?!)"
    for match in re.finditer(
            rf"{known}(?:['’]s)?\s+[(\[](?P<years>{_YEARS})[)\]]", text):
        found.append(AuthorYearMarker(
            match.start(), match.end(), match[0],
            _works(match["authors"], match["years"], organization=True)))
    for match in _ORGANIZATION_NARRATIVE.finditer(text):
        if taken(match):
            continue
        authors = _organization_author(match["authors"])
        if not authors:
            continue
        works = _works(authors, match["years"], organization=True)
        if works:
            start = match.end("authors") - len(authors)
            found.append(AuthorYearMarker(
                start, match.end(), text[start:match.end()], works
            ))
    for match in _NARRATIVE.finditer(text):
        if taken(match):
            continue
        authors = match["authors"]
        # "However, Smith and Lee (2020)": the opener is not an author.
        while (opener := re.match(r"(\S+?)\s*,\s+", authors)) and (
            opener.group(1).casefold() in _WORDS.NOT_NAMES
            or opener.group(1).casefold().endswith(_WORDS.ADVERB_END)
        ):
            authors = authors[opener.end():]
        works = _works(authors, match["years"])
        if works:
            start = match.start("authors") + len(match["authors"]) - len(
                authors
            )
            found.append(AuthorYearMarker(
                start, match.end(), text[start:match.end()], works
            ))
    for brackets in _BRACKETS:
        for match in brackets.finditer(text):
            if taken(match):
                continue
            works = _parenthetical(match["inner"], known)
            if works:
                found.append(AuthorYearMarker(
                    match.start(), match.end(), match.group(), works
                ))
    return sorted(found, key=lambda marker: marker.start)


def organizations_in(entries: Iterable[str]) -> list[str]:
    """Return the names of organizations that stand in front of references.

    Parameters
    ----------
    entries: Iterable[str]
        The entries of a list.

    Returns
    -------
    list[str]
        Names of several words right before the date or with a word that only
        organizations have: "Kite contributors", "Museum of Strings".

    """

    heads = filter(None, map(read_head, entries))
    return list(dict.fromkeys(
        head.names[0] for head in heads
        if head.form == "group" and " " in head.names[0]))


def _parenthetical(inner: str, known: str) -> tuple[CitedWork, ...]:
    """Return the works cited inside one pair of brackets.

    Parameters
    ----------
    inner: str
        The text between the brackets.
    known: str
        The pattern of the names of organizations that the list has.

    Returns
    -------
    tuple[CitedWork, ...]
        The works of each ";"-separated group: each work that starts the
        group or follows a space or comma ("data from Wang et al., 2020",
        "e.g., Smith 2020, Lee 2021") and ends it, a comma, or comes before
        lowercase words ("Smith 2020 for a review"); or, for a group that
        is only a name and year, an organisation ("The pandas development
        team, 2020").

    """

    works: list[CitedWork] = []
    for group in _SHORT_NAME.sub("", inner).split(";"):
        matches: list[tuple[int, int, tuple[CitedWork, ...]]] = []
        organizations: list[tuple[int, int]] = []
        for match in (*re.finditer(
                rf"{known},?\s+(?P<years>{_YEARS})", group,
        ), *_ORGANIZATION.finditer(group)):
            authors = match["authors"] if match.re is not _ORGANIZATION else (
                _organization_author(match["authors"]))
            if not authors or any(start < match.end() and match.start() < end
                                  for start, end in organizations):
                continue
            organizations.append(match.span())
            matches.append((
                match.start(), match.end(),
                _works(authors, match["years"], organization=True),
            ))
        for match in _GROUP_WORK.finditer(group):
            if any(start < match.end() and match.start() < end
                   for start, end in organizations):
                continue
            matches.append((
                match.start(), match.end(),
                _works(match["authors"], match["years"]),
            ))
        for _, _, cited in sorted(matches):
            works.extend(cited)
    return tuple(works)


def _names(authors: str) -> list[str]:
    """Return the surnames of a group of authors.

    Parameters
    ----------
    authors: str
        The group as printed: "Smith, Lee, et al.", "Smith and Lee".

    Returns
    -------
    list[str]
        "Smith" and "Lee".

    """

    return [
        name for name in _NAME_SPLIT.split(
            re.sub(f",?{_ET_AL}$", "", authors)) if name.strip()
    ]


def _works(
    authors: str, years: str, *, organization: bool = False
) -> tuple[CitedWork, ...]:
    """Return the works an author group and its years cite.

    Parameters
    ----------
    authors: str
        The names as printed ("Smith et al.", "Smith and Lee").
    years: str
        The years as printed ("2020a, b, 2021").
    organization: bool, optional
        Treat the full author name as an organization, rather than as a
        personal surname. Defaults to False.

    Returns
    -------
    tuple[CitedWork, ...]
        One work per year (a lone letter takes the year before it); empty
        when the first name is a common word.

    """

    # A line can divide a name: "Heu- vel", "García- López".
    authors = re.sub(r"-\s+", "-", re.sub(r"-\s+(?=[a-zß-ÿ])", "", authors))
    if organization:
        first = _normalized_organization(authors)
        second, count = "", 1
    else:
        others = re.search(_ET_AL + "$", authors)
        names = _names(authors)
        if names and len(names[0].split()) > 1 and (
            names[0].split()[0].casefold() in _WORDS.NOT_NAMES
        ):
            names[0] = names[0].split(maxsplit=1)[1]
        if not names or names[0].split()[
                0].casefold() in _WORDS.NOT_NAMES or any(
            name.split()[-1].casefold() in _WORDS.NOT_NAMES for name in names
        ):
            return ()
        count = min(len(names), _AUTHORS_MANY) if not others else (
            _AUTHORS_MANY if others[0].split()[0] == "et" else None)
        first = normalized_name(names[0])
        second = normalized_name(names[1]) if len(names) > 1 else ""
    works: list[CitedWork] = []
    year = ""
    for item in re.split(r"\s*,\s*", years.strip()):
        parts = _YEAR_ITEM.match(" ".join(item.split()).casefold())
        if parts is None:
            continue
        if parts["year"]:
            year = {"n. d.": "n.d."}.get(parts["year"], parts["year"])
        if not year:
            continue
        suffix = parts["suffix"] or ""
        cited_as = f"{authors.strip()}, {year}{suffix}"
        works.append(CitedWork(first, second, count, year, suffix, cited_as))
    return tuple(works)


def read_head(text: str, form: str = "") -> EntryHead | None:
    """Read the authors with which a reference begins, and the date.

    Parameters
    ----------
    text: str
        A reference as printed, or its beginning.
    form: str, optional
        The form that the authors have in the other references of the list
        (``EntryHead.form``). It counts if the text can be read so: "Smith J.
        Ice. Nature" begins with a surname and an initial or, in another
        list, with the full name of J. Ice. Defaults to none.

    Returns
    -------
    EntryHead | None
        The authors, otherwise in the form that reads most of the text: of
        "John A. Smith", "John A" is not a surname with an initial. None
        when the text does not begin with a name that can be told from a
        title.

    """

    if two := _SECOND_NAME.match(text):
        short = len(two["second"])
        head = read_head(text[:two.start("second")] + text[two.end():], form)
        return head and replace(
            head, names_end=head.names_end + short, end=head.end + short)
    fits = form in _FORMS and _FORMS[form][0].match(text)
    names, end, read = [], 0, ""
    for name in (form,) if fits else _FORMS:
        found, stop = _read_authors(text, name)
        # "Ana García, Bo Lee, and Carl Wu" are three persons, and "García
        # López, María José" is one.
        if stop > end or stop == end and len(found) > max(2, len(names)):
            names, end, read = found, stop, name
    form, others = read, False
    # "U.S. Food and Drug Administration" are no two persons.
    if (len(names) < 2 or _WORDS.ORGANIZATION_WORDS.intersection(
            map(str.casefold, names))) and form in ("", "spoken") and (
            group := _group_author(text, bool(names))):
        names, form, end = [group[0].strip(" .")], "group", group.end()
        if _SURNAMES.fullmatch(names[0]):
            others = bool(re.search(_ET_AL + "$", names[0]))
            names = _names(names[0])
    first, *rest = names[0].split() if names else ("",)
    if not names or form != "group" and rest and (
            first.casefold() in _WORDS.NOT_NAMES):
        return None  # "In Smith, J., Kites of the north" goes on.
    authors = min(len(names), _AUTHORS_MANY) if (
        form != "group" or len(names) > 1) else None
    if others:
        authors = _AUTHORS_MANY
    elif more := _OTHERS.match(text, end):
        authors, end = _AUTHORS_MANY, more.end()
    date = _DATE.match(text, end)
    if unread := date is None and _UNREAD.match(text, end):
        date = unread if unread["date"] else None
    if unread and authors != _AUTHORS_MANY:
        authors = None
    year, suffix = _year(date["date"]) if date else ("", "")
    return EntryHead(
        tuple(names), form, authors, year, suffix, end,
        date.end() if date else end,
    )


def with_authors(entries: Sequence[str]) -> list[str]:
    """Return entries with names in place of a dash for the same authors.

    Parameters
    ----------
    entries: Sequence[str]
        The entries of a list in their order, as printed.

    Returns
    -------
    list[str]
        "Smith, J., 2016. Ice." for "———, 2016. Ice." below an entry of Smith.
        An entry stays as it is if the authors above cannot be read.

    """

    form = usual_form(map(read_head, entries))
    full: list[str] = []
    for entry in entries:
        dash = SAME_AUTHORS.match(entry)
        head = read_head(full[-1], form) if dash and full else None
        if head is not None:
            names = full[-1][:head.names_end]
            rest = entry[dash.end():].lstrip()
            if names[-1] == rest[0] == ".":
                rest = rest[1:]
            entry = f"{names}{'' if rest[0] in '.,: ' else ' '}{rest}"
        full.append(entry)
    return full


def only_head(text: str) -> bool:
    """Return whether a text has authors and perhaps their date, and no more.

    Parameters
    ----------
    text: str
        The beginning of a reference, such as its first lines.

    Returns
    -------
    bool
        True for "Smith, J. (2020)." and "Smith, J., Lee, B., and V. M.",
        where the last author goes on in the next line. False when the
        words before the date cannot be read, because they could be a title.

    """

    head = read_head(text)
    if head is None or head.year and (
            head.authors is None and head.form != "group"):
        return False
    return bool(_CUT_AUTHOR.fullmatch(text, head.end))


def usual_form(heads: Iterable[EntryHead | None]) -> str:
    """Return the form in which most references of a list name persons.

    Parameters
    ----------
    heads: Iterable[EntryHead | None]
        The beginnings of its references (``read_head``).

    Returns
    -------
    str
        The most frequent ``EntryHead.form`` other than that of
        organizations; ``""`` without any.

    """

    forms = Counter(
        head.form for head in heads if head and head.form != "group")
    return max(forms, key=forms.__getitem__, default="")


def _group_author(text: str, person: bool) -> re.Match[str] | None:
    """Find an organization with which a reference begins.

    Parameters
    ----------
    text: str
        A reference as printed, or its beginning.
    person: bool
        Whether the text can begin with a full name as well: "World Bank".

    Returns
    -------
    re.Match[str] | None
        Any name right before the date, if it is no person's ("The pandas
        development team. 2020."); otherwise a name with a word that only
        organizations have, before the first stop. None for the words of a
        title.

    """

    match = _BEFORE_DATE.match(text)
    if match:
        words = match[0].split()
        plain = [
            word.casefold() for word in words
            if not word.isupper() and word != _WORDS.THE
        ]
        if plain and not _WORDS.NOT_NAMES.isdisjoint((plain[0], plain[-1])):
            return None  # "October 2024": the head of a page.
        if text[match.end()] not in ".:" and (
            words[-1] not in _WORDS.ORGANIZATION_WORDS and any(
                word[0].islower() and not _SMALL_WORD.fullmatch(word)
                for word in words)
        ):
            return None  # "We fly them as Smith (2020)": a sentence.
        return None if person and not _organization_name(match[0]) else match
    match = _BEFORE_COLON.match(text)
    if match and match[0].casefold() not in _WORDS.NOT_NAMES:
        return match
    match = _BEFORE_STOP.match(text)
    words = match[0].split() if match else []
    # Not "The office counts all kites".
    return match if any(
        word.casefold() in _WORDS.ORGANIZATION_WORDS
        and (word[0].isupper() or place == len(words))
        for place, word in enumerate(words, 1)) else None


def _read_authors(text: str, form: str) -> tuple[list[str], int]:
    """Read authors one after the other in one form.

    Parameters
    ----------
    text: str
        A reference as printed, or its beginning.
    form: str
        The form of the first author, which decides on that of the others.

    Returns
    -------
    tuple[list[str], int]
        Their surnames, and where the last one ends. An author that cannot
        be read counts if another one follows.

    """

    first, others = _FORMS[form]
    names, end = [], 0
    match = first.match(text)
    while match:
        names.append(_JUNIOR_END.sub("", match["name"]))
        end = match.end()
        if (between := _BETWEEN.match(text, end)) is None:
            break
        if form == "given" and ";" in between[0]:
            others = (_GIVEN_AUTHOR,)  # "Smith, John; García López, Ana"
        match = _first_match(others, text, between.end())
        if match is None and form != "spoken" and (
                odd := _ODD_AUTHOR.match(text, between.end())):
            match = _first_match(others, text, odd.end())
            if match:
                names.append(odd["name"])
    return names, end


def _first_match(
    patterns: Sequence[re.Pattern[str]], text: str, start: int,
) -> re.Match[str] | None:
    """Return the match of the first pattern that fits at a place.

    Parameters
    ----------
    patterns: Sequence[re.Pattern[str]]
        The patterns, in the order in which they are tried.
    text: str
        The text.
    start: int
        The place.

    Returns
    -------
    re.Match[str] | None
        The match, or None.

    """

    return next(filter(None, (
        pattern.match(text, start) for pattern in patterns)), None)


def _year(date: str) -> tuple[str, str]:
    """Return the year of a printed date and its letter.

    Parameters
    ----------
    date: str
        A text with a year: "(2020a)", "2020", "(n. d.)".

    Returns
    -------
    tuple[str, str]
        "2020" and "a", or "n.d." and "".

    """

    found = _YEAR_AND_SUFFIX.search(date)
    year = " ".join(found["year"].split()).casefold()
    return {"n. d.": "n.d."}.get(year, year), found["suffix"].casefold()


def entry_key(number: int, entry: str, form: str = "") -> EntryKey | None:
    """Return what one reference-list entry is cited by.

    Parameters
    ----------
    number: int
        The entry's number.
    entry: str
        The entry as printed, also with its label in front: "[Smith et al.,
        2020] Jo Smith, …".
    form: str, optional
        The form of the authors in the rest of the list (``read_head``).
        Defaults to none.

    Returns
    -------
    EntryKey | None
        Its first and second surnames and number of authors
        (``read_head``; for other styles, the name before the first comma),
        year and printed suffix; an organization's complete normalized name
        ("The pandas development team. 2020."). The year is the one behind
        the authors, otherwise the last one of the entry. None without a
        year or a first author. A label says itself how the entry is cited.

    """

    if label := _ENTRY_LABEL.match(entry):
        if markers := find_markers(label[0]):
            work = markers[0].works[0]
            return EntryKey(number, work.first, work.second, work.authors,
                            work.year, work.suffix)
        entry = entry[label.end():].lstrip()
    head = read_head(entry, form)
    if head is None:
        name = entry.split(",", 1)[0].split("(", 1)[0].strip()
        if len(name.split()) > 6 and not _organization_name(name):
            return None
        head = EntryHead((name,), "group", None, "", "", 0, 0)
    year, suffix = head.year, head.suffix
    if not year:
        dates = _ENTRY_YEAR.findall(_OTHER_DATES.sub(" ", entry))
        year, suffix = _year(dates[-1]) if dates else ("", "")
    first = (
        _normalized_organization(head.names[0])
        if head.form == "group" and (
            _organization_name(head.names[0])
            or not _PERSON.match(head.names[0]))
        else normalized_name(head.names[0])
    )
    if not first:
        return None
    second = normalized_name(head.names[1]) if len(head.names) > 1 else ""
    return EntryKey(number, first, second, head.authors, year, suffix)


def entry_keys(entries: Sequence[tuple[int, str]]) -> list[EntryKey]:
    """Return the keys of a reference list, with suffixes given in order.

    Parameters
    ----------
    entries: Sequence[tuple[int, str]]
        Each entry's number and text, in list order.

    Returns
    -------
    list[EntryKey]
        One per entry with a year and a first author. Entries of the same
        first author, author count and year, none with a printed suffix,
        are given "a", "b", ... in list order, as author-year styles print
        them in the text.

    """

    form = usual_form(read_head(text) for _, text in entries)
    keys = [
        key for number, text in entries
        if (key := entry_key(number, text, form)) is not None
    ]
    groups: dict[tuple[str, int | None, str], list[int]] = defaultdict(list)
    for index, key in enumerate(keys):
        groups[(key.first, key.authors, key.year)].append(index)
    for (_, _, year), indexes in groups.items():
        if year and len(indexes) > 1 and not any(
                keys[i].suffix for i in indexes):
            for letter, index in zip("abcdefghijklmnopqrstuvwxyz", indexes):
                keys[index] = replace(keys[index], suffix=letter)
    return keys


def resolve(work: CitedWork, keys: Sequence[EntryKey]) -> tuple[int, ...]:
    """Return the entries a cited work can be.

    Parameters
    ----------
    work: CitedWork
        One work a marker cites.
    keys: Sequence[EntryKey]
        The reference list's keys (``entry_keys``).

    Returns
    -------
    tuple[int, ...]
        The numbers of entries with the same first author, year (one of
        two, as in "1950/2020") and suffix (when printed), or of those
        without a year. Known author counts and second authors must agree;
        unknown author counts remain possible candidates. Empty when no
        entry is compatible with the citation.

    """

    same = [
        key for key in keys if _same_author(work, key)
        and (None in (key.authors, work.authors)
             or key.authors == work.authors)
        and (not work.second or not key.second or key.second == work.second)
    ]
    years = set(work.year.split("/"))
    found = [
        key for key in same if years.intersection(key.year.split("/"))
        and (not work.suffix or key.suffix == work.suffix)
    ] or [key for key in same if not key.year]
    return tuple(key.number for key in found)


def without_first(work: CitedWork) -> CitedWork | None:
    """Return a cited work without the first of its names.

    Parameters
    ----------
    work: CitedWork
        A work that fits no entry.

    Returns
    -------
    CitedWork | None
        "Smith et al., 2020" for "KITE, Smith et al., 2020": what is cited
        can stand before its authors. None when it has one name only.

    """

    names, _, year = work.cited_as.rpartition(",")
    _, comma, rest = names.partition(",")
    return next(iter(_works(rest.strip(), year)), None) if comma else None


def _same_author(work: CitedWork, key: EntryKey) -> bool:
    """Return whether a cited work has the first author of an entry.

    Parameters
    ----------
    work: CitedWork
        The cited work.
    key: EntryKey
        What the entry is cited by.

    Returns
    -------
    bool
        True for the same name, and for the short name of an organization:
        the first letters of its words, or at least three of them. "CDC"
        means the "Centers for Disease Control and Prevention". Words of up
        to three letters do not count.

    """

    if work.first == key.first:
        return True
    words = key.first.split()
    short = work.cited_as.rpartition(",")[0].isupper() and len(words) > 1
    letters = "".join(word[0] for word in words if len(word) > 3)
    return short and (letters == work.first or (
        len(work.first) > 2 and letters.startswith(work.first)))
