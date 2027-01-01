"""Check a document's consistency and style in code, and build its glossary.

Private to ``writing_check``. Some problems are only visible across the
whole document, where a model reading one paragraph cannot see them, and
are found reliably by code:

- **Acronyms**: used before they are defined, defined twice, or explained
  only in another part. The abstract is read on its own, as journals
  expect it to define its acronyms again; captions, keywords, lists of
  references and what stands before the abstract are not read for
  acronyms. Those without a definition are listed apart, because code
  cannot tell them from names.
- **Terms written several ways**: "data set", "data-set" and "dataset";
  the less frequent forms are reported, with the most frequent as the
  suggestion. URLs, file names and code names are not counted.
- **US and UK spelling**: the variant used less is reported.
- **Promotional words** ("novel", "unprecedented"), **repeated words**
  ("the the") and **long sentences**.

The same pass builds the glossary given to every model call, so that the
model keeps the authors' acronyms, terms and spelling.

Key Features
------------

- **No model call**

    Instant, and the same on every run.

- **Findings shaped like the model's**

    Each finding has a paragraph, a line, a level, the original words, a
    suggestion and a reason.

Module Structure
----------------

- ``Finding``, ``UndefinedAcronym`` and ``Glossary``

    One problem found, an acronym that may be a name, and what the model is
    told about the document.

- ``LEVEL_GRAMMAR``, ``LEVEL_STYLE`` and ``LEVEL_CONSISTENCY``

    The kinds of findings.

- ``check_document``

    Every check of this module, and the glossary.

- ``make_finding``

    A finding placed at the source line of its words, for any check.

- ``sentences``

    A paragraph's sentences, with where each starts.

Examples
--------
>>> from pathlib import Path
>>> from kilin.tools.writing_check._document import read_document
>>> from kilin.tools.writing_check._checks import check_document
>>> document = read_document(Path("a.txt"), "We used the the tool.")
>>> [finding.check for finding in check_document(document)[0]]
['repeated word']

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
import re
from typing import Final

from kilin.tools._shared.references import reference_lines
from . import _configuration as _config
from ._document import Document, Paragraph
from ._scope import Scope, _abstract_scope
from .languages import DOCUMENTS as _PAPER, MESSAGES as _WORDS

__all__ = [
    "LEVEL_CONSISTENCY",
    "LEVEL_GRAMMAR",
    "LEVEL_STYLE",
    "Finding",
    "Glossary",
    "UndefinedAcronym",
    "check_document",
    "make_finding",
    "sentences",
]

LEVEL_GRAMMAR: Final[str] = "grammar"
LEVEL_STYLE: Final[str] = "style"
LEVEL_CONSISTENCY: Final[str] = "consistency"

# An acronym: two or more capitals, possibly after one lowercase letter
# ("fMRI") and with digits ("H2O" is not one, "COVID19" is), and a plural
# "s" ("GPUs").
_ACRONYM: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w-])(?P<short>[a-z]?[A-Z][A-Z0-9]*[A-Z][A-Z0-9]*)s?(?![\w-])"
)
# The words behind an acronym up to the next sign, and the sign in front of
# them, if any: "SD, standard deviation; SEM = standard error of the mean".
_BEHIND: Final[re.Pattern[str]] = re.compile(
    r"\s*(?P<sign>[,:=(\[–—]|-\s)?\s*(?P<words>[^;:=()\[\]—]+?)\s*"
    r"(?:[;:=()\[\]—]|\s–|[,.](?=\s|$)|$)"
)
# What stands between the cells of a table or the arguments of a command:
# "| ROV | remotely operated vehicle |", "\acro{ROV}{remotely ...}".
_CELLS: Final[re.Pattern[str]] = re.compile(r"\s*[|&{}*][\s|&{}*]*")
_PIECES: Final[re.Pattern[str]] = re.compile(r"[A-Za-z][a-z]*|[A-Z]+")
_WORD: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
# Not words for the terms check: URLs, file names and code names
# ("example.org/page", "run_model.py", "model2", "loadData").
_CODE: Final[re.Pattern[str]] = re.compile(
    r"\S*(?:://|www\.|\w\.\w|_|[A-Za-z]\d|\d[A-Za-z]|[a-z][A-Z])\S*"
)
_REPEATED: Final[re.Pattern[str]] = re.compile(
    r"\b(?P<word>[A-Za-z]+)\s+(?P=word)\b", re.IGNORECASE
)
# A caption is often a list of panels or phrases ("a The model; b The
# fit"), so the length rule counts each part between ".", ";" and ":".
_CAPTION_PART: Final[re.Pattern[str]] = re.compile(r"(?<=[.;:])\s+")
# More words than an abstract has. A section "Abstract" with more goes on
# into the text, because the heading behind it was not recognized.
_ABSTRACT_WORDS_MAX: Final[int] = 500
# What stands for "\cite{...}" in the readable text. It is no word of a
# sentence.
_CITATION: Final[re.Pattern[str]] = re.compile(r"\s*\[cite\]")
# Words shown at the start of a long sentence in its finding.
_SENTENCE_START_WORDS: Final[int] = 8


@dataclass(frozen=True, slots=True)
class Finding:
    """One problem found in the document.

    Attributes
    ----------
    paragraph: int
        Index of its paragraph in ``Document.paragraphs``.
    line: int
        Its source line, or the paragraph's first line when the words
        cannot be found in the source as written.
    level: str
        ``grammar``, ``style`` or ``consistency``.
    check: str
        Which check found it ("acronym", "term", "spelling", ...).
    original: str
        The words as they appear in the paragraph's readable text.
    suggestion: str
        What to write instead, or ``""`` when the finding only flags.
    reason: str
        One line explaining it.
    offset: int
        Where the words start in the paragraph's readable text, to keep
        findings on one line in reading order.

    """

    paragraph: int
    line: int
    level: str
    check: str
    original: str
    suggestion: str
    reason: str
    offset: int = 0


@dataclass(frozen=True, slots=True)
class UndefinedAcronym:
    """An acronym for which no definition was found.

    It can also be a name, a unit or a word in capitals, which needs none.
    So it is no finding: the sentence lets the reader judge.

    Attributes
    ----------
    short: str
        The acronym.
    paragraph: int
        Index in ``Document.paragraphs`` of the paragraph where it first
        stands.
    line: int
        Its source line.
    sentence: str
        The sentence around it, as the readable text has it.
    word: int
        Which word of the sentence holds it, from zero.

    """

    short: str
    paragraph: int
    line: int
    sentence: str
    word: int


@dataclass(frozen=True, slots=True)
class Glossary:
    """What every model call is told about the document.

    Attributes
    ----------
    acronyms: dict[str, str]
        Each defined acronym and its long form.
    terms: dict[str, str]
        Each term written several ways, by its preferred form, mapped to
        that form ("data set" to "dataset").
    spelling: str
        ``US``, ``UK``, or ``""`` when the document shows neither.

    """

    acronyms: dict[str, str] = field(default_factory=dict)
    terms: dict[str, str] = field(default_factory=dict)
    spelling: str = ""

    def describe(self) -> str:
        """Return the glossary as lines for a prompt.

        Returns
        -------
        str
            One line per kind of entry, or ``""`` when it is empty.

        """

        lines = []
        if self.acronyms:
            listed = "; ".join(
                f"{short} = {long}" for short, long in self.acronyms.items()
            )
            lines.append(f"Acronyms defined in the document: {listed}.")
        preferred = sorted(set(self.terms.values()))
        if preferred:
            lines.append(
                "Terms the document writes this way: "
                + ", ".join(f"“{term}”" for term in preferred) + "."
            )
        if self.spelling:
            lines.append(f"Spelling: {self.spelling} English.")
        return "\n".join(lines)


def check_document(
    document: Document,
) -> tuple[list[Finding], list[UndefinedAcronym], Glossary]:
    """Run every code check on a document.

    Parameters
    ----------
    document: Document
        The document, read by ``read_document``.

    Returns
    -------
    tuple[list[Finding], list[UndefinedAcronym], Glossary]
        The findings and the acronyms without a definition, both in document
        order, and the glossary for the model calls. An acronym that stands
        in the abstract and in the text is listed for each of them.

    """

    paragraphs = document.paragraphs
    acronyms, acronym_findings, undefined = _acronyms(document)
    terms, term_findings = _terms(paragraphs)
    spelling, spelling_findings = _spelling(paragraphs)
    findings = [
        *acronym_findings, *term_findings, *spelling_findings,
        *_promotional(paragraphs), *_repeated(paragraphs),
        *_long_sentences(paragraphs),
    ]
    findings.sort(
        key=lambda found: (found.paragraph, found.line, found.offset)
    )
    return findings, undefined, Glossary(acronyms, terms, spelling)


def _abstract_paragraphs(document: Document) -> frozenset[int]:
    """Return the paragraphs of the abstract.

    Parameters
    ----------
    document: Document
        The document.

    Returns
    -------
    frozenset[int]
        Paragraph indices in a section titled "Abstract". Without such a
        section, or if it is too long for an abstract, the paragraph that
        "check the abstract" means.

    """

    found = frozenset(
        index for index, paragraph in enumerate(document.paragraphs)
        if paragraph.section is not None
        and document.sections[paragraph.section].title.casefold()
        == _PAPER.ABSTRACT
    )
    words = sum(
        len(document.paragraphs[index].text.split()) for index in found
    )
    if 0 < words <= _ABSTRACT_WORDS_MAX:
        return found
    scope = _abstract_scope(document)
    return frozenset(scope.paragraphs if isinstance(scope, Scope) else ())


def _unread_paragraphs(
    document: Document, abstract: frozenset[int]
) -> frozenset[int]:
    """Return the paragraphs around the text that have no sentences.

    Nobody defines an acronym there, and addresses look like one.

    Parameters
    ----------
    document: Document
        The document.
    abstract: frozenset[int]
        Paragraphs of the abstract.

    Returns
    -------
    frozenset[int]
        Paragraph indices of keywords, and of the title, the authors and
        their addresses: what stands before the abstract, in no section or
        in the one around it ("# Title"). Other sections before a late
        abstract are read.

    """

    paragraphs, sections = document.paragraphs, document.sections
    first = min(abstract, default=0)
    return frozenset(
        index for index, paragraph in enumerate(paragraphs)
        if paragraph.keywords or index < first and (
            paragraph.section is None
            or sections[paragraph.section].end_line
            >= paragraphs[first].start_line
        )
    )


def _reference_paragraphs(document: Document) -> frozenset[int]:
    """Return the paragraphs in lists of references.

    Parameters
    ----------
    document: Document
        The document.

    Returns
    -------
    frozenset[int]
        Paragraph indices. A list ends with the section that it stands in
        at the latest, so that the text behind it is read.

    """

    lines = {
        section.start_line: section.title for section in document.sections
    }
    for paragraph in document.paragraphs:
        lines.update(enumerate(
            paragraph.source.split("\n"), paragraph.start_line
        ))
    text = "\n".join(
        lines.get(number, "") for number in range(1, max(lines, default=0) + 1)
    )
    listed: set[int] = set()
    for first, last in reference_lines(text):
        last = min([last, *(
            section.end_line for section in document.sections
            if section.start_line <= first <= section.end_line
        )])
        listed.update(range(first, last + 1))
    return frozenset(
        index for index, paragraph in enumerate(document.paragraphs)
        if paragraph.start_line in listed
    )


@dataclass(slots=True)
class _Part:
    """What a part of a document says about its acronyms.

    A place is the index of a paragraph and the offset in its readable text,
    so that two places can be compared.

    Attributes
    ----------
    long_forms: dict[str, str]
        The long form of each acronym, from its first definition.
    defined: dict[str, tuple[int, int]]
        Where each acronym is first defined.
    repeated: list[tuple[str, str, tuple[int, int]]]
        Each further definition: the acronym, its long form and the place.
    used: dict[str, tuple[int, int]]
        Where each acronym first stands without a definition, unless the
        words beside it or beside an earlier one explain it.
    explained: set[str]
        Acronyms that the words beside them explain (``_explained``).

    """

    long_forms: dict[str, str] = field(default_factory=dict)
    defined: dict[str, tuple[int, int]] = field(default_factory=dict)
    repeated: list[tuple[str, str, tuple[int, int]]] = field(
        default_factory=list)
    used: dict[str, tuple[int, int]] = field(default_factory=dict)
    explained: set[str] = field(default_factory=set)


def _read_part(
    paragraphs: Sequence[Paragraph], indices: Sequence[int]
) -> _Part:
    """Read the acronyms of some paragraphs and their definitions.

    Parameters
    ----------
    paragraphs: Sequence[Paragraph]
        The document's paragraphs.
    indices: Sequence[int]
        Those of the part, in order.

    Returns
    -------
    _Part
        Its acronyms, but for those that are commonly known.

    """

    part = _Part()
    for index in indices:
        text = paragraphs[index].text
        for match in _ACRONYM.finditer(text):
            short, place = match["short"], (index, match.start())
            if short.casefold() in _config.KNOWN_ACRONYMS:
                continue
            long_form = _definition(text, match)
            if long_form and short in part.defined:
                part.repeated.append((short, long_form, place))
            elif long_form:
                part.long_forms[short] = long_form
                part.defined[short] = place
            elif _explained(text, match):
                part.explained.add(short)
            elif short not in part.explained:
                part.used.setdefault(short, place)
    return part


def _acronyms(
    document: Document,
) -> tuple[dict[str, str], list[Finding], list[UndefinedAcronym]]:
    """Find acronyms used before definition, not defined, or redefined.

    Parameters
    ----------
    document: Document
        The document.

    Returns
    -------
    tuple[dict[str, str], list[Finding], list[UndefinedAcronym]]
        Each acronym's long form, from its first definition; the findings:
        the first use before a definition, each definition after the
        first, and the first use in the abstract or in the text if only the
        other one or a caption has a definition; and the first use of each
        acronym that nothing defines or explains, unless it is commonly
        known.

    """

    paragraphs = document.paragraphs
    abstract = _abstract_paragraphs(document)
    references = _reference_paragraphs(document)
    unread = references | _unread_paragraphs(document, abstract)
    # Captions are left out: a caption may define its acronyms again, and
    # where it is printed is not where it is read.
    body = [
        i for i in range(len(paragraphs))
        if not paragraphs[i].caption and i not in unread
    ]
    in_abstract = _read_part(paragraphs, [i for i in body if i in abstract])
    in_text = _read_part(paragraphs, [i for i in body if i not in abstract])
    captions = _read_part(paragraphs, [
        i for i in range(len(paragraphs)) if paragraphs[i].caption
    ])
    # A list of abbreviations can stand on the first page.
    front = _read_part(paragraphs, sorted(unread - references))
    explained = set(front.defined).union(
        *(part.explained for part in (in_abstract, in_text, captions, front))
    )
    # So can a table, or a command that prints the long forms.
    for line in document.others:
        cells = _CELLS.sub(" = ", line)
        explained.update(
            match["short"] for match in _ACRONYM.finditer(cells)
            if _spelled_beside(cells, match)
        )
    long_forms: dict[str, str] = {}
    findings = []
    undefined = []
    for part, other, only_there in (
        (in_abstract, in_text, _WORDS.ONLY_IN_TEXT),
        (in_text, in_abstract, _WORDS.ONLY_IN_ABSTRACT),
    ):
        for short, long_form in part.long_forms.items():
            long_forms.setdefault(short, long_form)
        for short, long_form, (index, offset) in part.repeated:
            first = _line_of(paragraphs, *part.defined[short], short)
            findings.append(make_finding(
                paragraphs, index, LEVEL_CONSISTENCY, "acronym",
                f"{long_form} ({short})", short,
                _WORDS.DEFINED_AGAIN.format(short=short, line=first),
                max(0, offset - len(long_form) - 2),
            ))
        for short, (index, offset) in part.used.items():
            if short in part.defined:
                reason, where = _WORDS.DEFINED_LATER, part.defined[short]
                if where < (index, offset):
                    continue
            elif short in part.explained:
                continue
            elif short in other.defined:
                reason, where = only_there, other.defined[short]
            elif short in captions.defined:
                reason, where = _WORDS.ONLY_IN_CAPTION, captions.defined[short]
            elif short in explained:
                continue
            else:
                undefined.append(_undefined(paragraphs, index, offset, short))
                continue
            line = _line_of(paragraphs, *where, short)
            findings.append(make_finding(
                paragraphs, index, LEVEL_CONSISTENCY, "acronym", short, "",
                reason.format(short=short, line=line), offset,
            ))
    undefined.sort(key=lambda one: one.paragraph)
    return long_forms, findings, undefined


def _undefined(
    paragraphs: Sequence[Paragraph], index: int, offset: int, short: str
) -> UndefinedAcronym:
    """Return an acronym without a definition, with its sentence.

    Parameters
    ----------
    paragraphs: Sequence[Paragraph]
        The document's paragraphs.
    index: int
        The paragraph where it first stands.
    offset: int
        Where it starts in the paragraph's readable text.
    short: str
        The acronym.

    Returns
    -------
    UndefinedAcronym
        The acronym, its place, and the sentence around it.

    """

    start, sentence = [
        found for found in sentences(paragraphs[index].text)
        if found[0] <= offset
    ][-1]
    until = sentence[:offset - start + 1]
    return UndefinedAcronym(
        short, index, _line_of(paragraphs, index, offset, short), sentence,
        len(until.split()) - 1,
    )


def _definition(text: str, match: re.Match[str]) -> str:
    """Return the long form an acronym is defined with, if this defines it.

    Parameters
    ----------
    text: str
        The paragraph.
    match: re.Match[str]
        One acronym in it.

    Returns
    -------
    str
        The words before "(ACR)" whose initials spell it ("single-particle
        tracking (SPT)"), or the words in brackets after it ("SPT
        (single-particle tracking)"); ``""`` otherwise.

    """

    short = match["short"]
    before = text[:match.start()]
    after = text[match.end():]
    if before.rstrip().endswith("(") and after.lstrip().startswith(")"):
        words = before.rstrip()[:-1].split()
        for count in range(1, len(short) + 4):
            candidate = words[-count:] if count <= len(words) else []
            if candidate and _initials_match(" ".join(candidate), short):
                return " ".join(candidate)
        return ""
    bracket = re.match(r"\s*\(([^()]{3,80})\)", after)
    if bracket and _initials_match(bracket.group(1), short):
        return bracket.group(1).strip()
    return ""


def _explained(text: str, match: re.Match[str]) -> bool:
    """Whether the words beside an acronym explain it without defining it.

    Parameters
    ----------
    text: str
        The paragraph.
    match: re.Match[str]
        One acronym in it.

    Returns
    -------
    bool
        True when words right beside it spell it, or when it stands alone in
        brackets, even if the words in front do not spell it ("die Kamera
        (MRT)").

    """

    return _spelled_beside(text, match) or (
        text[:match.start()].rstrip().endswith(("(", "["))
        and text[match.end():].lstrip().startswith((")", "]"))
    )


def _spelled_beside(text: str, match: re.Match[str]) -> bool:
    """Whether the words right beside an acronym spell it.

    Parameters
    ----------
    text: str
        The paragraph, or another line of the document.
    match: re.Match[str]
        One acronym in it.

    Returns
    -------
    bool
        True for "a remotely operated vehicle, ROV,", "(ROV; built in
        Oslo)", "SD, standard deviation;", "SD standard deviation,".

    """

    short = match["short"]
    most = len(short) + 3
    before, after = text[:match.start()].rstrip(), text[match.end():].lstrip()
    opened = before.endswith(("(", "["))
    # Letters from inside the words prove less. So they need the signs that
    # go with an explanation: not "Cadiz, CA" or "the striatum (SI 2)".
    beside = []
    if opened or before.endswith(","):
        words = before[:-1].split()[-most:]
        inside = opened and after.startswith((",", ";", ")", "]"))
        beside += [
            (" ".join(words[start:]), inside) for start in range(len(words))]
    behind = _BEHIND.match(text, match.end())
    if behind and len(behind["words"].split()) <= most:
        beside.append((behind["words"], bool(behind["sign"])))
    # Names explain nothing: "PT1, PT2 and PT3", "NET (net-tools)".
    return any(
        _initials_match(found, short, inside=inside)
        and not _ACRONYM.search(found)
        and short.casefold() not in re.split(r"\W", found.casefold())
        for found, inside in beside
    )


def _initials_match(words: str, short: str, *, inside: bool = True) -> bool:
    """Whether words spell an acronym by their initials.

    Parameters
    ----------
    words: str
        Candidate long form.
    short: str
        The acronym.
    inside: bool, optional
        Whether its letters may also stand inside the words. Defaults to
        ``True``.

    Returns
    -------
    bool
        True when the first letters of the words (hyphenated parts and
        capitalized parts counted as words; small words and a hyphenated
        word's later parts optional) are the acronym's letters, or when
        the acronym's first letter starts the words and its other
        letters follow in order inside them ("multilayer perceptron
        (MLP)", "deoxyribonucleic acid (DNA)"), case ignored.

    """

    letters = [c.casefold() for c in short if c.isalpha()]
    # A hyphenated word's later parts may give a letter or not:
    # "single-particle tracking (SPT)", "non-negative matrix
    # factorization (NMF)".
    initials = [
        (piece[0].casefold(),
         part > 0 or piece.casefold() in _PAPER.SKIPPED_WORDS)
        for word in words.split()
        for part, text in enumerate(word.split("-"))
        for piece in _PIECES.findall(text)
    ]

    return bool(letters) and (
        _spells(letters, initials, 0, 0)
        or inside and _in_order(letters, words)
    )


def _in_order(letters: list[str], words: str) -> bool:
    """Whether words start with an acronym's letter and hold the rest.

    Parameters
    ----------
    letters: list[str]
        The acronym's letters, case-folded.
    words: str
        Candidate long form.

    Returns
    -------
    bool
        True when the words' first letter is the acronym's first and its
        other letters follow in order, each after the one before, and
        the last word holds the last letter: the usual rule for an
        acronym taking letters from inside its words (Schwartz and
        Hearst, 2003).

    """

    text = "".join(c for c in words.casefold() if c.isalpha() or c == " ")
    if not text or text[0] != letters[0]:
        return False
    last_word = len(text) - len(text.split()[-1])
    at = 1
    for letter in letters[1:]:
        at = text.find(letter, at) + 1
        if not at:
            return False
    return at > last_word


def _spells(
    letters: list[str], initials: list[tuple[str, bool]], at: int,
    start: int,
) -> bool:
    """Whether initials spell an acronym's letters from given positions.

    Parameters
    ----------
    letters: list[str]
        The acronym's letters, case-folded.
    initials: list[tuple[str, bool]]
        Each word's initial, and whether the word may be skipped.
    at: int
        Position in the letters.
    start: int
        Position in the initials.

    Returns
    -------
    bool
        True when the initials from ``start`` spell the letters from
        ``at`` exactly, skipping only small words.

    """

    if at == len(letters):
        return all(optional for _, optional in initials[start:])
    if start == len(initials):
        return False
    initial, optional = initials[start]
    if initial == letters[at] and _spells(letters, initials, at + 1,
                                          start + 1):
        return True
    return optional and _spells(letters, initials, at, start + 1)


def _terms(
    paragraphs: Sequence[Paragraph],
) -> tuple[dict[str, str], list[Finding]]:
    """Find terms written as one word, two words, and hyphenated.

    Parameters
    ----------
    paragraphs: Sequence[Paragraph]
        The document's paragraphs.

    Returns
    -------
    tuple[dict[str, str], list[Finding]]
        Each less frequent form mapped to the most frequent one, and a
        finding for each use of a less frequent form. Ties are not
        reported: there is no preferred form to suggest. URLs, file names
        and code names (``_CODE``) are not counted.

    """

    counts: Counter[str] = Counter()
    for paragraph in paragraphs:
        for part in _CODE.split(paragraph.text):
            words = [word.casefold() for word in _WORD.findall(part)]
            counts.update(words)
            counts.update(
                f"{first} {second}"
                for first, second in zip(words, words[1:])
            )
    forms: dict[str, str] = {}
    for word in list(counts):
        if "-" in word or " " in word or len(word) < 6:
            continue
        for cut in range(3, len(word) - 2):
            first, second = word[:cut], word[cut:]
            variants = {
                word: counts[word],
                f"{first} {second}": counts[f"{first} {second}"],
                f"{first}-{second}": counts[f"{first}-{second}"],
            }
            used = {form: count for form, count in variants.items() if count}
            if len(used) < 2:
                continue
            ranked = sorted(used.items(), key=lambda item: -item[1])
            if ranked[0][1] == ranked[1][1]:
                continue
            for form, _ in ranked[1:]:
                forms[form] = ranked[0][0]
    findings = []
    for index, paragraph in enumerate(paragraphs):
        for form, preferred in forms.items():
            pattern = rf"(?<![\w-]){re.escape(form)}(?![\w-])"
            for match in re.finditer(pattern, paragraph.text, re.IGNORECASE):
                findings.append(make_finding(
                    paragraphs, index, LEVEL_CONSISTENCY, "term",
                    match.group(0), preferred,
                    _WORDS.OTHER_TERM.format(term=preferred),
                    match.start(),
                ))
    return forms, findings


def _spelling(
    paragraphs: Sequence[Paragraph],
) -> tuple[str, list[Finding]]:
    """Find US and UK spellings mixed in one document.

    Parameters
    ----------
    paragraphs: Sequence[Paragraph]
        The document's paragraphs.

    Returns
    -------
    tuple[str, list[Finding]]
        ``US`` or ``UK`` when one variant is used more, else ``""``; and a
        finding for each use of the other variant.

    """

    pairs = _spelling_forms()
    us_words = {us: uk for us, uk in pairs}
    uk_words = {uk: us for us, uk in pairs}
    hits = []
    for index, paragraph in enumerate(paragraphs):
        for match in _WORD.finditer(paragraph.text):
            word = match.group(0).casefold()
            if word in us_words:
                hits.append(("US", index, match, us_words[word]))
            elif word in uk_words:
                hits.append(("UK", index, match, uk_words[word]))
    tally = Counter(variant for variant, _, _, _ in hits)
    if tally["US"] == tally["UK"]:
        return "", []
    spelling = "US" if tally["US"] > tally["UK"] else "UK"
    findings = [
        make_finding(
            paragraphs, index, LEVEL_CONSISTENCY, "spelling",
            found.group(0), _same_case(found.group(0), other),
            _WORDS.OTHER_SPELLING.format(spelling=spelling), found.start(),
        )
        for variant, index, found, other in hits if variant != spelling
    ]
    return spelling, findings


def _spelling_forms() -> list[tuple[str, str]]:
    """Return the US and UK spellings with their common inflections.

    Returns
    -------
    list[tuple[str, str]]
        Each configured pair, and for "-ize"/"-ise" and "-yze"/"-yse"
        verbs their "-d", "-s", "-ing" and "-ation" forms ("-s" for
        "-ize" only: "analyses" is also a plural noun); for "-or"/"-our"
        and "-er"/"-re" nouns their plural.

    """

    forms = []
    for us, uk in _config.SPELLING_PAIRS:
        forms.append((us, uk))
        if us.endswith(("ize", "yze")) and uk.endswith(("ise", "yse")):
            # "-yses" is also the plural of a noun in both spellings
            # ("analyses", "paralyses"), so it is not a UK form.
            if us.endswith("ize"):
                forms.append((us + "s", uk + "s"))
            forms += [(us + "d", uk + "d"),
                      (us[:-1] + "ing", uk[:-1] + "ing"),
                      (us[:-1] + "ation", uk[:-1] + "ation"),
                      (us[:-1] + "ations", uk[:-1] + "ations"),
                      (us + "r", uk + "r"), (us + "rs", uk + "rs")]
        elif us.endswith(("or", "er")) and uk.endswith(("our", "re")):
            forms.append((us + "s", uk + "s"))
    return forms


def _same_case(original: str, replacement: str) -> str:
    """Return a replacement with the original's capital first letter.

    Parameters
    ----------
    original: str
        The word as written.
    replacement: str
        Its replacement, in lower case.

    Returns
    -------
    str
        The replacement, capitalized when the original is.

    """

    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _promotional(paragraphs: Sequence[Paragraph]) -> list[Finding]:
    """Find promotional words.

    Parameters
    ----------
    paragraphs: Sequence[Paragraph]
        The document's paragraphs.

    Returns
    -------
    list[Finding]
        One style finding per use of a configured promotional word.

    """

    words = "|".join(
        re.escape(word) for word in sorted(
            _config.PROMOTIONAL_WORDS, key=len, reverse=True
        )
    )
    pattern = re.compile(rf"(?<![\w-])(?:{words})(?![\w-])", re.IGNORECASE)
    return [
        make_finding(
            paragraphs, index, LEVEL_STYLE, "promotional word",
            match.group(0), "",
            _WORDS.PROMOTIONAL,
            match.start(),
        )
        for index, paragraph in enumerate(paragraphs)
        for match in pattern.finditer(paragraph.text)
    ]


def _repeated(paragraphs: Sequence[Paragraph]) -> list[Finding]:
    """Find a word written twice in a row.

    Parameters
    ----------
    paragraphs: Sequence[Paragraph]
        The document's paragraphs.

    Returns
    -------
    list[Finding]
        One grammar finding per repeat ("the the"), except words that can
        correctly repeat ("that that", "had had").

    """

    return [
        make_finding(
            paragraphs, index, LEVEL_GRAMMAR, "repeated word",
            match.group(0), match["word"], _WORDS.TWICE,
            match.start(),
        )
        for index, paragraph in enumerate(paragraphs)
        for match in _REPEATED.finditer(paragraph.text)
        if match["word"].casefold() not in _PAPER.REPEAT_ALLOWED
    ]


def sentences(text: str) -> list[tuple[int, str]]:
    """Return a paragraph's sentences, with where each starts.

    Parameters
    ----------
    text: str
        A paragraph's readable text.

    Returns
    -------
    list[tuple[int, str]]
        Each sentence's position in the text and its words, split after
        ".", "!" or "?" before a capital, digit or bracket ("et al.",
        "e.g.", "Fig." and similar do not end a sentence).

    """

    found = []
    offset = 0
    for sentence in _PAPER.SENTENCE_END.split(text):
        start = text.find(sentence, offset)
        if start < 0:
            start = offset
        found.append((start, sentence))
        offset = start + len(sentence)
    return found


def _long_sentences(paragraphs: Sequence[Paragraph]) -> list[Finding]:
    """Find sentences longer than the configured number of words.

    Parameters
    ----------
    paragraphs: Sequence[Paragraph]
        The document's paragraphs.

    Returns
    -------
    list[Finding]
        One style finding per long sentence, quoting its first words; in
        a caption, each part between ".", ";" and ":" is counted.

    """

    findings = []
    for index, paragraph in enumerate(paragraphs):
        parts = (
            _caption_parts(paragraph.text) if paragraph.caption
            else sentences(paragraph.text)
        )
        for start, sentence in parts:
            count = len(_CITATION.sub("", sentence).split())
            if count > _config.LONG_SENTENCE_WORDS:
                findings.append(make_finding(
                    paragraphs, index, LEVEL_STYLE, "long sentence",
                    " ".join(sentence.split()[:_SENTENCE_START_WORDS]), "",
                    _WORDS.LONG_SENTENCE.format(count=count), start,
                ))
    return findings


def _caption_parts(text: str) -> list[tuple[int, str]]:
    """Return a caption's parts between ".", ";" and ":".

    Parameters
    ----------
    text: str
        A caption's readable text.

    Returns
    -------
    list[tuple[int, str]]
        Each part's position in the text and its words.

    """

    found = []
    start = 0
    for match in _CAPTION_PART.finditer(text):
        found.append((start, text[start:match.start()]))
        start = match.end()
    found.append((start, text[start:]))
    return found


def make_finding(
    paragraphs: Sequence[Paragraph],
    index: int,
    level: str,
    check: str,
    original: str,
    suggestion: str,
    reason: str,
    offset: int = 0,
) -> Finding:
    """Return a finding with the source line of its words.

    Parameters
    ----------
    paragraphs: Sequence[Paragraph]
        The document's paragraphs.
    index: int
        The finding's paragraph.
    level: str
        Its level.
    check: str
        The check that found it.
    original: str
        Its words.
    suggestion: str
        The suggested words, or ``""``.
    reason: str
        Its reason.
    offset: int, optional
        Where the words are in the paragraph's readable text. Defaults to
        ``0``.

    Returns
    -------
    Finding
        The finding, at the source line of its words (``_line_of``).

    """

    line = _line_of(paragraphs, index, offset, original)
    return Finding(
        index, line, level, check, original, suggestion, reason, offset
    )


def _line_of(
    paragraphs: Sequence[Paragraph], index: int, offset: int, words: str
) -> int:
    """Return the source line of words in a paragraph.

    Parameters
    ----------
    paragraphs: Sequence[Paragraph]
        The document's paragraphs.
    index: int
        The paragraph.
    offset: int
        Where the words are in the paragraph's readable text.
    words: str
        The words.

    Returns
    -------
    int
        The source line holding the same occurrence of the words' first
        three words (else of the first word): the second "SPT" of the
        readable text is on the line of the second "SPT" of the source.
        The paragraph's first line when neither is found, as LaTeX
        commands may split the words.

    """

    paragraph = paragraphs[index]
    text = " ".join(paragraph.text.casefold().split())
    before = " ".join(paragraph.text[:offset].casefold().split())
    lines = [" ".join(line.casefold().split())
             for line in paragraph.source.split("\n")]
    split = words.casefold().split()
    for probe in (" ".join(split[:3]), split[0] if split else ""):
        if not probe or probe not in text:
            continue
        wanted = before.count(probe) + 1
        seen = 0
        for number, line in enumerate(lines):
            seen += line.count(probe)
            if seen >= wanted:
                return paragraph.start_line + number
    return paragraph.start_line
