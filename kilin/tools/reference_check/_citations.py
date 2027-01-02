"""Find a paper's in-text citations and their citing sentences.

Private to ``reference_check``. The checker needs, for each cited
reference, the sentence that cites it. This module finds the citation
markers in the passages before the reference list, and in those behind it, and
maps each to reference numbers. These styles are supported:

1. **Brackets**: ``[3]``, ``[3,4]``, ``[1–4]``, ``[2, 5–7]``, also with a
   place in the work, ``[3, Theorem 1.2]``. Brackets are unambiguous, so
   only numbers outside 1–``max_range`` are rejected.
   Parentheses (``(3)``, ``(15,30–32)``, Cell Press and PNAS) are used
   the same way when a paper has more of them than brackets; a number
   shortly after an equation sign is an equation number, not a citation.
   Labels for numbers (``[Ash70, LDS+02]``, mathematics) are changed into
   the numbers of their references first (``labels_as_numbers``).
2. **Superscripts** (Nature, Science, many medical journals): extracted
   text glues them to the word (``polygenic15``) or to a number
   (``BRAPH 2.087`` for 2.0 and 87, ``Braph288`` for 2 and 88), or leaves
   a space (``practices 1,8–14.``), where they look like ordinary numbers
   (``in 3 groups``). A text candidate is therefore kept only when the PDF
   prints those digits smaller than the rest of their line
   (``superscript_runs``), right after the same characters. Markers in
   author lists and affiliations, unit exponents (``cm⁻¹``) and powers of
   ten are rejected.
3. **Written out** in any style: ``Ref. 50``, ``refs. 12,13``, ``refs 8,19``.
   These need no confirmation.
4. **Author-year** (``(Smith et al., 2020; Lee 2019a)``, ``Smith and Lee
   (2020)``), for a list that prints no numbers: each cited work is
   resolved to the entry with its first author and year
   (``kilin.tools._shared.author_year``), whose inferred number it cites.
   The style is used when more of these markers resolve than numbered
   markers are found. Works matching several entries are ambiguous and
   cite none. Works matching none are reported, apart from the others if
   the name leaves a doubt ("The Ice Office, 2020").

Numbering is not assumed to follow first appearance: journals print
figure legends that cite Methods references early.

Each reference number is the entry's position in the reference list, so
the caller must check that the list was split correctly: numbers cited
beyond the list's length are reported, and usually mean entries were
merged.

Everything here is deterministic and model-free. The thresholds come from
the tool's validated ``defaults.json`` as ``CitationRules``.

Key Features
------------

- **Font-confirmed superscripts**

    Text patterns propose, the PDF's glyph sizes confirm.

- **Citing sentences**

    Each citation keeps the sentence it appears in, with its source
    position, for evidence and checking.

- **Diagnostics**

    Reference numbers never cited, numbers cited beyond the list, and
    author-year citations that are ambiguous or not in the list.

Module Structure
----------------

- ``CitationRules``

    The caller's thresholds and vocabulary.

- ``Superscripts``, ``LINE_START`` and ``superscript_runs``

    The digits a PDF prints as superscripts, with the text before them or,
    at the start of a line, the text after them.

- ``cited_numbers``

    The reference numbers of one marker ("2, 5–7" is 2, 5, 6, 7).

- ``labels_as_numbers``

    Put the numbers of references in the place of their labels.

- ``Citation``, ``CitationScan`` and ``find_citations``

    Find every citation in a paper's body.

- ``STYLE_BRACKETS``, ``STYLE_PARENTHESES``, ``STYLE_SUPERSCRIPT``,
  ``STYLE_WRITTEN``, ``STYLE_AUTHOR_YEAR`` and ``STYLE_NONE``

    How a paper cites.

Examples
--------
>>> from kilin.tools.reference_check._citations import cited_numbers
>>> cited_numbers("2, 5–7", max_range=50)
(2, 5, 6, 7)

"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import re
import statistics
from typing import Final

from kilin.chunking import Chunk
from kilin.languages import DOCUMENTS
from kilin.sources._extraction import _readable_signs
from kilin.tools._shared.author_year import (
    CitedWork,
    entry_keys,
    EntryKey,
    find_markers,
    normalized_name,
    organizations_in,
    resolve,
    without_first,
)
from kilin.tools._shared.references import LABEL
from kilin.tools._shared.sentences import Sentence, split_sentences
from .languages import DOCUMENTS as _PAPER

__all__ = [
    "LINE_START",
    "STYLE_AUTHOR_YEAR",
    "STYLE_BRACKETS",
    "STYLE_NONE",
    "STYLE_PARENTHESES",
    "STYLE_SUPERSCRIPT",
    "STYLE_WRITTEN",
    "Citation",
    "CitationRules",
    "CitationScan",
    "Superscripts",
    "cited_numbers",
    "find_citations",
    "labels_as_numbers",
    "superscript_runs",
]

STYLE_BRACKETS: Final[str] = "brackets"
STYLE_PARENTHESES: Final[str] = "parentheses"
STYLE_SUPERSCRIPT: Final[str] = "superscript"
STYLE_WRITTEN: Final[str] = "written"
STYLE_AUTHOR_YEAR: Final[str] = "author_year"
STYLE_NONE: Final[str] = "none"

# A list of numbers and ranges: "3", "3,4", "1–4", "2, 5–7".
_NUMBERS: Final[str] = r"\d{1,3}(?:\s*[,–-]\s*\d{1,3})*"
# What stands in square brackets, and a label such as "Ash70" there.
_IN_BRACKETS: Final[re.Pattern[str]] = re.compile(r"\[[^\[\]]+\]")
_LABEL: Final[re.Pattern[str]] = re.compile(rf"\b{LABEL}(?!\w)")
# A bracketed citation: "[3]", "[1–4]", "[2, 5–7]", "[3, Theorem 1.2]".
_BRACKET: Final[re.Pattern[str]] = re.compile(
    rf"\[(?P<n>{_NUMBERS})"
    rf"(?:,\s*(?i:{DOCUMENTS.papers.PLACES_IN_A_WORK})[^\[\]]{{0,60}})?\]"
)
# A parenthesized citation (Cell Press, PNAS): "(3)", "(6,7)", "(15,30–32)".
_PARENTHESIS: Final[re.Pattern[str]] = re.compile(rf"\((?P<n>{_NUMBERS})\)")
# Characters shortly before a parenthesized number that make it an
# equation number ("= 2Dt (1)"), not a citation.
_EQUATION: Final[re.Pattern[str]] = re.compile(r"[=<>≈∝∑∫±×]")
# How far back an equation sign makes a parenthesized number an equation
# number, in characters.
_EQUATION_REACH: Final[int] = 40
# What may follow a superscript: a space, punctuation, a closing bracket
# or quote, or a dash ("networks11–14—to").
_AFTER: Final[str] = r"[\s.,;:)\]!?—–”’\"']"
# A superscript glued to the word, bracket or symbol before it, optionally
# after punctuation: "polygenic15", "MDD93", "regions)70", "stress.12",
# "UNet3+86". The PDF's glyph sizes, not this pattern, rule out "COVID19".
_GLUED: Final[re.Pattern[str]] = re.compile(
    r"(?:[^\W\d_]|[)\]+*′″’”%])[.,;:]?"
    r"(?P<n>\d{1,3}(?:[,–-]\d{1,3})*)"
    rf"(?={_AFTER}|$)"
)
# Several of them without a comma, as Word prints endnotes: "molecule1234". Two
# digits can also be one number.
_TOGETHER: Final[re.Pattern[str]] = re.compile(
    rf"[^\W\d_][.,;:]?(?P<n>\d{{4,}})(?={_AFTER}|$)"
)
# A superscript after a space: "practices 1,8–14.", "petioles 5,14,15 by",
# and after a symbol or number ("α/2 12,67" for "α/2¹²,⁶⁷").
_SPACED: Final[re.Pattern[str]] = re.compile(
    r"\S[.,;:]? (?P<n>\d{1,3}(?:,\d{1,3}|[–-]\d{1,3})*)"
    r"(?=[.,;:]?(?:[\s—]|$))"
)
# A superscript marker broken over two lines after a separator: the line
# ends "accumulation59–" and the next starts "61", so the text has
# "accumulation59– 61". The first part is confirmed like any superscript;
# the rest must be printed small at the start of a PDF line.
_SPLIT: Final[re.Pattern[str]] = re.compile(
    r"(?:[^\W\d_]|[)\]+*′″’”%])[.,;:]?"
    r"(?P<n>(?P<head>\d{1,3}(?:[,–-]\d{1,3})*)[,–-]\s+"
    r"(?P<tail>\d{1,3}(?:[,–-]\d{1,3})*))"
    rf"(?={_AFTER}|$)"
)
# The first part of a broken marker, matched where it starts.
_HEAD: Final[re.Pattern[str]] = re.compile(r"(?P<n>\d{1,3}(?:[,–-]\d{1,3})*)")
# A word of letters right before a superscript printed first on its PDF
# line ("accumulation 45,46" with the line break before "45"), a name that ends
# with a number ("CD14"), or a unit with a raised number of its own ("20 mg
# ml⁻¹").
_WORD_END: Final[re.Pattern[str]] = re.compile(
    r"(?:[^\W\d_]{3,}|[^\W\d_]{2,}\d+|[^\W\d_]⁻?[¹²³])[.,;:]?\s*$"
)
# A citation written out: "with Ref. 50", "see refs. 12,13", "Refs. 4–6",
# or Nature's "refs 8,19,20" without a full stop. Unambiguous in any style,
# so it needs no confirmation from the PDF.
_REF_WORD: Final[re.Pattern[str]] = re.compile(
    rf"\b{_PAPER.REFERENCE}(?:\.\s?|\s)(?!0)(?P<n>{_NUMBERS})\b"
    r"(?![-–/]?[A-Za-z0-9])"
)
# A single Latin letter: a variable ("t2", "H1"), or a stamp ("v 2").
_LATIN_LETTER: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]")
# The word before a superscript inside an open parenthesis ("log(σ2)"), or
# ending with a function's short argument ("f(0)2", "ð0Þ2" in PDFs that
# encode parentheses as ð and Þ): the digits are an exponent. "(VAE)30" is
# a citation, and so is a count in parentheses standing alone ("high
# (3)45,46"), which no function name precedes.
_MATH_WORD: Final[re.Pattern[str]] = re.compile(
    r"[(ð][^)Þ]*$|\S\([^)\s]{1,2}\)$|ð[^Þ\s]{1,2}Þ$"
)
# A Greek letter variable after a math sign ("N(µ, σ2)", "− µ2"): the
# digits are an exponent; "exponent α64" is a citation.
_GREEK_VARIABLE: Final[re.Pattern[str]] = re.compile(
    r"[−+=(,×·/ð]\s*[\u0370-\u03ff\u00b5]$"
)
# Glyphs of equations, including those some PDFs use for "(", ")" and "="
# (ð, Þ, ¼).
_MATH_GLYPH: Final[re.Pattern[str]] = re.compile(
    r"[=¼ðÞ∑∫δΨ|∣±×∝≈<>]"
)
# Share of a sentence's tokens that are single characters or hold an
# equation glyph above which the "sentence" is an equation ("ðsÞ = 1 2",
# "j2H2 t2 j2H1"), whose superscripts are exponents. Prose, even with a
# formula, and tables of methods stay below it.
_MATH_SHARE: Final[float] = 0.3
# A superscript's glyphs sit at least this share of the line's letter size
# above the line's baseline; subscripts ("t₂") sit below it.
_RAISE: Final[float] = 0.15
# A superscript glued to a number: "BRAPH 2.0⁸⁷" is extracted as "2.087"
# and "BRAPH 2⁸⁸" as "288". Every split after a digit is a candidate
# (overlapping, so "288" gives "88" and "8"); the PDF decides, because
# only digits it prints small after the same characters count, and "6.87"
# or "288" printed in full size never are.
_AFTER_DIGIT: Final[re.Pattern[str]] = re.compile(
    r"(?<=\d)(?=(?P<n>\d{1,3}(?:[,–-]\d{1,3})*)"
    rf"(?:{_AFTER}|$))"
)
# The exponent of a unit is one digit ("cm2", "nm3"); "nm23" after a unit
# is a citation.
_EXPONENT: Final[re.Pattern[str]] = re.compile(r"\d")
# "10" ending a number ("1×10", "of 10"): digits glued to it are a power.
_POWER_OF_TEN: Final[re.Pattern[str]] = re.compile(r"(?<![\d.])10$")
# One family name: "Smith", "Xu", "García-López"; not "WHO", "Ann Smith".
_FAMILY_NAME: Final[re.Pattern[str]] = re.compile(
    r"[^\W\d_][\w’'-]*[^\W\d_A-ZÀ-ÖØ-Þ]")
# Initials alone are no name.
_INITIALS: Final[re.Pattern[str]] = re.compile(r"(?:[A-ZÀ-ÖØ-Þ]-?){1,2}")
# The volume behind the year of a journal: "Wind & Weather (2015) 12:5".
_VOLUME: Final[re.Pattern[str]] = re.compile(r"\s*\d+\s*[:,(]\s*\d")
# Fewest letters and digits of context that must agree between the PDF
# and the text; a superscript at the start of a PDF line has none.
_CONTEXT_MIN: Final[int] = 3
# A capitalized word ("Patil", "Nam-Hai", "Gothenburg"), for bylines.
_CAPITALIZED: Final[re.Pattern[str]] = re.compile(r"[A-Z][^\sA-Z]*[a-z]")
# Digits the PDF prints small that are part of a superscript run.
_RUN_CHARACTER: Final[re.Pattern[str]] = re.compile(r"[\d,–-]")

#: Superscript digits (without separators) mapped to the letters and digits
#: printed just before them on the same line, lowercase; for digits printed
#: first on their line, ``LINE_START`` and the characters printed after
#: them instead.
Superscripts = Mapping[str, tuple[str, ...]]
#: Marks a context of digits printed first on a PDF line: what follows is
#: the text printed after them.
LINE_START: Final[str] = "^"


@dataclass(frozen=True, slots=True)
class CitationRules:
    """The caller's thresholds and vocabulary for finding citations.

    The tool builds one from its validated ``defaults.json``; this
    module has no defaults of its own.

    Attributes
    ----------
    bracket_markers_min: int
        Fewest bracketed markers for a PDF with superscripts to use
        brackets; without superscripts, one is enough.
    superscript_ratio: float
        A glyph smaller than this share of its line's median letter size
        is a superscript (0-1).
    signature_characters: int
        Letters and digits before a superscript compared between the PDF
        and the extracted text.
    max_range: int
        Longest range a marker may span ("1–4" spans 3); longer ones are
        not citations.
    unit_words: frozenset[str]
        Lowercase words after which digits are exponents, not citations
        ("cm", "log").
    byline_share: float
        Share of capitalized words above which a sentence is an author
        list or affiliations, whose superscripts are not citations (0-1).

    """

    bracket_markers_min: int
    superscript_ratio: float
    signature_characters: int
    max_range: int
    unit_words: frozenset[str]
    byline_share: float


@dataclass(frozen=True, slots=True)
class Citation:
    """One citation marker in the paper's body.

    Attributes
    ----------
    numbers: tuple[int, ...]
        The cited reference numbers, in the marker's order.
    marker: str
        The marker's numbers as printed ("2, 5–7"), with commas where the
        paper has none ("1234"), or an author-year marker as printed
        ("(Smith et al., 2020)").
    sentence: Sentence
        The sentence it appears in.
    start: int
        Where the marker starts in the sentence's text: at "[" for a
        bracketed marker, at "R" for "Ref. 50", else at its first digit.
    end: int
        Where the marker ends in the sentence's text.

    """

    numbers: tuple[int, ...]
    marker: str
    sentence: Sentence
    start: int = 0
    end: int = 0

    @property
    def author_year(self) -> bool:
        """Whether the marker cites by author and year.

        Returns
        -------
        bool
            True for "(Smith et al., 2020)", False for numbered markers.

        """

        return bool(self.marker) and not self.marker[0].isdigit()


@dataclass(frozen=True, slots=True)
class CitationScan:
    """Every citation found in a paper's body.

    Attributes
    ----------
    style: str
        ``brackets``, ``parentheses``, ``superscript``, ``written``,
        ``author_year`` or ``none``.
    citations: tuple[Citation, ...]
        In reading order.
    uncited: tuple[int, ...]
        Reference numbers (1 to the entry count) no marker cites.
    beyond_list: tuple[int, ...]
        Cited numbers larger than the entry count: usually entries merged
        when the list was split, so later numbers may point to the wrong
        entry.
    ambiguous: tuple[tuple[str, tuple[int, ...]], ...]
        Author-year works matching several entries ("Smith, 2020" with two
        Smith 2020 entries and no suffix), with those entries' numbers,
        each once.
    unresolved: tuple[str, ...]
        Author-year works matching no entry, each once.
    unsure: tuple[str, ...]
        What has the form of such a work, but is less sure to be one,
        because the name is not one family name ("The Ice Office, 2020").

    """

    style: str
    citations: tuple[Citation, ...]
    uncited: tuple[int, ...]
    beyond_list: tuple[int, ...]
    ambiguous: tuple[tuple[str, tuple[int, ...]], ...] = ()
    unresolved: tuple[str, ...] = ()
    unsure: tuple[str, ...] = ()


def cited_numbers(marker: str, max_range: int) -> tuple[int, ...] | None:
    """Return the reference numbers of one marker.

    Parameters
    ----------
    marker: str
        Numbers and ranges separated by commas ("2, 5–7").
    max_range: int
        Longest allowed range.

    Returns
    -------
    tuple[int, ...] | None
        The numbers in order, ranges expanded; None when a number is zero,
        a range runs backwards or spans more than ``max_range``, or a part
        has more than two ends.

    """

    numbers: list[int] = []
    for part in re.split(r"\s*,\s*", marker.strip()):
        ends = [int(end) for end in re.split(r"\s*[–-]\s*", part)]
        if min(ends) < 1 or len(ends) > 2:
            return None

        if len(ends) == 2:
            if not ends[0] < ends[1] <= ends[0] + max_range:
                return None
            numbers.extend(range(ends[0], ends[1] + 1))
        else:
            numbers.append(ends[0])

    return tuple(numbers)


def _in_a_row(digits: str, entry_count: int) -> tuple[int, ...]:
    """Return the numbers that digits without a comma between them can be.

    Parameters
    ----------
    digits: str
        The digits of one marker.
    entry_count: int
        Number of entries in the paper's reference list.

    Returns
    -------
    tuple[int, ...]
        (8, 9, 10) for "8910". Empty if they are no numbers of the list
        that follow one another.

    """

    for first in range(1, entry_count):
        numbers, printed = [first], str(first)
        while len(printed) < len(digits):
            numbers.append(numbers[-1] + 1)
            printed += str(numbers[-1])
        if printed == digits and numbers[-1] <= entry_count:
            return tuple(numbers)
    return ()


def superscript_runs(
    file: Path | bytes, rules: CitationRules,
) -> Superscripts:
    """Return the digits a PDF prints as superscripts.

    Parameters
    ----------
    file: pathlib.Path | bytes
        The PDF on disk or its verified content.
    rules: CitationRules
        For ``superscript_ratio`` and ``signature_characters``.

    Returns
    -------
    Superscripts
        For each run of small, raised digits, commas and dashes
        (separators dropped; lowered subscripts are not runs), the text
        printed before it on its line without spaces (at most
        ``signature_characters``, lowercase, earlier superscript digits
        included); for a run printed first on its line, ``LINE_START``
        followed by the text printed after it, likewise. Lines without
        letters are skipped. Empty when ``pdfminer.six`` cannot read the
        file.

    """

    try:
        from pdfminer.layout import LTChar, LTTextContainer, LTTextLine
        from kilin.sources.extensions._pdf_layout import read_pages

        pages = list(read_pages(file))
    except Exception:  # Unreadable PDF: no superscripts are confirmed.
        return {}

    runs: dict[str, list[str]] = defaultdict(list)
    for page in pages:
        for box in page:
            if not isinstance(box, LTTextContainer):
                continue
            for line in box:
                if not isinstance(line, LTTextLine):
                    continue
                letters = [
                    glyph for glyph in line
                    if isinstance(glyph, LTChar) and glyph.get_text().isalpha()
                ]
                if not letters:
                    continue

                size = statistics.median(glyph.size for glyph in letters)
                small = rules.superscript_ratio * size
                base = statistics.median(
                    glyph.y0 for glyph in letters if glyph.size >= small
                ) if any(glyph.size >= small for glyph in letters) else None
                raised = None if base is None else base + _RAISE * size
                text_of_line = "".join(glyph.get_text() for glyph in line)
                before, run = "", ""
                for glyph in [*line, None]:
                    text = glyph.get_text() if glyph is not None else ""
                    if (
                        isinstance(glyph, LTChar)
                        and glyph.size < small
                        and (raised is None or glyph.y0 >= raised)
                        and _RUN_CHARACTER.fullmatch(text)
                    ):
                        run += text
                        continue

                    digits = re.sub(r"\D", "", run)
                    if digits and _flat(before):
                        runs[digits].append(
                            _flat(before)[-rules.signature_characters:]
                        )
                    elif digits:
                        after = text_of_line[len(before) + len(run):]
                        runs[digits].append(
                            LINE_START
                            + _flat(after)[:rules.signature_characters]
                        )
                    # Extracted text keeps superscript digits, so the
                    # context of the next run does too.
                    before += run + text
                    run = ""

    return {digits: tuple(found) for digits, found in runs.items()}


def labels_as_numbers(
    passages: Sequence[Chunk], labels: Mapping[str, int],
) -> tuple[Chunk, ...]:
    """Return a paper's body with numbers for the labels of its references.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's body.
    labels: Mapping[str, int]
        The number of each reference with a label.

    Returns
    -------
    tuple[Chunk, ...]
        The passages, with "[1, 4]" for "[Ash70; LDS+02]". A label that no
        reference has, or that stands outside brackets, is kept.

    """

    def numbered(brackets: re.Match[str]) -> str:
        """Return a pair of brackets with its labels as numbers.

        Parameters
        ----------
        brackets: re.Match[str]
            The brackets and what stands in them.

        Returns
        -------
        str
            With commas between the numbers; as printed without a label.

        """

        text = _LABEL.sub(
            lambda label: str(
                labels.get("".join(label[0].split()), label[0])),
            brackets[0])
        return text if text == brackets[0] else text.replace(";", ",")

    return tuple(
        replace(passage, text=_IN_BRACKETS.sub(numbered, passage.text))
        for passage in passages)


def find_citations(
    passages: Sequence[Chunk],
    entry_count: int,
    superscripts: Superscripts | None,
    rules: CitationRules,
    entries: Sequence[tuple[int, str]] = (),
    behind: Sequence[Chunk] = (),
    *,
    printed: bool = False,
) -> CitationScan:
    """Find every citation in a paper's text.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The passages before the reference list, whose own numbers are no
        citations, in order. They tell the style of the paper.
    entry_count: int
        Number of entries in the paper's reference list.
    superscripts: Superscripts | None
        The PDF's superscripts (``superscript_runs``); None when the paper
        is not a PDF, so superscripts cannot be confirmed.
    rules: CitationRules
        The caller's thresholds.
    entries: Sequence[tuple[int, str]], optional
        The reference list's numbers and texts, so author-year citations can
        be resolved. Defaults to none.
    behind: Sequence[Chunk], optional
        The passages behind the list, such as the methods in some journals.
        They are searched for citations in the same style; a table or a
        supplement can have other numbers. Defaults to none.
    printed: bool, optional
        Whether the list prints its numbers. Defaults to False.

    Returns
    -------
    CitationScan
        Author-year citations (style ``author_year``) when more ``entries``
        are cited by author and year than by number, or, in a list without
        printed numbers, more than half of them; otherwise bracketed (or,
        when they are more, parenthesized) markers when there are at least
        ``rules.bracket_markers_min`` of them, or any
        when there are no superscripts to look for; otherwise
        font-confirmed superscripts; otherwise written-out citations
        ("Ref. 50") with style ``written``; otherwise style ``none``.
        Written-out citations also count in the other styles.

    """

    sentences = split_sentences(passages, min_words=1)
    others = split_sentences(behind, min_words=1)
    in_brackets, in_parentheses = ([
        (sentence, match) for sentence in sentences
        for match in pattern.finditer(sentence.text)
        if pattern is _BRACKET or _parenthesized(sentence.text, match)
    ] for pattern in (_BRACKET, _PARENTHESIS))
    brackets, parentheses = len(in_brackets), len(in_parentheses)
    superscript_found = (
        _superscripts(sentences, superscripts, rules) if superscripts else []
    )
    # A paper can also number its equations, steps or paragraphs: the style
    # that cites more references wins, not the one with more markers.
    works = [len({
        number for _, match in markers
        for number in cited_numbers(match.group("n"), rules.max_range) or ()
        if number <= entry_count
    }) for markers in (in_brackets, in_parentheses, superscript_found)]
    if entries:
        scan = _author_year(sentences, entries)
        cited = {number for item in scan.citations for number in item.numbers}
        if len(cited) > (
            max(works) if printed else min(max(works[:2]), entry_count // 2)
        ):
            return _author_year(sentences, entries, others)
    enclosed = max(brackets, parentheses)
    if brackets < parentheses and superscript_found and works[2] >= works[1]:
        enclosed = 0
    if enclosed >= rules.bracket_markers_min or (
        enclosed and not superscripts
    ):
        style, pattern = (
            (STYLE_BRACKETS, _BRACKET) if brackets >= parentheses
            else (STYLE_PARENTHESES, _PARENTHESIS)
        )
        found = []
        for sentence in (*sentences, *others):
            found.extend(
                (sentence, match)
                for match in sorted(
                    (
                        *(
                            match
                            for match in pattern.finditer(sentence.text)
                            if pattern is _BRACKET
                            or _parenthesized(sentence.text, match)
                        ),
                        *_REF_WORD.finditer(sentence.text),
                    ),
                    key=lambda match: match.start(),
                )
            )
    elif superscripts:
        found = [*superscript_found,
                 *_superscripts(others, superscripts, rules)]
        style = (
            STYLE_WRITTEN
            if found and all(match.re is _REF_WORD for _, match in found)
            else STYLE_SUPERSCRIPT
        )
    else:
        found = [
            (sentence, match)
            for sentence in (*sentences, *others)
            for match in _REF_WORD.finditer(sentence.text)
        ]
        if not found:
            return CitationScan(
                STYLE_NONE, (), tuple(range(1, entry_count + 1)), ()
            )
        style = STYLE_WRITTEN

    citations: list[Citation] = []
    for sentence, match in found:
        marker = match.group("n")
        if match.re is _TOGETHER:
            numbers = _in_a_row(marker, entry_count)
            marker = ",".join(map(str, numbers))
        else:
            numbers = cited_numbers(marker, rules.max_range)
        if not numbers or (
            # Far beyond the list, a number is an exponent ("2^256") or a
            # count ("(405)"), not a citation.
            style != STYLE_BRACKETS
            and max(numbers) > entry_count + rules.max_range
        ):
            continue
        # Brackets and "Ref." are shown whole; a superscript is its digits.
        start = (
            match.start() if match.re in (_BRACKET, _PARENTHESIS, _REF_WORD)
            else match.start("n")
        )
        end = (
            match.end() if match.re in (_BRACKET, _PARENTHESIS)
            else match.end("n")
        )
        citations.append(Citation(numbers, marker, sentence, start, end))

    cited = {number for citation in citations for number in citation.numbers}
    return CitationScan(
        style=style,
        citations=tuple(citations),
        uncited=tuple(
            number for number in range(1, entry_count + 1)
            if number not in cited
        ),
        beyond_list=tuple(sorted(n for n in cited if n > entry_count)),
    )


def _author_year(
    sentences: Sequence[Sentence], entries: Sequence[tuple[int, str]],
    others: Sequence[Sentence] = (),
) -> CitationScan:
    """Find the author-year citations of a paper with an unnumbered list.

    Parameters
    ----------
    sentences: Sequence[Sentence]
        The paper's body, in sentences.
    entries: Sequence[tuple[int, str]]
        The reference list's numbers and texts.
    others: Sequence[Sentence], optional
        The text behind the list. It can have another list, such as the other
        papers of a series, so only what fits a reference counts. Defaults
        to none.

    Returns
    -------
    CitationScan
        Style ``author_year``: one citation per marker with at least one
        work resolved to a single entry, citing those entries. Ambiguous
        works, and works resolved to no entry, are listed; entries only an
        ambiguous work may cite are not counted as uncited. A work with one
        author, in a marker without a resolved work, is no citation if an
        entry has this name and year together, or if a volume follows.

    """

    keys = entry_keys(entries)
    texts = dict(entries)
    citations: list[Citation] = []
    ambiguous: dict[str, tuple[int, ...]] = {}
    unresolved: dict[str, None] = {}
    unsure: dict[str, None] = {}
    organizations = organizations_in(text for _, text in entries)
    for index, sentence in enumerate((*sentences, *others)):
        for marker in find_markers(sentence.text, organizations):
            known_only = index >= len(sentences) or _VOLUME.match(
                sentence.text, marker.end)
            numbers: list[int] = []
            alone: list[CitedWork] = []
            for work in marker.works:
                found = resolve(work, keys) or _together(
                    work, keys, texts,
                ) or (resolve(rest, keys) if (rest := without_first(work))
                      else ())
                if len(found) == 1:
                    numbers.append(found[0])
                elif found:
                    ambiguous.setdefault(work.cited_as, found)
                elif known_only:
                    continue
                elif work.authors != 1:
                    unresolved[work.cited_as] = None
                else:
                    alone.append(work)
            if numbers:
                unresolved.update(dict.fromkeys(
                    work.cited_as for work in alone))
                citations.append(Citation(
                    tuple(dict.fromkeys(numbers)), marker.text, sentence,
                    marker.start, marker.end,
                ))
            else:
                for work in alone:
                    name = work.cited_as.rpartition(",")[0]
                    if _INITIALS.fullmatch(name) or _have(
                            texts, name.split()[-1:], work.year):
                        continue
                    sure = _FAMILY_NAME.fullmatch(name)
                    (unresolved if sure else unsure)[work.cited_as] = None
    cited = {number for citation in citations for number in citation.numbers}
    maybe = {number for found in ambiguous.values() for number in found}
    return CitationScan(
        style=STYLE_AUTHOR_YEAR,
        citations=tuple(citations),
        uncited=tuple(
            number for number, _ in entries
            if number not in cited and number not in maybe
        ),
        beyond_list=(),
        ambiguous=tuple(ambiguous.items()),
        unresolved=tuple(unresolved),
        unsure=tuple(unsure),
    )


def _together(
    work: CitedWork, keys: Sequence[EntryKey], texts: Mapping[int, str],
) -> tuple[int, ...]:
    """Return the references that have the names of a cited work and its year.

    Parameters
    ----------
    work: CitedWork
        A work with more than one name that fits no reference in the order of
        its names.
    keys: Sequence[EntryKey]
        What the references are cited by.
    texts: Mapping[int, str]
        The references by their numbers.

    Returns
    -------
    tuple[int, ...]
        Their numbers, if their first author is among the names: "The Flight
        of Kites, Smith (2020)" has words of the title first. But "Lee and Wu
        (2020)" is not the work of Smith, Lee and Wu.

    """

    words = re.findall(r"[^\W\d_][\w’'-]+", work.cited_as.rpartition(",")[0])
    words = [word for word in words if word[0].isupper()]
    first = {normalized_name(word) for word in words}
    return _have({
        key.number: texts[key.number] for key in keys if key.first in first
    }, words, work.year) if len(words) > 1 else ()


def _have(
    texts: Mapping[int, str], words: Sequence[str], year: str,
) -> tuple[int, ...]:
    """Return the references that have some words and a year, wherever it is.

    Parameters
    ----------
    texts: Mapping[int, str]
        The references by their numbers.
    words: Sequence[str]
        The words, in any case.
    year: str
        The year.

    Returns
    -------
    tuple[int, ...]
        Their numbers. So "(Wu, 2020)" can mean one that has Wu as its second
        author.

    """

    return tuple(number for number, text in texts.items() if (
        year in text and all(re.search(
            rf"\b{re.escape(word)}\b", text, re.I) for word in words)))


def _superscripts(
    sentences: Sequence[Sentence],
    superscripts: Superscripts,
    rules: CitationRules,
) -> list[tuple[Sentence, re.Match[str]]]:
    """Return the font-confirmed superscript and written-out citations.

    Parameters
    ----------
    sentences: Sequence[Sentence]
        The paper's body, in sentences.
    superscripts: Superscripts
        The PDF's superscripts.
    rules: CitationRules
        The caller's thresholds.

    Returns
    -------
    list[tuple[Sentence, re.Match[str]]]
        In reading order. Superscripts in author lists, affiliations and
        equations are skipped; a written-out "Ref. 50" needs no
        confirmation, and its number is not also taken as a superscript.

    """

    found: list[tuple[Sentence, re.Match[str]]] = []
    for sentence, after in zip(sentences, [*sentences[1:], None]):
        following = after.text if after else ""
        written = list(_REF_WORD.finditer(sentence.text))
        # A row of a table is made of names and numbers.
        if sentence.header is None and (
            _byline(sentence.text, rules) or _equation(sentence.text)
        ):
            found.extend((sentence, match) for match in written)
            continue
        taken = {match.start("n") for match in written}
        # A marker broken over two lines comes first, so its parts are not
        # also taken as markers of their own.
        split = [
            match for match in _SPLIT.finditer(sentence.text)
            if match.start("n") not in taken
            and _confirmed_split(
                sentence.text, match, superscripts, rules, following
            )
        ]
        spans = [(match.start("n"), match.end("n")) for match in split]
        matches = sorted(
            (
                *written,
                *split,
                *(
                    match
                    for pattern in (_GLUED, _TOGETHER, _SPACED, _AFTER_DIGIT)
                    for match in pattern.finditer(sentence.text)
                    if match.start("n") not in taken
                    and not any(
                        first <= match.start("n") < last
                        for first, last in spans
                    )
                    and _confirmed(
                        sentence.text, match, superscripts, rules, following
                    )
                ),
            ),
            key=lambda match: match.start("n"),
        )
        found.extend((sentence, match) for match in matches)
    return found


def _confirmed(
    text: str,
    match: re.Match[str],
    superscripts: Superscripts,
    rules: CitationRules,
    following: str = "",
) -> bool:
    """Return whether a text candidate is a superscript citation.

    Parameters
    ----------
    text: str
        The sentence.
    match: re.Match[str]
        A ``_GLUED`` or ``_SPACED`` candidate in it.
    superscripts: Superscripts
        The PDF's superscripts.
    rules: CitationRules
        For ``unit_words`` and ``signature_characters``.
    following: str, optional
        The next sentence, for a number at the end of this one. Defaults to
        ``""``.

    Returns
    -------
    bool
        False after a single Latin letter ("v 2", "t2"), a one-digit
        number after a unit word ("cm²"; "nm²³" is a citation), the
        number 10 (a power: "1×10⁸", "10⁵"), inside parentheses opened in
        the same word or after a short argument ("log(σ²)", "f(0)²"), or
        after a Greek variable following a math sign ("N(µ, σ²)");
        otherwise
        whether the PDF prints these digits as a superscript after the
        same characters. A PDF line can start just before a superscript,
        so the shorter of the two contexts must end the longer one, and
        both must have at least ``_CONTEXT_MIN`` characters; digits the PDF
        prints small first on a line count after a word of letters
        ("accumulation 45,46").

    """

    before = text[: match.start("n")]
    if _POWER_OF_TEN.search(before):
        return False

    words = before.split()
    word = words[-1].rstrip(".,;:") if words else ""
    if (
        not word
        or _LATIN_LETTER.fullmatch(word)
        or (
            word.casefold() in rules.unit_words
            and _EXPONENT.fullmatch(match.group("n"))
        )
        or _MATH_WORD.search(word)
        or _GREEK_VARIABLE.search(before.rstrip())
    ):
        return False

    context = _flat(before)[-rules.signature_characters:]
    digits = re.sub(r"\D", "", match.group("n"))
    printed = superscripts.get(digits, ())
    if len(context) >= _CONTEXT_MIN and any(
        len(found) >= _CONTEXT_MIN
        and (context.endswith(found) or found.endswith(context))
        for found in printed
    ):
        return True
    # Printed first on a PDF line (after a page number or a line break),
    # the digits have no context before them there: the text after them
    # must agree, and a word must come before them in the sentence.
    return bool(_WORD_END.search(before)) and _at_line_start(
        f"{text} {following}", match.end("n"), printed, rules
    )


def _confirmed_split(
    text: str,
    match: re.Match[str],
    superscripts: Superscripts,
    rules: CitationRules,
    following: str = "",
) -> bool:
    """Return whether a marker broken over two lines is a citation.

    Parameters
    ----------
    text: str
        The sentence.
    match: re.Match[str]
        A ``_SPLIT`` candidate in it ("accumulation59– 61").
    superscripts: Superscripts
        The PDF's superscripts.
    rules: CitationRules
        As for ``_confirmed``.
    following: str, optional
        The next sentence. Defaults to ``""``.

    Returns
    -------
    bool
        True when the part before the line break is a confirmed
        superscript (``_confirmed``), and the PDF prints the rest small at
        the start of a line.

    """

    head = _HEAD.match(text, match.start("n"))
    if head is None or not _confirmed(text, head, superscripts, rules):
        return False
    tail = re.sub(r"\D", "", match.group("tail"))
    return _at_line_start(
        f"{text} {following}", match.end("n"), superscripts.get(tail, ()),
        rules,
    )


def _at_line_start(
    text: str, end: int, printed: Sequence[str], rules: CitationRules
) -> bool:
    """Return whether digits are printed first on a PDF line, as here.

    Parameters
    ----------
    text: str
        The sentence.
    end: int
        Where the digits end in it.
    printed: Sequence[str]
        The PDF's contexts for these digits (``superscript_runs``).
    rules: CitationRules
        For ``signature_characters``.

    Returns
    -------
    bool
        True when one context is ``LINE_START`` followed by at least
        ``_CONTEXT_MIN`` characters that the text after the digits starts
        with (or that start it, at the end of the sentence).

    """

    after = _flat(text[end:])[:rules.signature_characters]
    return any(
        found.startswith(LINE_START)
        and len(following := found[len(LINE_START):]) >= _CONTEXT_MIN
        and (after.startswith(following) or (
            len(after) >= _CONTEXT_MIN and following.startswith(after)
        ))
        for found in printed
    )


def _parenthesized(text: str, match: re.Match[str]) -> bool:
    """Return whether a parenthesized number is a citation.

    Parameters
    ----------
    text: str
        The sentence.
    match: re.Match[str]
        A ``_PARENTHESIS`` match in it.

    Returns
    -------
    bool
        False for an equation or step number: an equation sign ("=",
        "≈", "∑", ...) within ``_EQUATION_REACH`` characters before it, or
        "Equation", "Eq.", "step" (or "and" in "Eqs. (1) and (2)") right
        before it, or a numbered list item: "(1)" starting the sentence or
        following a colon or semicolon, and followed by a word ("(1) video
        frames"; "(8), and" is a citation).

    """

    before = text[max(0, match.start() - _EQUATION_REACH): match.start()]
    stripped = before.rstrip()
    listed = (not stripped or stripped[-1] in ":;") and bool(
        re.match(r"\s+[^\W\d_]", text[match.end():])
    )
    return not (
        _EQUATION.search(before) or _PAPER.NOT_CITED.search(before) or listed
    )


def _equation(text: str) -> bool:
    """Return whether a "sentence" is mostly an equation.

    Parameters
    ----------
    text: str
        The sentence.

    Returns
    -------
    bool
        True when at least ``_MATH_SHARE`` of its space-separated tokens
        are single characters or hold an equation glyph ("ðsÞ = 1 2").

    """

    tokens = text.split()
    math = sum(
        len(token) == 1 or bool(_MATH_GLYPH.search(token))
        for token in tokens
    )
    return bool(tokens) and math >= _MATH_SHARE * len(tokens)


def _byline(text: str, rules: CitationRules) -> bool:
    """Return whether a sentence is an author list or affiliations.

    Parameters
    ----------
    text: str
        The sentence.
    rules: CitationRules
        For ``byline_share``.

    Returns
    -------
    bool
        True when more than ``rules.byline_share`` of its words of two or
        more letters are capitalized ("Mite Mijalkov1, Ludvig Storm2",
        "Department of Physics, University of Gothenburg, Sweden").

    """

    words = [word for word in re.findall(r"[^\W\d_][\w'’-]*", text)
             if len(word) > 1]
    if not words:
        return False

    capitalized = sum(bool(_CAPITALIZED.match(word)) for word in words)
    return capitalized > rules.byline_share * len(words)


def _flat(text: str) -> str:
    """Return text without spaces, for comparing contexts.

    Parameters
    ----------
    text: str
        Any text.

    Returns
    -------
    str
        Lowercase, without whitespace, signs that nobody knows and the "|"
        between the cells of a table, so the PDF's glyph text and the
        extracted text compare; symbols are kept ("H = α/2" gives "h=α/2"),
        so a short line start still has context.

    """

    return re.sub(r"\s+|[□|]", "", _readable_signs(text).casefold())
