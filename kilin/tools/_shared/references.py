"""Find a paper's reference list and split it into entries, as printed.

Several registered tools need a paper's own reference entries: the report
tool copies some into a briefing, and a citation checker matches them
against other files. This private implementation keeps the layout rules
in one place, so tools do not import one another to reuse them.

The rules are deterministic and model-free. They identify bounded reference
lists and split them at entry numbers, or (for
two-column PDFs, which print the numbers apart from the entries) at the
ends of entries; numbers printed alone are given back to their entries.
Indexed passages overlap, so their shared lines are read once. Extracted
PDF text can interleave the two columns of a reference list, so when the
caller passes the PDF, its pages are read again in column order. Every
entry is the paper's own text; an unusual layout can still split or join
entries wrongly. A paper whose list has no heading at all (Physical Review
Letters prints it right after the acknowledgments) has it found by its
shape instead: a run of entries numbered 1, 2, 3, ... at line starts that
read like references (not merely contain dates). Numbering may use
brackets, a full stop or a closing parenthesis. Compact interior notes
can be bounded by successive numbers but do not provide evidence by
themselves. Explicit headings take precedence over a run in their
own list. Index-derived list bounds isolate
the corresponding citing passages. Alternate PDF representations must
contain the same identifiable lists, and recorded native or OCR page
provenance restricts the allowed replacement text. Uncertain unheaded
runs are not inferred; when a plausible earlier bibliography cannot be
bounded, the later citing text is withheld rather than guessed.

The numeric thresholds are not owned here: each caller passes a
``ReferenceLayout`` built from its own validated ``defaults.json``.

Key Features
------------

- **Nothing invented**

    Entries are copied from the paper, with lines joined and words
    hyphenated across lines rejoined.

- **Layout-aware splitting**

    Numbered lists split at their numbers. Author-year lists use author
    headings, including wrapped author lists with the year on a later line.
    Other lists split after a line that ends an entry.

- **Page furniture removed**

    Page numbers, lone entry numbers, and running heads and footers are
    dropped.

Module Structure
----------------

- ``ReferenceLayout``

    The caller's thresholds for finding and splitting entries.

- ``ReferenceEntry``

    One entry, with its printed (or inferred) reference number.

- ``reference_body``

    Return the paper's passages before its reference list.

- ``ReferenceList`` and ``reference_lists``

    Every reference list of a paper (a main and a supplementary one),
    with its heading and entries.

- ``reference_list``

    Return one of the paper's headed or inferred reference lists.

- ``reference_entries`` and ``numbered_reference_entries``

    Split the paper's reference list into entries, as printed, with or
    without their reference numbers.

- ``joined_text``

    Join passages without repeating the lines they overlap on.

- ``pdf_text``

    Read a PDF's pages in column order.

Examples
--------
>>> from kilin.tools._shared.references import (
...     ReferenceLayout,
...     reference_entries,
... )
>>> layout = ReferenceLayout(
...     max_characters=40000,
...     numbered_entries_min=5,
...     running_line_repeats=3,
...     running_line_words=12,
...     entry_min_words=5,
... )
>>> reference_entries((), layout)
[]

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from io import BytesIO
import re
from typing import Final
import unicodedata

from kilin.chunking import Chunk
from kilin.sources.sources import SourceFile

__all__ = [
    "ReferenceEntry",
    "ReferenceLayout",
    "ReferenceList",
    "joined_text",
    "numbered_reference_entries",
    "pdf_text",
    "reference_body",
    "reference_entries",
    "reference_list",
    "reference_lists",
]

# The heading that starts a reference list, also for a supplementary or
# methods list ("Supplementary References", "Methods references",
# "References and Notes"). A paper can have several; the caller picks one.
_REFERENCES_HEADING: Final[re.Pattern[str]] = re.compile(
    r"^\s*#*\s*(?:(?:supplementary|supplemental|additional|online|si|"
    r"methods?)\s+)?(references(?:\s+and\s+notes)?|notes\s+and\s+references"
    r"|bibliography|literature cited|works cited)\s*:?\s*$",
    flags=re.I | re.M,
)
# Shared printed numbering grammar for discovery and splitting.
_NUMBER_MARKER: Final[str] = r"(?:\[(\d{1,3})\]|(\d{1,3})[.)])"
_ENTRY_START: Final[re.Pattern[str]] = re.compile(
    rf"^\s*{_NUMBER_MARKER}\s+(\S.*)$"
)
# The end of an entry: "(2019).", "2019.", "2023;24(9):557–74.", a year
# followed by pages ("1995; 289–300.", "2016, 160422."), a PMID, or a DOI.
# Two-column PDFs print the numbers apart from the entries, so ends
# separate entries more reliably than numbers.
_ENTRY_END: Final[re.Pattern[str]] = re.compile(
    r"(?:\((?:19|20)\d\d[a-z]?\)\.?"
    r"|\b(?:19|20)\d\d[a-z]?\."
    r"|\d+(?:\(\d+\))?:\s*[\w–-]+\."
    r"|\b(?:19|20)\d\d[a-z]?[;,]\s*[\w–-]+\."
    r"|PMID:\s*\d+"
    r"|doi\.org/\S+[0-9A-Za-z])\s*$"
)
# A number printed alone ("2.", "[2]") in a column of its own.
_LONE_NUMBER: Final[re.Pattern[str]] = re.compile(
    rf"^\s*{_NUMBER_MARKER}\s*$"
)
# Share of a page's text lines starting in its right half that makes it a
# two-column page.
_RIGHT_COLUMN_SHARE: Final[float] = 0.25
# Running heads and footers: "PLOS ONE | https://...", "12 / 25".
_FURNITURE: Final[re.Pattern[str]] = re.compile(
    r"\|\s*https?://|(?<![\w./])\d+\s*/\s*\d+\s*$"
    r"|^\s*\d+\s+of\s+\d+(?!\d)"
)
# Headings after the reference list, where it ends: alone on the line, or
# followed by text ("Acknowledgements This work ..."). Not "Methods", which
# starts journal names ("Nat\nMethods 18, ...").
_AFTER_REFERENCES: Final[re.Pattern[str]] = re.compile(
    r"^\s*#*\s*(acknowledge?ments?|author contributions|funding|competing "
    r"interests|additional information|supplementary information|data "
    r"availability|code availability|appendix|"
    r"(?:supplementary|supplemental)\s+"
    r"(?:methods?|results?|discussion))\s*(?::|$|\s+[A-Z][a-z])",
    flags=re.I,
)
# A table or figure caption after the list ("Table 1. ...", "Fig. 2 |",
# "Supplementary Figure S3:"), where the list ends: its rows and legend
# are not references.
_CAPTION: Final[re.Pattern[str]] = re.compile(
    r"^\s*#*\s*(?:supplementary\s+|extended\s+data\s+)?"
    r"(?:table|fig\.?|figure|box)\s*S?\d+[a-z]?\s*(?:[.:|]|$|\s+[A-Z])",
    flags=re.I,
)
# Most a printed entry number may skip ahead of the previous one (a
# missing or merged entry); a larger jump, or a number going back, is a
# number inside an entry ("…919–\n927. https://doi…"), not a new entry.
_NUMBER_STEP_MAX: Final[int] = 3
# A line ending inside a URL or DOI ("https://doi.org/10.1016/j.x.2013."),
# which continues on the next line even when it looks like an entry end.
_BROKEN_URL: Final[re.Pattern[str]] = re.compile(
    r"(?:https?://|doi\.\s*org/|\b10\.\d{4,9}/)\S*[./_-]\s*$"
)
# The start of an author-year entry: "Smith, J. A., ... (2020)" (APA,
# Harvard), "Smith JA, Lee B, ..." or "Hunter JD. 2007." (eLife), "The
# pandas development team. 2020."; in an unnumbered list it starts a new
# entry once the entry before has its year.
_SURNAME: Final[str] = (
    r"(?:(?i:van|von|der|den|de|del|di|da|du|la|le)\s+)*"
    r"[^\W\d_a-zß-ÿ][\w'’\-]*(?:\s+[^\W\d_a-zß-ÿ][\w'’\-]*)?"
)
# The year must follow a sequence of surnames and initials, not a title
# with a parenthesized year near its end ("Smith, J. Title ... (2020)").
_APA_INITIALS: Final[str] = r"[A-Z]\.(?:\s*-?\s*[A-Z]\.)*"
_APA_AUTHOR: Final[str] = rf"{_SURNAME},\s+{_APA_INITIALS}"
_ELIFE_AUTHOR: Final[str] = (
    rf"{_SURNAME}\s+[A-Z]{{1,3}}(?:-[A-Z]{{1,2}})?"
)
# The first line of a wrapped author list may not yet contain its year.
# Start a new unnumbered entry at such a line only after the previous
# entry's date is already known. The following author lines belong to
# the new entry until its date is read.
_WRAPPED_AUTHOR_HEAD: Final[re.Pattern[str]] = re.compile(
    rf"^{_APA_AUTHOR}(?:,\s*(?:&\s*|and\s+)?{_APA_AUTHOR})+"
    r"(?:,\s*(?:&|and)?)?\s*$"
    rf"|^{_ELIFE_AUTHOR}(?:,\s*{_ELIFE_AUTHOR})+\s*,?\s*$"
)
_AUTHOR_YEAR_HEAD: Final[re.Pattern[str]] = re.compile(
    rf"^{_APA_AUTHOR}(?:,?\s*(?:,|and\s+|&\s+)?{_APA_AUTHOR})*"
    r"\s*\((?:19|20)\d\d[a-z]?\)"
    rf"|^{_SURNAME}\s+[A-Z]{{1,3}}(?:-[A-Z]{{1,2}})?(?:,\s+{_SURNAME}\s+[A-Z]"
    r"|\.\s+(?:19|20)\d\d[a-z]?\.)"
    r"|^(?:The\s+)?[A-Z][\w-]*(?:\s+[\w-]+){0,4}\.\s+(?:19|20)\d\d[a-z]?\.\s"
)
# The year of an author-year entry: "(2020)", or "2020." before the title.
_ENTRY_HAS_YEAR: Final[re.Pattern[str]] = re.compile(
    r"\((?:19|20)\d\d[a-z]?\)|\b(?:19|20)\d\d[a-z]?\.(?=\s|$)"
)
# A number broken off the line before: the rest of a PMID ("PMID: 1772" /
# "8438"), a DOI or URL ("joss." / "02668"), or a page range ("p. 87–" /
# "90.").
_OPEN_RANGE: Final[re.Pattern[str]] = re.compile(r"\d\s*[–-]\s*$")
_SHORT_PMID: Final[re.Pattern[str]] = re.compile(r"PMID:\s*\d{1,6}\s*$")
_DIGITS_LINE: Final[re.Pattern[str]] = re.compile(r"^\s*\d+\.?\s*$")
_BARE_DIGITS: Final[re.Pattern[str]] = re.compile(r"^\s*\d+\s*$")
# Accents printed apart from their letter ("Fu¨ rth", "Rı´o", "Carle´ n").
_SPACING_ACCENT: Final[re.Pattern[str]] = re.compile(
    r"([A-Za-zı])\s?([¨´`ˆ˜¸])\s?(?=\w)"
)
_COMBINING: Final[dict[str, str]] = {
    "¨": "\u0308", "´": "\u0301", "`": "\u0300", "ˆ": "\u0302",
    "˜": "\u0303", "¸": "\u0327",
}
# A list with fewer printed numbers than this share of its entries is
# unnumbered: those few are stray numbers.
_PRINTED_SHARE_MIN: Final[float] = 0.5
# A line that always continues the entry before it (its DOI or PMID).
_CONTINUATION: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:https?://|doi\b|pmid\b|pmcid\b|arxiv\b|10\.\d{4,9}/)",
    re.I,
)
# Page numbers between entries ("12", "Page 12") are skipped.
_PAGE_LINE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:page\s*)?\d{1,4}\s*$", flags=re.I
)
# A printed entry number at a line start, with or without a heading.
# A page of extracted PDF text can start after a form feed. In-text
# citations at a line start ("[35,38] and its saturation") form no run.
_NUMBERED_MARKER: Final[re.Pattern[str]] = re.compile(
    rf"(?:^|(?<=\f))[ \t]*{_NUMBER_MARKER}"
    r"(?=[ \t]+\S|[ \t]*$)",
    re.M,
)
# The name such a list is given; with several, each is numbered.
_UNTITLED_HEADING: Final[str] = "References (no heading)"
# A recognizable author or a strong publication identifier is needed.
# A year alone also describes ordinary dated milestones or numbered steps.
_UNTITLED_ENTRIES_MIN: Final[int] = 5
_UNTITLED_REFERENCE_SHARE: Final[float] = 0.6
_UNTITLED_ENTRY_CHARACTERS: Final[int] = 600
_REFERENCE_MARK: Final[re.Pattern[str]] = re.compile(
    r"\((?:19|20)\d\d[a-z]?\)|\barXiv:|\bdoi\b|doi\.org/", re.I
)
_INLINE_TEXT: Final[re.Pattern[str]] = re.compile(r"[ \t]+\S")
_REFERENCE_AUTHOR: Final[re.Pattern[str]] = re.compile(
    rf"^(?:{_APA_AUTHOR}|{_APA_INITIALS}\s+{_SURNAME}\b"
    rf"|{_SURNAME}\s+{_APA_INITIALS}|{_ELIFE_AUTHOR}(?=[,.]))"
)
_REFERENCE_IDENTIFIER: Final[re.Pattern[str]] = re.compile(
    r"\b10\.\d{4,9}/\S+|\bPMID:\s*\d{4,}|\bPMCID:\s*PMC\d+|"
    r"\barXiv:\s*(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})", re.I,
)
# Identifier-only entries may include a DOI label or resolver URL.
_LOCATOR_PREFIX: Final[re.Pattern[str]] = re.compile(
    r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", re.I,
)
# Article-number footers are meaningful only with matching PDF pages.
_ARTICLE_PAGE: Final[re.Pattern[str]] = re.compile(
    r"([0-9]{6})-([1-9][0-9]{0,2})"
)
_UNTITLED_LISTS_MAX: Final[int] = 3


@dataclass(frozen=True, slots=True)
class _ListSpan:
    """One bibliography's boundaries in a particular text.

    Attributes
    ----------
    start: int
        Beginning of its heading or first numbered entry.
    end: int
        Beginning of the entries (after the heading, when present).
    stop: int
        Exclusive end of the list, before any following body text.
    heading: str
        Its printed heading or a deterministic label for an untitled list.
    untitled: bool
        Whether the list was inferred from a numbered run.

    """

    start: int
    end: int
    stop: int
    heading: str
    untitled: bool = False


def _untitled_name(number: int, count: int) -> str:
    """Return a distinct label for a list printed without a heading.

    Parameters
    ----------
    number: int
        The list's position among the untitled lists, from 1.
    count: int
        How many untitled lists the paper has.

    Returns
    -------
    str
        The untitled heading or a label including its ordinal.

    """

    if count == 1:
        return _UNTITLED_HEADING
    return f"{_UNTITLED_HEADING[:-1]}, list {number})"


def _list_spans(
    text: str, *, titled_only: bool = False,
) -> list[_ListSpan]:
    """Find headed and unheaded lists in their actual document order.

    Parameters
    ----------
    text: str
        One representation of the paper's text.
    titled_only: bool, optional
        Allow only explicit headings when there are no indexed passages.

    Returns
    -------
    list[_ListSpan]
        Nonoverlapping bibliography bounds. A printed heading owns the
        numbered run within its bounds; other qualifying runs remain
        independent lists. Ambiguous unheaded runs are not inferred.

    """

    headings = list(_REFERENCES_HEADING.finditer(text))
    runs = _untitled_runs(text)
    found = []
    for index, match in enumerate(headings):
        limit = (headings[index + 1].start()
                 if index + 1 < len(headings) else len(text))
        stop = _headed_stop(text, match.end(), limit, runs)
        found.append(_ListSpan(
            match.start(), match.end(), stop,
            " ".join(match.group(0).split()).strip("#: "),
        ))
    if titled_only:
        return found
    independent = [(first, stop) for first, stop in runs if not any(
        span.start <= first < span.stop for span in found
    )]
    found.extend(
        _ListSpan(first, first, stop,
                  _untitled_name(number, len(independent)), True)
        for number, (first, stop) in enumerate(independent, start=1)
    )
    return sorted(found, key=lambda span: span.start)


def _headed_stop(
    text: str, start: int, limit: int, runs: list[tuple[int, int]],
) -> int:
    """Bound a headed list by a heading, caption or confirmed restart.

    Parameters
    ----------
    text: str
        The paper's text.
    start: int
        Offset just after the heading.
    limit: int
        Next reference heading or end of the text.
    runs: list[tuple[int, int]]
        Independently recognized numbered lists with exact bounds.

    Returns
    -------
    int
        Exclusive list end. When the following body cannot be separated,
        keep the conservative explicit bound, so it cannot be cited as
        the body of a later list.

    """

    position = start
    for line in text[start:limit].splitlines(keepends=True):
        if _ends_list(line):
            limit = position
            break
        position += len(line)
    numbers = list(_NUMBERED_MARKER.finditer(text, start, limit))
    last, last_offset = 0, None
    for match in numbers:
        number = int(match.group(1) or match.group(2))
        if number == 1 and last >= 2 and last_offset is not None:
            # A confirmed next bibliography, or the customary restart
            # after a complete numbered list (possibly a table).
            if last >= _UNTITLED_ENTRIES_MIN or any(
                first == match.start() for first, _ in runs
            ):
                stop = _entry_stop(text, last_offset, match.start())
                return stop if stop is not None else match.start()
        if not last or last < number <= last + _NUMBER_STEP_MAX:
            last, last_offset = number, match.start()
    # Do not infer the final boundary of reordered or detached-column
    # numbers from one line's position.
    if (numbers and last_offset == numbers[-1].start() and all(
        bool(_INLINE_TEXT.match(text, m.end()))
        for m in numbers
    )):
        ordered = [int(m.group(1) or m.group(2)) for m in numbers]
        if ordered[0] == 1 and all(
            0 < b - a <= _NUMBER_STEP_MAX
            for a, b in zip(ordered, ordered[1:])
        ) and last_offset is not None:
            stop = _entry_stop(text, last_offset, limit)
            if stop is not None and _reads_like_entry(
                text[last_offset:stop]
            ):
                return stop
    return limit


def _numbered_runs(text: str) -> list[list[re.Match[str]]]:
    """Collect candidate runs of roughly consecutive numbers from one.

    Parameters
    ----------
    text: str
        Text that may contain numbered bibliography entries.

    Returns
    -------
    list[list[re.Match[str]]]
        Numbered markers in order. A restart at one starts a new run;
        unrelated page numbers and wrapped locators are not new items.

    """

    runs: list[list[re.Match[str]]] = []
    last = 0
    for match in _NUMBERED_MARKER.finditer(text):
        number = int(match.group(1) or match.group(2))
        if number == 1:
            runs.append([match])
            last = 1
        elif runs and last < number <= last + _NUMBER_STEP_MAX:
            runs[-1].append(match)
            last = number
    return runs


def _untitled_runs(text: str) -> list[tuple[int, int]]:
    """Recognize bounded, sequential reference runs without headings.

    Parameters
    ----------
    text: str
        A paper's text.

    Returns
    -------
    list[tuple[int, int]]
        First-entry and exclusive end offsets, never just the start of
        the last entry. At least five numbered items, adequate reference
        shape, and a recognizable last-entry end are required. Prose
        between completed entries invalidates a run; a restart at 1
        starts another candidate.

    """

    runs = _numbered_runs(text)
    found = []
    for run_index, run in enumerate(runs):
        if len(run) < _UNTITLED_ENTRIES_MIN:
            continue
        offsets = [match.start() for match in run]
        limit = (runs[run_index + 1][0].start()
                 if run_index + 1 < len(runs) else len(text))
        ends = offsets[1:] + [limit]
        like = 0
        stop = None
        continuous = True
        for index, (begin, end) in enumerate(zip(offsets, ends)):
            stop = _entry_stop(text, begin, end)
            # A compact interior note can be bounded by its next printed
            # number even without a conventional bibliographic ending.
            # Do not extend an already completed strong entry into prose.
            if 0 < index < len(offsets) - 1 and (
                stop is None or not _reads_like_entry(text[begin:stop])
            ):
                stop = _bounded_item_stop(text, begin, end) or stop
            if stop is None:
                continuous = False
                break
            if _reads_like_entry(text[begin:stop]):
                like += 1
            elif index in (0, len(offsets) - 1):
                continuous = False
                break
            if index < len(offsets) - 1 and any(
                line.strip() and not _PAGE_LINE.match(line)
                and not _FURNITURE.search(line)
                for line in text[stop:end].splitlines()
            ):
                continuous = False
                break
        if (continuous and stop is not None
                and like >= _UNTITLED_REFERENCE_SHARE * len(offsets)):
            found.append((offsets[0], stop))
    return found if len(found) <= _UNTITLED_LISTS_MAX else []


def _reads_like_entry(text: str) -> bool:
    """Require bibliographic structure beyond a parenthesized date.

    Parameters
    ----------
    text: str
        One numbered item, including its number.

    Returns
    -------
    bool
        A bounded item with a recognizable author and bibliographic date
        or locator, or a standalone strong publication identifier.
        Years and identifiers embedded in instructions alone do not
        distinguish ordinary numbered steps from bibliographies.

    """

    if len(text) > _UNTITLED_ENTRY_CHARACTERS:
        return False
    item = _NUMBERED_MARKER.sub("", text, count=1).strip()
    locator = _LOCATOR_PREFIX.sub("", item, count=1).rstrip(".")
    return bool(_REFERENCE_IDENTIFIER.fullmatch(locator) or (
        _REFERENCE_AUTHOR.match(item) and (
            _REFERENCE_IDENTIFIER.search(item)
            or _REFERENCE_MARK.search(item)
            or any(_ENTRY_END.search(line.strip())
                   for line in item.splitlines())
        )
    ))


def _entry_stop(text: str, offset: int, limit: int) -> int | None:
    """Bound an entry with a recognizable ending and its continuations.

    Parameters
    ----------
    text: str
        The paper's text.
    offset: int
        Start of a numbered entry.
    limit: int
        Next numbered entry or explicit list boundary.

    Returns
    -------
    int | None
        Exclusive offset after the completed entry, including continued
        DOI/PMID and split numeric locators, not following ordinary prose.
        None when an end cannot be established reliably.

    """

    position = offset
    stop = None
    previous = ""
    content = ""
    for line in text[offset:limit].splitlines(keepends=True):
        stripped = line.strip()
        if _ends_list(line):
            break
        if not stripped:
            position += len(line)
            continue
        broken = bool(previous and (
            (_DIGITS_LINE.match(stripped) and _OPEN_RANGE.search(previous))
            or (_BARE_DIGITS.match(stripped) and (
                _SHORT_PMID.search(previous) or _BROKEN_URL.search(previous)
            ))
            or (_BROKEN_URL.search(previous) and re.match(
                r"^\S+(?:\s+PMID:\s*\d+)?$", stripped, re.I,
            ))
        ))
        continuation = broken or bool(_CONTINUATION.match(stripped))
        if not broken and (_PAGE_LINE.match(line) or _FURNITURE.search(line)):
            position += len(line)
            continue
        if stop is not None and not continuation:
            break
        position += len(line)
        if position - offset > _UNTITLED_ENTRY_CHARACTERS:
            break
        content = (content + " " + stripped).strip()
        previous = previous + stripped if broken else stripped
        # An author followed by a date is a head, not an entry end.
        item = _NUMBERED_MARKER.sub("", content, count=1).strip()
        head = _AUTHOR_YEAR_HEAD.match(item)
        date_only = bool(head and not item[head.end():].strip(" ."))
        terminal = previous.rstrip(".")
        identifier_end = any(
            match.end() == len(terminal)
            for match in _REFERENCE_IDENTIFIER.finditer(terminal)
        )
        complete = not date_only and bool(
            _ENTRY_END.search(previous) or identifier_end
        )
        if complete and not _OPEN_RANGE.search(previous):
            stop = position
        elif continuation:
            stop = None
    return stop


def _bounded_item_stop(text: str, offset: int, limit: int) -> int | None:
    """Bound a compact interior numbered item without a printed locator.

    Parameters
    ----------
    text: str
        The paper's text.
    offset: int
        Beginning of an interior numbered item.
    limit: int
        Beginning of the next numbered item.

    Returns
    -------
    int | None
        Exclusive end of a single compact paragraph ending in a full
        stop, with no intervening heading. A note or supplementary link
        may lack a conventional reference ending. This is a boundary
        alone, not additional evidence that the item is bibliographic.

    """

    stop = None
    gap = False
    position = offset
    for line in text[offset:limit].splitlines(keepends=True):
        position += len(line)
        if _ends_list(line):
            return None
        if _PAGE_LINE.match(line) or _FURNITURE.search(line):
            continue
        if not line.strip():
            gap = stop is not None
            continue
        if gap or position - offset > _UNTITLED_ENTRY_CHARACTERS:
            return None
        stop = position
    if stop is None or not text[offset:stop].strip().endswith("."):
        return None
    return stop


def _contains_uncertain_list(text: str) -> bool:
    """Detect possible bibliography material in an ambiguous body span.

    Parameters
    ----------
    text: str
        Candidate citing text outside the accepted bibliography spans.

    Returns
    -------
    bool
        True if a numbered run contains at least two bibliographic
        items, but was not accepted as a bounded list. Do not treat
        their numbers as citations of a later bibliography.

    """

    runs = _numbered_runs(text)
    for index, run in enumerate(runs):
        starts = [match.start() for match in run]
        limit = (runs[index + 1][0].start()
                 if index + 1 < len(runs) else len(text))
        shaped = 0
        for start, end in zip(starts, starts[1:] + [limit]):
            stop = _entry_stop(text, start, end)
            candidate = text[start:stop] if stop is not None else text[
                start:min(end, start + _UNTITLED_ENTRY_CHARACTERS)
            ]
            if _reads_like_entry(candidate):
                shaped += 1
                if shaped >= 2:
                    return True
    return False


def _body_for_span(
    passages: Sequence[Chunk], parts: Sequence[tuple[int, str]],
    spans: Sequence[_ListSpan], which: int,
) -> tuple[Chunk, ...]:
    """Project a list's citing interval onto original indexed passages.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The original indexed passages, in order.
    parts: Sequence[tuple[int, str]]
        Their overlap-free text with skipped-head lengths.
    spans: Sequence[_ListSpan]
        Bibliographies of the joined indexed text.
    which: int
        Selected list position (including negative indexing).

    Returns
    -------
    tuple[Chunk, ...]
        Only the text between the preceding list's end and the selected
        list's start, retaining original physical paths, page metadata,
        identifiers and clipped line ranges. Empty for an invalid index.

    """

    try:
        span = spans[which]
    except IndexError:
        return ()
    index = which % len(spans)
    begin = spans[index - 1].stop if index else 0
    end = span.start
    indexed = "\n".join(kept for _, kept in parts)
    if _contains_uncertain_list(indexed[begin:end]):
        return ()
    position = 0
    body = []
    for passage, (dropped, kept) in zip(passages, parts):
        left = max(begin - position, 0)
        right = min(end - position, len(kept))
        if left < right and kept[left:right].strip():
            first, last = dropped + left, dropped + right
            if first == 0 and last == len(passage.text):
                body.append(passage)
            else:
                body.append(replace(
                    passage, text=passage.text[first:last],
                    start_line=passage.start_line + passage.text[:first]
                    .count("\n"),
                    end_line=min(
                        passage.end_line, passage.start_line
                        + passage.text[:last].count("\n"),
                    ),
                ))
        position += len(kept) + 1
        if position >= end:
            break
    return tuple(body)


@dataclass(frozen=True, slots=True)
class ReferenceLayout:
    """The caller's thresholds for finding and splitting entries.

    Each tool builds one from its own validated ``defaults.json``; this
    module has no defaults of its own.

    Attributes
    ----------
    max_characters: int
        Most characters read from the beginning of the reference
        entries; longer lists are cut.
    numbered_entries_min: int
        Fewest numbered lines ("12. ...", "[12] ...", "12) ...") for
        a headed list to be split at the numbers. An inferred list
        already has its printed boundaries established by discovery.
    running_line_repeats: int
        Repetitions in the paper that make a short line a running head or
        footer ("J. Smith et al.", "Journal Name 35 (2026) 102791").
    running_line_words: int
        Most words of a line that can be a running head or footer.
    entry_min_words: int
        Fewest words of an entry; shorter ones are page furniture.

    """

    max_characters: int
    numbered_entries_min: int
    running_line_repeats: int
    running_line_words: int
    entry_min_words: int


@dataclass(frozen=True, slots=True)
class ReferenceEntry:
    """One entry of a paper's reference list.

    Attributes
    ----------
    number: int
        The entry's reference number: as printed, or (when ``printed`` is
        False) the number after the previous entry's.
    text: str
        The entry as printed, without its number.
    printed: bool
        Whether the paper prints the number with this entry.

    """

    number: int
    text: str
    printed: bool


@dataclass(frozen=True, slots=True)
class ReferenceList:
    """One headed or inferred reference list of a paper.

    Attributes
    ----------
    index: int
        Its position among the paper's lists, from zero.
    heading: str
        Printed heading or a deterministic label for an inferred list.
    entries: tuple[ReferenceEntry, ...]
        Its entries (``numbered_reference_entries``).

    body: tuple[Chunk, ...]
        The citing passages cut using this same list's indexed bounds.
        Empty when no indexed citing text is available.

    """

    index: int
    heading: str
    entries: tuple[ReferenceEntry, ...]
    body: tuple[Chunk, ...] = ()

    @property
    def label(self) -> str:
        """Return a short description for asking the user.

        Returns
        -------
        str
            The heading, the entry count and the number range, such as
            "Supplementary References (12 entries, 1–12)".

        """

        if not self.entries:
            return f"{self.heading} (no entries)"
        first, last = self.entries[0].number, self.entries[-1].number
        count = len(self.entries)
        return (
            f"{self.heading} ({count} "
            f"{'entry' if count == 1 else 'entries'}, {first}–{last})"
        )


def reference_body(
    passages: Sequence[Chunk], which: int = -1
) -> tuple[Chunk, ...]:
    """Return the paper's passages that cite one of its reference lists.

    In-text citations are looked for here, so the reference list's own
    numbers are not mistaken for citations.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.
    which: int, optional
        The reference list, as an index into the paper's lists (``-1``,
        the default, is the last).

    Returns
    -------
    tuple[Chunk, ...]
        The passages before that list's heading ("References",
        "Supplementary References", ...), or before its first entry when
        it has no heading (``_list_spans``); the passage holding it
        is cut just before it. For a later list, only the text after the
        end of the list before it (a supplement citing its own list).
        Every passage when there is no list. If the citing interval
        contains a possible unbounded earlier bibliography, return no
        passages. Text after the selected list is not included.

    """

    parts, _ = _reference_parts(passages)
    spans = _list_spans("\n".join(kept for _, kept in parts))
    if not spans:
        return tuple(passages)
    return _body_for_span(passages, parts, spans, which)


def _ends_list(line: str) -> bool:
    """Return whether a line ends a reference list.

    Parameters
    ----------
    line: str
        A line after the list's heading.

    Returns
    -------
    bool
        True for a following heading ("Acknowledgements", "Supplementary
        information"), a table or figure caption, or another reference
        list's heading.

    """

    return bool(
        _AFTER_REFERENCES.match(line)
        or _CAPTION.match(line)
        or _REFERENCES_HEADING.match(line)
    )


def reference_list(
    passages: Sequence[Chunk],
    layout: ReferenceLayout,
    file: Path | bytes | None = None,
    which: int = -1,
    *,
    cached_pdf: SourceFile | None = None,
) -> str:
    """Return one of the paper's headed or inferred reference lists.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.
    layout: ReferenceLayout
        The caller's thresholds; ``max_characters`` limits the list.
    file: pathlib.Path | bytes | None, optional
        The paper on disk. For a PDF, the list is read again from the
        page layout in column order (``pdf_text``), because extracted text
        can interleave the columns of a two-column list. Defaults to
        ``None``: the passages' text.
    which: int, optional
        The list, as an index into the paper's lists (``-1``, the
        default, is the last).

    cached_pdf: SourceFile | None, optional
        Accepted indexed PDF representation, when available. Defaults to
        None; OCR pages are then reconstructed from indexed passages.

    Returns
    -------
    str
        Text after that list's heading ("References", "Supplementary
        References", "Bibliography", "Literature cited", "Works cited"),
        or from its first entry when the paper prints no heading
        (``_list_spans``), up to the next list and
        ``layout.max_characters`` at most; empty when there is none. Lines
        that overlapping passages repeat are included once. The passages
        are used when the PDF cannot be read or has no list.

    """

    text = _source_text(passages, file, cached_pdf=cached_pdf)
    spans = _list_spans(text, titled_only=not passages)
    try:
        span = spans[which]
    except IndexError:
        return ""
    stop = min(span.stop, span.end + layout.max_characters)
    return text[span.end:stop].strip()


def reference_lists(
    passages: Sequence[Chunk],
    layout: ReferenceLayout,
    file: Path | bytes | None = None,
    *,
    accept_short: Callable[[str], bool] | None = None,
    cached_pdf: SourceFile | None = None,
) -> list[ReferenceList]:
    """Return every reference list of the paper that has entries.

    A manuscript can print a main and a supplementary list, each numbered
    from 1; a citation number then means a different entry in each, so
    the caller checks one list and, when there are several, asks which.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.
    layout: ReferenceLayout
        The caller's thresholds.
    file: pathlib.Path | bytes | None, optional
        The paper on disk, for a PDF's column order. Defaults to ``None``.
    accept_short: Callable[[str], bool] | None, optional
        As for ``numbered_reference_entries``.

    cached_pdf: SourceFile | None, optional
        Accepted indexed PDF representation, when available. Defaults to
        None; OCR pages are then reconstructed from indexed passages.

    Returns
    -------
    list[ReferenceList]
        In the paper's order, with the corresponding citing passages;
        lists without entries (a heading in a table of contents, for
        example) are left out, but ``index`` still counts
        them, so it can be passed as ``which``.

    """

    parts, _ = _reference_parts(passages)
    indexed = "\n".join(kept for _, kept in parts)
    indexed_spans = _list_spans(indexed)
    text = _source_text(passages, file, cached_pdf=cached_pdf)
    found: list[ReferenceList] = []
    for index, span in enumerate(
        _list_spans(text, titled_only=not passages)
    ):
        entries = _parse_entries(text, span, layout, accept_short)
        if entries:
            body = _body_for_span(passages, parts, indexed_spans, index)
            found.append(ReferenceList(
                index, span.heading, tuple(entries), body,
            ))
    return found


def reference_entries(
    passages: Sequence[Chunk],
    layout: ReferenceLayout,
    file: Path | bytes | None = None,
) -> list[str]:
    """Split the paper's reference list into entries, as printed.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.
    layout: ReferenceLayout
        The caller's thresholds for splitting and filtering entries.
    file: pathlib.Path | bytes | None, optional
        The paper on disk, for a PDF's column order (``reference_list``).
        Defaults to ``None``.

    Returns
    -------
    list[str]
        The texts of ``numbered_reference_entries``, in order.

    """

    return [
        entry.text
        for entry in numbered_reference_entries(passages, layout, file)
    ]


def numbered_reference_entries(
    passages: Sequence[Chunk],
    layout: ReferenceLayout,
    file: Path | bytes | None = None,
    *,
    accept_short: Callable[[str], bool] | None = None,
    which: int = -1,
    cached_pdf: SourceFile | None = None,
) -> list[ReferenceEntry]:
    """Split one of the paper's reference lists into numbered entries.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.
    layout: ReferenceLayout
        The caller's thresholds for splitting and filtering entries.
    file: pathlib.Path | bytes | None, optional
        The paper on disk, for a PDF's column order (``reference_list``).
        Defaults to ``None``.
    accept_short: Callable[[str], bool] | None, optional
        Optional rule retaining an explicitly numbered short citation
        that carries enough bibliographic information for the caller.
        The default preserves the original minimum-word filtering.
    which: int, optional
        The list, as an index into the paper's lists (``-1``, the
        default, is the last).

    cached_pdf: SourceFile | None, optional
        Accepted indexed PDF representation, when available. Defaults to
        None; OCR pages are then reconstructed from indexed passages.

    Returns
    -------
    list[ReferenceEntry]
        One entry per reference, without the paper's own number, with
        lines joined (and words hyphenated across lines rejoined).
        Inferred lists are split at the discovered printed markers,
        including detached numbers. For headed lists, when at least
        ``layout.numbered_entries_min`` lines start with a number
        ("12. ...", "[12] ...") and no number stands alone, a new entry
        starts at each number; otherwise (as two-column PDFs print them)
        also after a line that ends an entry (a year, volume and pages, a
        PMID, or a DOI), unless the next line is a DOI or PMID (a URL or
        DOI broken over lines is joined without a space), and at a
        line that starts like an author-year entry ("Smith, J. A., ...
        (2020)", "Smith JA, Lee B, ...", "Hunter JD. 2007.") once the entry
        before has its year. In an unnumbered author-year list, a single
        recognizable entry head is enough to keep following title lines
        with that entry. Numbers broken off a PMID, DOI or page range
        are joined back, and accents printed apart from their letters
        ("Fu¨ rth") are joined. A number
        that does not follow the previous entry's (more than
        ``_NUMBER_STEP_MAX`` ahead, or back) starts no entry: it is part
        of the entry ("…919–\\n927. https://doi…"); a list that starts
        again at 1 ends there. Numbers printed alone ("6.", "7.") are
        given, in order, to the entries that start without one. Page
        numbers, running heads and footers (short lines repeated
        ``layout.running_line_repeats`` or more times in the paper), and
        entries of fewer than ``layout.entry_min_words`` words are dropped
        unless an explicitly numbered short entry passes
        ``accept_short``. The list stops at a following heading such as
        "Acknowledgements", a table or figure caption, or another list's
        heading. An entry without a printed number takes the number after
        the previous entry's (``printed`` is then False); when fewer than
        half the entries print one, the list is numbered in order and none
        counts as printed. Empty when no reference list can be reliably
        identified.

    """

    text = _source_text(passages, file, cached_pdf=cached_pdf)
    spans = _list_spans(text, titled_only=not passages)
    try:
        span = spans[which]
    except IndexError:
        return []
    return _parse_entries(text, span, layout, accept_short)


def _inferred_lines(
    text: str, repeats: Counter[str], layout: ReferenceLayout,
) -> list[str]:
    """Put each bounded inferred item on one numbered line.

    Parameters
    ----------
    text: str
        Text within one inferred bibliography, possibly length-limited.
    repeats: collections.Counter[str]
        Repetition counts from the selected document representation.
    layout: ReferenceLayout
        The caller's cleanup thresholds.

    Returns
    -------
    list[str]
        One line per nonempty numbered item. Inferred lists already
        established a coherent run of printed markers, so even detached
        numbers delimit the items directly rather than being reassigned
        by the general headed-list column-splitting heuristic.

    """

    runs = _numbered_runs(text)
    if not runs:
        return []
    run = runs[0]
    limits = [marker.start() for marker in run[1:]] + [len(text)]
    result = []
    for marker, limit in zip(run, limits):
        lines = text[marker.end():limit].splitlines()
        # An inline first line was not a standalone repeated line in
        # the source: its printed number is part of the evidence.
        lines = _joined_numbers([
            _accents_joined(line) for index, line in enumerate(lines)
            if index == 0 or (
                repeats[" ".join(line.split())] < layout.running_line_repeats
            )
        ])
        content = _lines_joined([
            line for index, line in enumerate(lines) if line.strip()
            and (index == 0 or (
                not _PAGE_LINE.match(line) and not _FURNITURE.search(line)
            ))
        ])
        if content:
            result.append(f"{marker.group().strip()} {content}")
    return result


def _parse_entries(
    text: str, span: _ListSpan, layout: ReferenceLayout,
    accept_short: Callable[[str], bool] | None,
) -> list[ReferenceEntry]:
    """Split the selected bounded bibliography without selecting again.

    Parameters
    ----------
    text: str
        The representation used to discover span.
    span: _ListSpan
        The selected bibliography's bounds.
    layout: ReferenceLayout
        The caller's thresholds.
    accept_short: Callable[[str], bool] | None
        Optional rule for keeping short explicitly numbered entries.

    Returns
    -------
    list[ReferenceEntry]
        Copied entries, in their printed or inferred order.

    """

    end = min(span.stop, span.end + layout.max_characters)
    raw = text[span.end:end].strip()
    # Running heads and footers repeat across pages; count them in the
    # exact representation from which the selected list was read.
    repeats = Counter(
        " ".join(line.split()) for line in text.splitlines()
        if 0 < len(line.split()) <= layout.running_line_words
    )
    if span.untitled:
        lines = _inferred_lines(raw, repeats, layout)
    else:
        lines = [
            line for line in raw.splitlines()
            if repeats[" ".join(line.split())] < layout.running_line_repeats
        ]
        lines = _joined_numbers([_accents_joined(line) for line in lines])

    numbered = sum(bool(_ENTRY_START.match(line)) for line in lines)
    lone_numbers = any(_LONE_NUMBER.match(line) for line in lines)
    by_number = span.untitled or (
        numbered >= layout.numbered_entries_min and not lone_numbers
    )
    # Author-year lists need head-based splitting even when short. A
    # wrapped author line without its year also signals a possible head.
    # Keep the numeric threshold for numbered lists only.
    by_head = not numbered and not lone_numbers and any(
        _AUTHOR_YEAR_HEAD.match(line.strip())
        or _WRAPPED_AUTHOR_HEAD.match(line.strip())
        for line in lines
    )

    # The list in order: entries (printed number or None, lines) and the
    # numbers printed alone, which belong to entries without a number.
    sequence: list[tuple[int | None, list[str]] | int] = []
    complete = True
    last_printed: int | None = None
    for line in lines:
        if _ends_list(line):
            break

        if lone_number := _LONE_NUMBER.match(line):
            number = int(lone_number.group(1) or lone_number.group(2))
            sequence.append(number)
            if last_printed is None or (
                last_printed < number <= last_printed + _NUMBER_STEP_MAX
            ):
                last_printed = number
            continue

        if (
            not line.strip()
            or _PAGE_LINE.match(line)
            or _FURNITURE.search(line)
        ):
            continue

        match = _ENTRY_START.match(line)
        if match and last_printed is not None:
            number = int(match.group(1) or match.group(2))
            if number == 1 and last_printed >= layout.numbered_entries_min:
                break  # Numbering starts again: another list.
            if not last_printed < number <= last_printed + _NUMBER_STEP_MAX:
                match = None  # A number inside the entry.
        text = (match.group(3) if match else line).strip()
        entries = [item for item in sequence if isinstance(item, tuple)]
        if not entries or match or (
            not by_number and not by_head and complete
            and not _CONTINUATION.match(text)
        ) or (
            not by_number and (
                _AUTHOR_YEAR_HEAD.match(text)
                or (by_head and _WRAPPED_AUTHOR_HEAD.match(text))
            )
            and _ENTRY_HAS_YEAR.search(" ".join(entries[-1][1]))
        ):
            number = int(match.group(1) or match.group(2)) if match else None
            if number is not None:
                last_printed = number
            sequence.append((number, [text]))
        else:
            entries[-1][1].append(text)
        complete = bool(_ENTRY_END.search(text)) and not _BROKEN_URL.search(
            text
        )

    # Short fragments are dropped before lone numbers are paired, so they
    # cannot take a number.
    kept: list[tuple[int | None, str] | int] = []
    for item in sequence:
        if isinstance(item, int):
            kept.append(item)
            continue
        joined = re.sub(r"-\s+(?=[a-z])", "", _lines_joined(item[1]))
        joined = " ".join(joined.split())
        if (
            len(joined.split()) >= layout.entry_min_words
            or (
                item[0] is not None
                and accept_short is not None and accept_short(joined)
            )
        ):
            kept.append((item[0], joined))

    numbers: dict[int, int] = {}
    unnumbered: list[int] = []  # Entries waiting for a lone number.
    lone: list[int] = []  # Lone numbers waiting for an entry.
    for index, item in enumerate(kept):
        if isinstance(item, int):
            lone.append(item)
        elif item[0] is None:
            unnumbered.append(index)
        while unnumbered and lone:
            numbers[unnumbered.pop(0)] = lone.pop(0)

    cleaned: list[ReferenceEntry] = []
    previous = 0
    for index, item in enumerate(kept):
        if isinstance(item, int):
            continue
        number = item[0] if item[0] is not None else numbers.get(index)
        previous = number if number is not None else previous + 1
        cleaned.append(ReferenceEntry(previous, item[1], number is not None))

    printed = sum(entry.printed for entry in cleaned)
    if printed < _PRINTED_SHARE_MIN * len(cleaned):
        # A few stray numbers in an unnumbered list: number it in order.
        cleaned = [
            ReferenceEntry(position, entry.text, False)
            for position, entry in enumerate(cleaned, start=1)
        ]
    return cleaned


def _lines_joined(lines: Sequence[str]) -> str:
    """Return an entry's lines as one text.

    Parameters
    ----------
    lines: Sequence[str]
        The entry's lines, in order.

    Returns
    -------
    str
        The lines joined by spaces, except after a line that ends inside
        a URL or DOI ("https://doi." / "org/10.1101/...", "10.1038/" /
        "s41467-...", "j.neuron." / "2019.04.034"), which the next line
        continues without one.

    """

    text = ""
    for line in lines:
        if text and not _BROKEN_URL.search(text):
            text += " "
        text += line.strip()
    return text


def _accents_joined(line: str) -> str:
    """Return a line with accents printed apart joined to their letters.

    Parameters
    ----------
    line: str
        A line of extracted text.

    Returns
    -------
    str
        With "u¨ " written "ü", "ı´" written "í", "e´ " written "é"
        (``_SPACING_ACCENT``), in composed form.

    """

    def joined(match: re.Match[str]) -> str:
        """Return one letter with its accent.

        Parameters
        ----------
        match: re.Match[str]
            A letter, an accent printed apart, and spaces around it.

        Returns
        -------
        str
            The accented letter, composed.

        """

        letter = "i" if match.group(1) == "ı" else match.group(1)
        return unicodedata.normalize(
            "NFC", letter + _COMBINING[match.group(2)]
        )

    return _SPACING_ACCENT.sub(joined, line)


def _joined_numbers(lines: list[str]) -> list[str]:
    """Return lines with numbers broken off the line before joined to it.

    Parameters
    ----------
    lines: list[str]
        The reference list's lines.

    Returns
    -------
    list[str]
        A line of digits is appended to the line before when that one
        ends in an open page range ("p. 87–" / "90."), or, without a full
        stop, in a PMID too short to be whole ("PMID: 1772" / "8438") or
        inside a URL or DOI ("joss." / "02668"), so it is not taken for an
        entry number; numbers printed alone with a full stop ("6.") in a
        two-column list are kept.

    """

    joined: list[str] = []
    for line in lines:
        if joined and (
            (_DIGITS_LINE.match(line) and _OPEN_RANGE.search(joined[-1]))
            or (_BARE_DIGITS.match(line) and (
                _SHORT_PMID.search(joined[-1])
                or _BROKEN_URL.search(joined[-1])
            ))
        ):
            joined[-1] = joined[-1].rstrip() + line.strip()
        else:
            joined.append(line)
    return joined


def _source_text(
    passages: Sequence[Chunk], file: Path | bytes | None,
    *, cached_pdf: SourceFile | None = None,
) -> str:
    """Return the text a reference list is read from.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.
    file: pathlib.Path | bytes | None
        The paper on disk, or None.
    cached_pdf: SourceFile | None, optional
        Accepted indexed representation with physical page metadata.
        Defaults to None.

    Returns
    -------
    str
        Corresponding column-ordered native or cached OCR text when
        indexed list identity and physical page content agree; otherwise
        the indexed text. Unindexed pages never supplement citing text.

    """

    parts, furniture = _reference_parts(passages)
    joined = "\n".join(kept for _, kept in parts)
    if passages and not joined.strip():
        return joined
    text = pdf_text(file) if file is not None else ""
    native = text.split("\f")
    # Recover layout only on pages actually represented by the index.
    indexed: dict[int, list[Chunk]] = {}
    for chunk in passages:
        page = chunk.pdf_extraction
        if page is not None:
            indexed.setdefault(page.page, []).append(chunk)
    cached = cached_pdf.text.split("\f") if cached_pdf else []
    if indexed:
        pages = []
        for number, chunks in sorted(indexed.items()):
            page_text = joined_text(chunks)
            record = chunks[0].pdf_extraction
            if (record is not None and record.method == "native"
                    and text and number <= len(native)):
                preferred = native[number - 1]
            elif record is not None and number <= len(cached):
                preferred = cached[number - 1]
            else:
                preferred = page_text
            # The physical page number is not sufficient when the
            # cached or alternate extraction contains different text.
            if record is not None and record.method == "native":
                matches = _layout_lines(preferred) == _layout_lines(
                    page_text
                )
            else:
                # The accepted OCR order is part of the indexed text.
                matches = " ".join(preferred.split()) == " ".join(
                    page_text.split()
                )
            page = preferred if matches else page_text
            pages.append(_mask_page_lines(
                page, furniture.get(number, set()),
            ))
        return _with_list("\n\f\n".join(pages), joined, joined)
    if cached_pdf is not None and cached_pdf.pdf_pages:
        if passages:
            # Indexed page identities are absent; do not reconstruct an
            # OCR/native mixture by guessing their physical alignment.
            return joined
        pages = cached
        if text and len(native) == len(pages):
            pages = [
                native[index] if record.method == "native" else page
                for index, (page, record) in enumerate(
                    zip(pages, cached_pdf.pdf_pages)
                )
            ]
        return _with_list("\n\f\n".join(pages),
                          cached_pdf.text.replace("\f", "\n"), joined)
    return _with_list(text, joined, joined)


def _layout_lines(text: str) -> Counter[str]:
    """Describe the exact non-furniture lines of a layout, ignoring order.

    Parameters
    ----------
    text: str
        A page or reference list from an extraction.

    Returns
    -------
    collections.Counter[str]
        Normalized lines with multiplicity; blank lines and known page
        furniture are excluded. This comparison permits column reorder,
        but not replacement of bibliographic words or entry numbers.

    """

    return Counter(
        " ".join(unicodedata.normalize("NFKC", line).split())
        for line in text.splitlines()
        if line.strip() and not _PAGE_LINE.match(line)
        and not _FURNITURE.search(line)
    )


def _list_identity(text: str, span: _ListSpan) -> tuple:
    """Identify a bibliography by heading and full bibliographic content.

    Parameters
    ----------
    text: str
        The representation containing the list.
    span: _ListSpan
        Its exact bounds.

    Returns
    -------
    tuple
        Heading and normalized bibliography. Inferred lists require
        the same ordered content, not merely the same list count.
        Explicitly headed lists permit column reordering of the same
        lines. Multiplicity is preserved.

    """

    body = text[span.end:span.stop]
    if span.untitled:
        content = " ".join(unicodedata.normalize("NFKC", body).split())
    else:
        content = tuple(sorted(_layout_lines(body).items()))
    return span.heading.casefold(), span.untitled, content


def _with_list(preferred: str, fallback: str, indexed: str) -> str:
    """Choose a list representation that corresponds to the indexed text.

    Parameters
    ----------
    preferred: str
        Column-ordered or merged PDF text.
    fallback: str
        Other extraction, such as cached text.
    indexed: str
        The passages' joined text, which supplies the citing bounds.

    Returns
    -------
    str
        First alternate representation with the same identifiable lists
        in the same order, otherwise the indexed text itself. A direct
        file-only read may still extract a printed heading without
        indexed citing text; an untitled list requires indexed evidence.

    """

    if not indexed:
        return next((text for text in (preferred, fallback)
                     if _REFERENCES_HEADING.search(text)), "")
    spans = _list_spans(indexed)
    if not spans:
        return indexed
    identities = [_list_identity(indexed, span) for span in spans]
    # Identical lists cannot establish unique correspondence by content.
    # The indexed representation needs no cross-extraction identity.
    if len(set(identities)) == len(identities):
        for text in (preferred, fallback):
            if text == indexed:
                return text
            if [_list_identity(text, span)
                    for span in _list_spans(text)] == identities:
                return text
    return indexed


def joined_text(passages: Sequence[Chunk]) -> str:
    """Return the passages' text with overlapping lines included once.

    Indexed passages of the same page overlap by whole lines; joining them
    as they are repeats those lines.

    Parameters
    ----------
    passages: Sequence[Chunk]
        Passages in file and line order.

    Returns
    -------
    str
        The passages joined by newlines. When a passage starts on a line
        the previous passage of the same file and section already covers,
        and its first lines repeat the end of that passage exactly, those
        lines are left out.

    """

    return "\n".join(kept for _, kept in _joined_parts(passages))


def _joined_parts(passages: Sequence[Chunk]) -> list[tuple[int, str]]:
    """Return each passage's text as ``joined_text`` keeps it.

    Parameters
    ----------
    passages: Sequence[Chunk]
        Passages in file and line order.

    Returns
    -------
    list[tuple[int, str]]
        For each passage, the length of its head left out (the lines the
        previous passage already covers) and the text kept after it.

    """

    parts: list[tuple[int, str]] = []
    previous: Chunk | None = None
    for chunk in passages:
        text, dropped = chunk.text, 0
        if (
            previous is not None
            and chunk.path == previous.path
            and chunk.section == previous.section
            and chunk.pdf_extraction == previous.pdf_extraction
            and chunk.start_line <= previous.end_line
        ):
            shared = previous.end_line - chunk.start_line + 1
            lines = text.splitlines(keepends=True)
            if previous.text.splitlines()[-shared:] == [
                line.rstrip("\r\n") for line in lines[:shared]
            ]:
                dropped = len("".join(lines[:shared]))
                text = text[dropped:]
        parts.append((dropped, text))
        previous = chunk
    return parts


def _reference_parts(
    passages: Sequence[Chunk],
) -> tuple[list[tuple[int, str]], dict[int, set[str]]]:
    """Mask corroborated article-page furniture without changing offsets.

    Parameters
    ----------
    passages: Sequence[Chunk]
        Indexed passages of one paper, in document order.

    Returns
    -------
    tuple[list[tuple[int, str]], dict[int, set[str]]]
        Overlap-free parts with the same offsets as the original parts,
        and the exact masked lines by physical page. A standalone
        article-number footer qualifies only on at least two indexed
        pages whose suffixes match their physical page numbers.
        A repeated first line containing that same article number is
        also page furniture. Other numeric strings remain untouched.

    """

    parts = _joined_parts(passages)
    pages: dict[int, list[str]] = {}
    if not passages or any(
        c.path != passages[0].path or c.pdf_extraction is None
        for c in passages
    ):
        return parts, {}
    previous = None
    for chunk, (_, kept) in zip(passages, parts):
        record = chunk.pdf_extraction
        if previous is None or record.page != previous.pdf_extraction.page:
            if (chunk.start_line != 1 or record.page in pages
                    or (previous is not None
                        and record.page < previous.pdf_extraction.page)):
                return parts, {}
        elif (record != previous.pdf_extraction
              or chunk.start_line > previous.end_line + 1):
            # A fragment or inconsistent page is not proof of its edges.
            return parts, {}
        pages.setdefault(record.page, []).append(kept)
        previous = chunk

    # A unique line at the physical page edge, not any occurrence of
    # the number in a reference, is evidence of a printed footer.
    candidates: dict[int, tuple[str, str, str]] = {}
    for number, fragments in pages.items():
        lines = [line.strip() for line in "\n".join(fragments).splitlines()
                 if line.strip()]
        if not lines:
            continue
        footer = _ARTICLE_PAGE.fullmatch(lines[-1])
        if (footer and int(footer[2]) == number
                and lines.count(lines[-1]) == 1):
            candidates[number] = (footer[1], lines[-1], lines[0])
    prefixes = Counter(prefix for prefix, _, _ in candidates.values())
    heads = Counter(
        (prefix, head) for prefix, _, head in candidates.values()
        if re.search(rf"\b{prefix}\b", head)
    )
    furniture: dict[int, set[str]] = {}
    for number, (prefix, footer, head) in candidates.items():
        if prefixes[prefix] < 2:
            continue
        lines = {footer}
        if (heads[prefix, head] >= 2
                and sum(line.strip() == head for line in
                        "\n".join(pages[number]).splitlines()) == 1):
            lines.add(head)
        furniture[number] = lines

    return [
        (dropped, _mask_page_lines(
            kept, furniture.get(chunk.pdf_extraction.page, set()),
        ))
        for chunk, (dropped, kept) in zip(passages, parts)
    ], furniture


def _mask_page_lines(text: str, furniture: set[str]) -> str:
    """Blank exact corroborated furniture lines, retaining coordinates.

    Parameters
    ----------
    text: str
        Indexed page fragment or a corresponding PDF page extraction.
    furniture: set[str]
        Standalone lines identified on this physical indexed page.

    Returns
    -------
    str
        Text with only the identified lines blanked. Character offsets,
        line breaks and all other original words remain unchanged.

    """

    if not furniture:
        return text
    lines = []
    for line in text.splitlines(keepends=True):
        if line.strip() in furniture:
            length = len(line.rstrip("\r\n\f"))
            line = " " * length + line[length:]
        lines.append(line)
    return "".join(lines)


def pdf_text(file: Path | bytes) -> str:
    """Return a PDF's text with each page read in column order.

    ``pdfminer.six`` orders text boxes in a way that can interleave the
    two columns of a page (reference 1-4, then 23-28, then 5 ...). Here
    each page's text lines are read top to bottom: on a two-column page
    (at least ``_RIGHT_COLUMN_SHARE`` of its lines start in the right
    half), first the left column (lines starting in the left half,
    including full-width ones), then the right column; other pages keep
    ``pdfminer.six``'s order.

    Parameters
    ----------
    file: pathlib.Path | bytes
        A file on disk or verified PDF bytes.

    Returns
    -------
    str
        Pages separated by form feeds, lines by newlines; empty for files
        that are not PDFs and PDFs ``pdfminer.six`` cannot read.

    """

    if isinstance(file, bytes):
        return _pdf_text(file, 0, len(file))
    if file.suffix.lower() != ".pdf" or not file.is_file():
        return ""

    status = file.stat()
    return _pdf_text(str(file), status.st_mtime_ns, status.st_size)


@lru_cache(maxsize=8)
def _pdf_text(file: str | bytes, modified: int, size: int) -> str:
    """Return a PDF's column-ordered text, cached per file version.

    Parameters
    ----------
    file: str | bytes
        The PDF on disk or its verified content.
    modified: int
        Its modification time in nanoseconds, so an edited file is read
        again.
    size: int
        Its size in bytes, for the same reason.

    Returns
    -------
    str
        As ``pdf_text``.

    """

    del modified, size  # Part of the cache key only.
    try:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LAParams, LTTextContainer, LTTextLine

        pages = list(extract_pages(
            BytesIO(file) if isinstance(file, bytes) else file,
            laparams=LAParams(),
        ))
    except Exception:  # Unreadable PDF: the caller uses the passages.
        return ""

    texts: list[str] = []
    for page in pages:
        lines = [
            line
            for box in page
            if isinstance(box, LTTextContainer)
            for line in box
            if isinstance(line, LTTextLine)
        ]
        middle = page.width / 2
        right = sum(line.x0 >= middle for line in lines)
        if lines and right >= _RIGHT_COLUMN_SHARE * len(lines):
            lines.sort(key=lambda line: (line.x0 >= middle, -line.y1))
        texts.append(
            "\n".join(line.get_text().rstrip("\r\n") for line in lines)
        )

    return "\f".join(texts)
