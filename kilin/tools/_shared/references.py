"""Find a paper's reference list and split it into entries, as printed.

Several registered tools need a paper's own reference entries: the report
tool copies some into a briefing, and a citation checker matches them
against other files. This private implementation keeps the layout rules
in one place, so tools do not import one another to reuse them.

The rules are deterministic and model-free. They read the text after the
paper's last "References" heading and split it at entry numbers, or (for
two-column PDFs, which print the numbers apart from the entries) at the
ends of entries; numbers printed alone are given back to their entries.
Indexed passages overlap, so their shared lines are read once. Extracted
PDF text can interleave the two columns of a reference list, so when the
caller passes the PDF, its pages are read again in column order. Every
entry is the paper's own text; an unusual layout can still split or join
entries wrongly. A paper whose list has no heading at all (Physical Review
Letters prints it right after the acknowledgments) has it found by its
shape instead: a run of entries numbered 1, 2, 3, ... at line starts that
read like references. Papers with a heading are read as before, and a run
that starts again at 1 is another list, never part of the one before.
Such a list is read only where the indexed passages show it too, so the
text that cites a list never includes the list itself.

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

    Return one of the paper's reference lists, found by its heading.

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
# A numbered reference entry: "12. Smith, J. ...", "[12] Smith ...".
_ENTRY_START: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:\[(\d{1,3})\]|(\d{1,3})[.)])\s+(\S.*)$"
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
    r"^\s*(?:\[(\d{1,3})\]|(\d{1,3})\.)\s*$"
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
    r"^\s*(?:https?://|doi\b|pmid\b|pmcid\b)", re.I
)
# Page numbers between entries ("12", "Page 12") are skipped.
_PAGE_LINE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:page\s*)?\d{1,4}\s*$", flags=re.I
)
# A paper without a reference heading: an entry number at a line start
# ("[12] D. J. Evans, ...", "12. Evans DJ, ...", or "[12]" printed alone;
# a page of extracted PDF text can start after a form feed). In-text
# citations at a line start ("[35,38] and its saturation") form no run.
_UNTITLED_ENTRY: Final[re.Pattern[str]] = re.compile(
    r"(?:^|(?<=\f))[ \t]*(?:\[(\d{1,3})\]|(\d{1,3})\.)"
    r"(?=[ \t]+\S|[ \t]*$)",
    re.M,
)
# The name such a list is given; with several, each is numbered.
_UNTITLED_HEADING: Final[str] = "References (no heading)"
# How many entries numbered 1, 2, 3 ... in order make a list, and which
# share of them must read like references: at most
# ``_UNTITLED_ENTRY_CHARACTERS`` long (a section or a paragraph is longer),
# with a line that ends like an entry (``_ENTRY_END``) or a mark of a
# reference: a year in parentheses, an arXiv or DOI identifier.
_UNTITLED_ENTRIES_MIN: Final[int] = 5
_UNTITLED_REFERENCE_SHARE: Final[float] = 0.6
_UNTITLED_ENTRY_CHARACTERS: Final[int] = 600
_REFERENCE_MARK: Final[re.Pattern[str]] = re.compile(
    r"\((?:19|20)\d\d[a-z]?\)|\barXiv:|\bdoi\b|doi\.org/", re.I
)
# More untitled runs than this are not a paper's reference lists (a main
# and a supplementary one), but numbered text of another kind.
_UNTITLED_LISTS_MAX: Final[int] = 3


@dataclass(frozen=True, slots=True)
class _ListStart:
    """Where a reference list starts in a text.

    Attributes
    ----------
    start: int
        Offset of its heading, or of its first entry without one.
    end: int
        Offset where its entries start: after the heading, or ``start``.
    heading: str
        The heading as printed, or a name based on ``_UNTITLED_HEADING``.
    untitled: bool
        Whether the list is printed without a heading.
    stop: tuple[int, int] | None
        For an untitled list found in passages, the passage and offset
        where its entries end (``_untitled_stop``); None otherwise, or
        when that end is unclear.

    """

    start: int
    end: int
    heading: str
    untitled: bool = False
    stop: tuple[int, int] | None = None


def _untitled_name(number: int, count: int) -> str:
    """Return the name of a list printed without a heading.

    Parameters
    ----------
    number: int
        The list's position among the untitled lists, from 1.
    count: int
        How many untitled lists the paper has.

    Returns
    -------
    str
        ``_UNTITLED_HEADING`` for a single list; with several, numbered
        ("References (no heading, list 2)"), so they can be told apart.

    """

    if count == 1:
        return _UNTITLED_HEADING
    return f"{_UNTITLED_HEADING[:-1]}, list {number})"


def _list_starts(text: str) -> list[_ListStart]:
    """Return where the reference lists of a text start.

    Parameters
    ----------
    text: str
        A paper's text.

    Returns
    -------
    list[_ListStart]
        Every reference heading, in order. Only when the text has none,
        the untitled numbered lists (``_untitled_runs``).

    """

    headings = [
        _ListStart(
            match.start(), match.end(),
            " ".join(match.group(0).split()).strip("#: "),
        )
        for match in _REFERENCES_HEADING.finditer(text)
    ]
    if headings:
        return headings
    runs = _untitled_runs(text)
    return [
        _ListStart(first, first, _untitled_name(number, len(runs)), True)
        for number, (first, _) in enumerate(runs, start=1)
    ]


def _untitled_runs(text: str) -> list[tuple[int, int]]:
    """Find reference lists printed without a heading.

    Parameters
    ----------
    text: str
        A paper's text, which has no reference heading.

    Returns
    -------
    list[tuple[int, int]]
        The offsets of the first and the last entry of each run of at
        least ``_UNTITLED_ENTRIES_MIN`` entries numbered from 1 at line
        starts, each number following the one before (at most
        ``_NUMBER_STEP_MAX`` ahead), of which at least
        ``_UNTITLED_REFERENCE_SHARE`` read like references
        (``_reads_like_entry``). A number 1 starts a new run, so a
        supplementary list numbered from 1 again is a separate list. Empty
        when more than ``_UNTITLED_LISTS_MAX`` runs qualify.

    """

    runs: list[list[int]] = []
    last: list[int] = []
    for match in _UNTITLED_ENTRY.finditer(text):
        number = int(match.group(1) or match.group(2))
        if number == 1:
            runs.append([match.start()])
            last.append(1)
        elif runs and last[-1] < number <= last[-1] + _NUMBER_STEP_MAX:
            runs[-1].append(match.start())
            last[-1] = number
    found = []
    for offsets in runs:
        if len(offsets) < _UNTITLED_ENTRIES_MIN:
            continue
        ends = offsets[1:] + [_entry_stop(text, offsets[-1])]
        like = sum(
            _reads_like_entry(text[begin:end])
            for begin, end in zip(offsets, ends)
        )
        if like >= _UNTITLED_REFERENCE_SHARE * len(offsets):
            found.append((offsets[0], offsets[-1]))
    return found if len(found) <= _UNTITLED_LISTS_MAX else []


def _reads_like_entry(text: str) -> bool:
    """Return whether a numbered item reads like a reference entry.

    Parameters
    ----------
    text: str
        The item, from its number to the next item's.

    Returns
    -------
    bool
        True when it is at most ``_UNTITLED_ENTRY_CHARACTERS`` long and
        has a mark of a reference (``_REFERENCE_MARK``: "(1993)", an arXiv
        or DOI identifier) or a line that ends like an entry
        (``_ENTRY_END``: a year, pages, a DOI). Numbered sections and
        paragraphs are longer; numbered steps and dated events
        ("1. 2012: networks win ImageNet.") have neither.

    """

    return len(text) <= _UNTITLED_ENTRY_CHARACTERS and bool(
        _REFERENCE_MARK.search(text)
        or any(_ENTRY_END.search(line.strip()) for line in text.splitlines())
    )


def _entry_stop(text: str, offset: int) -> int:
    """Return where the entry starting at an offset ends.

    Parameters
    ----------
    text: str
        A paper's text.
    offset: int
        The start of a numbered entry.

    Returns
    -------
    int
        The offset after its first line that ends like an entry
        (``_ENTRY_END``), or of the first blank line after its first
        line; at most one line past ``_UNTITLED_ENTRY_CHARACTERS``
        characters from ``offset``.

    """

    position = offset
    for number, line in enumerate(text[offset:].splitlines(keepends=True)):
        if number and not line.strip():
            break
        position += len(line)
        if (
            _ENTRY_END.search(line.strip())
            or position - offset > _UNTITLED_ENTRY_CHARACTERS
        ):
            break
    return position


def _untitled_stop(text: str, offset: int) -> int | None:
    """Find where a reference list printed without a heading ends.

    Parameters
    ----------
    text: str
        A paper's text, with no line repeated (``joined_text``).
    offset: int
        The start of the list's last entry found by ``_untitled_runs``.

    Returns
    -------
    int | None
        The offset of the first line after an entry that ends like a
        reference (``_ENTRY_END``) and is not the next entry (numbered at
        most ``_NUMBER_STEP_MAX`` ahead); a list numbered from 1 again
        also ends the list. None when no such line follows.

    """

    last, ended = 0, False
    position = offset
    for line in text[offset:].splitlines(keepends=True):
        stripped = line.strip()
        entry = _UNTITLED_ENTRY.match(line)
        if entry:
            value = int(entry.group(1) or entry.group(2))
            if value == 1 and last:
                return position
            if not last or last < value <= last + _NUMBER_STEP_MAX:
                last = value
                ended = bool(_ENTRY_END.search(stripped))
                position += len(line)
                continue
        if stripped:
            if ended:
                return position
            ended = bool(_ENTRY_END.search(stripped))
        position += len(line)
    return None


def _passage_starts(
    passages: Sequence[Chunk],
) -> list[tuple[int, _ListStart]]:
    """Return where reference lists start in a paper's passages.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.

    Returns
    -------
    list[tuple[int, _ListStart]]
        For each list, its passage and its start in that passage's text:
        the reference headings; only when there is none, the untitled
        lists of the joined text (``_untitled_runs``), mapped back to the
        passage and offset that print them, each with its ``stop``.

    """

    found = [
        (index, _ListStart(
            match.start(), match.end(),
            " ".join(match.group(0).split()).strip("#: "),
        ))
        for index, passage in enumerate(passages)
        for match in _REFERENCES_HEADING.finditer(passage.text)
    ]
    if found or not passages:
        return found
    parts = _joined_parts(passages)
    text = "\n".join(kept for _, kept in parts)
    runs = _untitled_runs(text)
    for number, (first, last) in enumerate(runs, start=1):
        index, offset = _passage_offset(parts, first)
        stop = _untitled_stop(text, last)
        found.append((index, _ListStart(
            offset, offset, _untitled_name(number, len(runs)), True,
            None if stop is None else _passage_offset(parts, stop),
        )))
    return found


def _passage_offset(
    parts: Sequence[tuple[int, str]], offset: int
) -> tuple[int, int]:
    """Map an offset in the joined passages to its passage.

    Parameters
    ----------
    parts: Sequence[tuple[int, str]]
        Each passage's dropped head length and kept text
        (``_joined_parts``).
    offset: int
        An offset in their joined text.

    Returns
    -------
    tuple[int, int]
        The passage's index and the offset in its own text.

    """

    position = 0
    for index, (dropped, kept) in enumerate(parts):
        if offset <= position + len(kept):
            return index, dropped + offset - position
        position += len(kept) + 1
    dropped, kept = parts[-1]
    return len(parts) - 1, dropped + len(kept)


@dataclass(frozen=True, slots=True)
class ReferenceLayout:
    """The caller's thresholds for finding and splitting entries.

    Each tool builds one from its own validated ``defaults.json``; this
    module has no defaults of its own.

    Attributes
    ----------
    max_characters: int
        Most characters read after the references heading; longer lists
        are cut.
    numbered_entries_min: int
        Fewest numbered lines ("12. ...", "[12] ...") for entries to be
        split at their numbers.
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
    """One reference list of a paper, as found by its heading.

    Attributes
    ----------
    index: int
        Its position among the paper's lists, from zero.
    heading: str
        The heading as printed ("References", "Supplementary References").
    entries: tuple[ReferenceEntry, ...]
        Its entries (``numbered_reference_entries``).

    """

    index: int
    heading: str
    entries: tuple[ReferenceEntry, ...]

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
        it has no heading (``_passage_starts``); the passage holding it
        is cut just before it. For a later list, only the text after the
        end of the list before it (a supplement citing its own list).
        Every passage when there is no list. Text after the list (figure
        legends printed at the end, for example) is not included.

    """

    headings = _passage_starts(passages)
    if not headings:
        return tuple(passages)
    try:
        index, match = headings[which]
    except IndexError:
        index, match = headings[-1]
    position = headings.index((index, match))

    body = _cut_before(passages, index, match.start)
    if position == 0:
        return body

    # A later list's citing text starts where the list before it ends.
    previous_index, previous = headings[position - 1]
    if previous.untitled:
        # Nothing marks where an untitled list ends but its own entries;
        # without a clear end, cite nothing rather than the list before.
        stop = previous.stop
        if stop is None:
            return ()
    else:
        stop = _list_end(passages, previous_index, previous.end)
    if stop is None:
        return body[previous_index:] if previous_index < len(body) else ()
    stop_index, offset = stop
    kept = list(body[stop_index:])
    if kept:
        first = kept[0]
        head = first.text[:offset]
        kept[0] = replace(
            first,
            text=first.text[offset:],
            start_line=first.start_line + head.count("\n"),
        )
    return tuple(passage for passage in kept if passage.text.strip())


def _cut_before(
    passages: Sequence[Chunk], index: int, offset: int
) -> tuple[Chunk, ...]:
    """Return the passages up to a position, the last one cut there.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.
    index: int
        The passage holding the position.
    offset: int
        Where to cut in its text.

    Returns
    -------
    tuple[Chunk, ...]
        The passages before ``index``, and the start of passage ``index``
        when it has text before ``offset``.

    """

    kept = passages[index].text[:offset]
    body = tuple(passages[:index])
    if kept.strip():
        body += (
            replace(
                passages[index],
                text=kept,
                end_line=passages[index].start_line + kept.count("\n"),
            ),
        )
    return body


def _list_end(
    passages: Sequence[Chunk], index: int, offset: int
) -> tuple[int, int] | None:
    """Find where a reference list that starts at a position ends.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.
    index: int
        The passage holding the list's heading.
    offset: int
        The end of the heading in its text.

    Returns
    -------
    tuple[int, int] | None
        The passage and offset of the first line that ends the list
        (``_ends_list``); None when no line does.

    """

    for number in range(index, len(passages)):
        text = passages[number].text
        start = offset if number == index else 0
        position = start
        for line in text[start:].splitlines(keepends=True):
            if _ends_list(line):
                return number, position
            position += len(line)
    return None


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
    """Return one of the paper's reference lists, found by its heading.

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
        (``_list_starts``), up to the next list and
        ``layout.max_characters`` at most; empty when there is none. Lines
        that overlapping passages repeat are included once. The passages
        are used when the PDF cannot be read or has no list.

    """

    text = _source_text(passages, file, cached_pdf=cached_pdf)
    headings = _list_starts(text)
    if not headings:
        return ""
    try:
        heading = headings[which]
    except IndexError:
        heading = headings[-1]
    position = headings.index(heading)

    start = heading.end
    stop = (
        headings[position + 1].start
        if position + 1 < len(headings) else len(text)
    )
    stop = min(stop, start + layout.max_characters)
    return text[start:stop].strip()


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
        In the paper's order; lists without entries (a heading in a table
        of contents, for example) are left out, but ``index`` still counts
        them, so it can be passed as ``which``.

    """

    text = _source_text(passages, file, cached_pdf=cached_pdf)
    found: list[ReferenceList] = []
    for index, heading in enumerate(_list_starts(text)):
        entries = numbered_reference_entries(
            passages, layout, file, accept_short=accept_short, which=index,
            cached_pdf=cached_pdf,
        )
        if entries:
            found.append(
                ReferenceList(index, heading.heading, tuple(entries))
            )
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
        lines joined (and words hyphenated across lines rejoined). When at
        least ``layout.numbered_entries_min`` lines start with a number
        ("12. ...", "[12] ...") and no number stands alone, a new entry
        starts at each number; otherwise (as two-column PDFs print them)
        also after a line that ends an entry (a year, volume and pages, a
        PMID, or a DOI), unless the next line is a DOI or PMID (a URL or
        DOI broken over lines is joined without a space), and at a
        line that starts like an author-year entry ("Smith, J. A., ...
        (2020)", "Smith JA, Lee B, ...", "Hunter JD. 2007.") once the entry
        before has its year. In an unnumbered author-year list, a single
        recognizable entry head is enough to keep following title lines
        with that entry; ``numbered_entries_min`` applies only to numbered
        lists. Numbers broken off a PMID, DOI or page range are joined
        back, and accents
        printed apart from their letters ("Fu¨ rth") are joined. A number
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
        counts as printed. Empty when the paper has no reference list.

    """

    lines = reference_list(
        passages, layout, file, which, cached_pdf=cached_pdf,
    ).splitlines()

    # Running heads and footers repeat across pages; drop them first. They
    # are counted in the text the list was read from.
    repeats = Counter(
        " ".join(line.split())
        for line in _source_text(
            passages, file, cached_pdf=cached_pdf,
        ).splitlines()
        if 0 < len(line.split()) <= layout.running_line_words
    )
    lines = [
        line for line in lines
        if repeats[" ".join(line.split())] < layout.running_line_repeats
    ]
    lines = _joined_numbers([_accents_joined(line) for line in lines])

    numbered = sum(bool(_ENTRY_START.match(line)) for line in lines)
    lone_numbers = any(_LONE_NUMBER.match(line) for line in lines)
    by_number = numbered >= layout.numbered_entries_min and not lone_numbers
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
        Column-ordered text for native pages and cached text for OCR or
        empty pages. Without page metadata, keep the ordinary PDF layout
        extraction and indexed passage fallback.

    """

    text = pdf_text(file) if file is not None else ""
    native = text.split("\f")
    if cached_pdf is not None and cached_pdf.pdf_pages:
        pages = cached_pdf.text.split("\f")
        if text and len(native) == len(pages):
            pages = [
                native[index] if record.method == "native" else page
                for index, (page, record) in enumerate(
                    zip(pages, cached_pdf.pdf_pages)
                )
            ]
        merged = "\n\f\n".join(pages)
        return _with_list(
            merged, cached_pdf.text.replace("\f", "\n"),
            joined_text(passages),
        )
    # Some callers only have indexed chunks. Do not recover native text
    # for omitted pages when the document has explicit page provenance.
    indexed: dict[int, list[Chunk]] = {}
    for chunk in passages:
        page = chunk.pdf_extraction
        if page is not None:
            indexed.setdefault(page.page, []).append(chunk)
    if indexed:
        pages = []
        for number, chunks in sorted(indexed.items()):
            record = chunks[0].pdf_extraction
            pages.append(native[number - 1] if (
                text and number <= len(native) and record is not None
                and record.method == "native"
            ) else joined_text(chunks))
        merged = "\n\f\n".join(pages)
        joined = joined_text(passages)
        return _with_list(merged, joined, joined)
    joined = joined_text(passages)
    return _with_list(text, joined, joined)


def _with_list(preferred: str, fallback: str, indexed: str) -> str:
    """Choose the text a paper's reference lists are read from.

    Parameters
    ----------
    preferred: str
        The text to read when it has a list (column-ordered PDF text).
    fallback: str
        The other text (cached or indexed text), and the default.
    indexed: str
        The passages' joined text, which ``reference_body`` cuts.

    Returns
    -------
    str
        The first text with a reference heading. When neither has one, the
        first with as many untitled lists (``_untitled_runs``) as
        ``indexed``, so the lists read are the lists ``reference_body``
        cuts out of the citing text; otherwise ``fallback``. A heading in
        either text always wins, so a paper with a heading is read as
        before.

    """

    for text in (preferred, fallback):
        if _REFERENCES_HEADING.search(text):
            return text
    count = len(_untitled_runs(indexed))
    if count:
        for text in (preferred, fallback):
            if len(_untitled_runs(text)) == count:
                return text
    return fallback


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
