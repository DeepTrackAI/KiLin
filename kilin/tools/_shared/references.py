"""Find a paper's reference list and split it into entries, as printed.

Several registered tools need a paper's own reference entries: the report
tool copies some into a briefing, and a citation checker matches them
against other files. This private implementation keeps the layout rules
in one place, so tools do not import one another to reuse them.

The rules are deterministic and model-free. They identify bounded
reference lists and split them at entry numbers, in the forms that
journals print, or (for two-column PDFs, which print the numbers apart
from the entries) at the ends of entries; numbers printed alone are
given back to their entries. A list without numbers is split where
authors begin, in any usual style. Indexed passages overlap, so their
shared lines are read once. Extracted PDF text can interleave the two or
three columns of a reference list, so when the caller passes the PDF, its
pages are read again in column order, and the text in which more
references are read well counts. Every entry is the paper's own text; an
unusual layout can still split or join entries wrongly. A paper whose
list has no heading at all (Physical Review Letters prints it right
after the acknowledgments) has it found by its shape instead: a run of
entries numbered 1, 2, 3, ... at line starts that read like references
(not merely contain dates). Numbering may use brackets, a full stop or a
closing parenthesis, and in a text without any of these the other forms
of numbers. Compact interior notes can be bounded by successive numbers
but do not provide evidence by themselves. Explicit headings take
precedence over a run in their own list. Other text can divide a list
whose numbers go on behind it, such as the methods of a paper; then both
parts are one list, and this text cites it. So can the text behind the
last list. Index-derived list bounds isolate the corresponding citing
passages. Alternate PDF representations must contain the same identifiable
lists, or the same lines on each page; then these tell the citing passages
from the list. Recorded native or OCR page provenance restricts the allowed
replacement text. Uncertain unheaded runs are not inferred; when a
plausible earlier bibliography cannot be bounded, the later citing text is
withheld rather than guessed.

The numeric thresholds are not owned here: each caller passes a
``ReferenceLayout`` built from its own validated ``defaults.json``.

Key Features
------------

- **Nothing invented**

    Entries are copied from the paper, with lines joined, words hyphenated
    across lines rejoined, and the names for a dash that stands for the
    authors of the entry before.

- **Layout-aware splitting**

    Numbered lists split at their numbers, and lists with labels
    ("[LDS+02]") at these. Lists without numbers split at their authors,
    also when those go on in the next lines; the style and the order of the
    whole list tell them from names in a title. Other lists split after a
    line that ends an entry. In files without pages, such as Word files,
    most paragraphs are an entry; those that do not look like one are
    returned apart from them, and so is a note below the heading. Marks in
    front of entries ("*Smith, J.") are dropped.

- **Page furniture removed**

    Page numbers, lone entry numbers, and running heads and footers are
    dropped.

Module Structure
----------------

- ``ReferenceLayout``

    The caller's thresholds for finding and splitting entries.

- ``ReferenceEntry``

    One entry, with its printed (or inferred) reference number.

- ``ReferenceList`` and ``reference_lists``

    Every reference list of a paper (a main and a supplementary one),
    with its heading, its entries and the passages that cite it.

- ``reference_lines``

    Where the lists stand in a text, without reading their entries.

- ``reference_entries`` and ``numbered_reference_entries``

    Split the paper's reference list into entries, as printed, with or
    without their reference numbers.

- ``has_date``

    Whether a text has the year of a work, or says where it is.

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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import accumulate, chain, product, takewhile
from pathlib import Path
import re
from typing import Final
import unicodedata

from kilin.chunking import Chunk
from kilin.languages import DOCUMENTS, MESSAGES, counted
from kilin.sources._extraction import _readable_signs
from kilin.sources.pdf_marks import authors_text
from kilin.sources.sources import SourceFile
from kilin.tools._shared.author_year import (
    EntryHead,
    only_head,
    read_head,
    SAME_AUTHORS,
    usual_form,
    with_authors,
)

__all__ = [
    "LABEL",
    "ReferenceEntry",
    "ReferenceLayout",
    "ReferenceList",
    "has_date",
    "joined_text",
    "numbered_reference_entries",
    "pdf_text",
    "reference_entries",
    "reference_lines",
    "reference_lists",
]

_PAPERS: Final = DOCUMENTS.papers
_LISTS: Final = MESSAGES.reports

# What begins a list. The second one counts where the first is not found.
_HEADINGS: Final[tuple[re.Pattern[str], ...]] = (
    _PAPERS.REFERENCES_HEADING, _PAPERS.LITERATURE_HEADING)
# What ends a list: a heading alone on a line, or with a text behind it
# ("Acknowledgements This work ...", "Appendix A"), or the note of a publisher.
# Some journals print headings as "S U P P O R T I N G I N F O R M AT I O N".
_ENDS: Final[tuple[re.Pattern[str], ...]] = (
    _PAPERS.CAPTION_AFTER_REFERENCES, _PAPERS.REFERENCES_HEADING, *(
        re.compile(r"\s*#*\s*(?-i:(?=[A-Z]))(?:" + "|".join(
            r"\s+".join(" ?".join(word) for word in heading.split())
            for heading in headings) + behind, re.I)
        for headings, behind in (
            (_PAPERS.AFTER_REFERENCES,
             r")\s*(?::|$|(?-i:\s+[A-Z\d](?:[a-z]|\b)))"),
            (_PAPERS.NOTES_AFTER_REFERENCES, r")(?!-)"),
            (_PAPERS.PARTS_AFTER_REFERENCES, r")\s*:?\s*$"),
        )
    )
)

# Shared printed numbering grammar for discovery and splitting. Without a space
# behind the number ("110.Smith", "1J. Smith"), a name or an initial follows,
# which "3D printing" does not have.
_NUMBER_MARKER: Final[str] = r"(?:\[(\d{1,3})\]|(\d{1,3})[.)])"
_NAME_BEHIND: Final[str] = r"(?=[^\W\d_a-z](?:[^\W\d_]|[.'’]))"
_ENTRY_START: Final[re.Pattern[str]] = re.compile(
    rf"^\s*{_NUMBER_MARKER}(?:\s+|{_NAME_BEHIND})(\S.*)$"
)
# Numbers as other journals print them: "(1) Smith, J." (American Chemical
# Society), "1 J. Smith" (Royal Society of Chemistry) and, raised, "1J. Smith"
# (American Institute of Physics).
_OTHER_NUMBERS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\s*[\[(](\d{1,3})[\])]\s*(?=\S)"),
    re.compile(
        rf"\s*(\d{{1,3}})[.)]?(?:\s+(?=[^\W\d_])|\s*$|{_NAME_BEHIND})"
    ),
)
# The mark of an item in a list that Word or Markdown numbers itself.
_ITEM_MARK: Final[re.Pattern[str]] = re.compile(r"\s*[-*•]\s")
# A label of authors and year, which mathematics prints for a number: "Ash70",
# "LDS+02", "vdB15b", and "Ash" or "LDS+" without the year. Also the number of
# a supplement, "S1".
LABEL: Final[str] = (
    r"(?:[^\W\d_](?:[^\W\d_]|[’'-]){0,14}(?:\s?[+*]\s?)?\d{1,4}[a-z]?"
    r"|[A-Z][^\W\d_]{0,3}\+?)"
)
# A label on a line of its own.
_LONE_LABEL: Final[re.Pattern[str]] = re.compile(rf"\s*\[{LABEL}\]\s*$")
# Fewest labels of a list in which fewer than two of them have digits.
_LABELS_MIN: Final[int] = 5
# The year at the end of a label that has the authors as they are cited:
# "Ashkin et al., 1986", "Ashkin and Dziedzic1987", "Ashkin(1970)".
_LABEL_YEAR: Final[str] = (
    rf"[\s,]*\(?(?P<year>(?:19|20)\d\d[a-z]?|{_PAPERS.UNDATED})\)?"
)
# A label in front of a reference.
_LABELLED: Final[re.Pattern[str]] = re.compile(
    rf"\s*\[(?P<label>(?P<short>{LABEL})"
    rf"|[^\W\d_][^\[\]\d]{{1,80}}?{_LABEL_YEAR})\]\s+(?=\S)"
)
# Most lines without the mark that can begin with authors behind the end of a
# sentence, as a share of the items.
_OTHERS_MAX: Final[float] = 0.25
# Marks of references that a review includes or recommends: "*Smith, J.",
# "•• 12. Smith, J.". Journals also print them on a line of their own.
_MARK_SIGNS: Final[str] = "*∗⁎＊†‡•●○▪▫■□"
_MARKS: Final[str] = rf"^\s*(?:[{_MARK_SIGNS}]+|-(?=\s))\s*"
_MARK: Final[re.Pattern[str]] = re.compile(_MARKS)
_MARK_BEFORE_NUMBER: Final[re.Pattern[str]] = re.compile(
    rf"{_MARKS}(?={_NUMBER_MARKER}(?:\s|$))"
)
# The end of an entry: "(2019).", "2019.", "(Springer, Berlin, 1989).",
# "2023;24(9):557–74.", a year followed by pages ("1995; 289–300.", "2016,
# 160422.", "2016, 88, 45.", "24 (1970) 156."), a PMID, or a DOI.
# PDFs with columns can have the numbers apart from the entries, so ends
# separate entries more reliably than numbers.
_ENTRY_END: Final[re.Pattern[str]] = re.compile(
    r"(?:\((?:19|20)\d\d[a-z]?\)\.?"
    r"|\b(?:19|20)\d\d[a-z]?\)?\."
    r"|\((?:19|20)\d\d[a-z]?\)\s*[A-Za-z]?\d[\w–-]*\."
    r"|\d+(?:\(\d+\))?:\s*[\w–-]+\."
    r"|\b(?:19|20)\d\d[a-z]?[;,]\s*(?:\d+,\s*)?[A-Za-z]?\d[\w–-]*\."
    r"|PMID:\s*\d+"
    r"|doi\.org/\S+[0-9A-Za-z])\s*$"
)
# A number printed alone ("2.", "[2]") in a column of its own.
_LONE_NUMBER: Final[re.Pattern[str]] = re.compile(
    rf"^\s*{_NUMBER_MARKER}\s*$"
)
# Fewest lines that begin each column of a page, and most that go over the
# space between two columns, as a share of its lines. A line begins a column up
# to this share of the width of the text in front of its edge, or up to this
# share of the width of the column behind it, as a reference beside its number.
_COLUMN_SHARE: Final[float] = 0.15
_ACROSS_MAX: Final[float] = 0.3
_EDGE_SLACK: Final[float] = 0.012
_INDENT_MAX: Final[float] = 0.3
# Running heads and footers: "PLOS ONE | https://...", "12 / 25".
_FURNITURE: Final[re.Pattern[str]] = re.compile(
    r"\|\s*https?://|(?<![\w./])\d+\s*/\s*\d+\s*$"
    rf"|^\s*\d+\s+{_PAPERS.OF}\s+\d+(?!\d)"
)
# Most a printed entry number may skip ahead of the previous one (a
# missing or merged entry); a larger jump, or a number going back, is a
# number inside an entry ("…919–\n927. https://doi…"), not a new entry.
_NUMBER_STEP_MAX: Final[int] = 3
# A line ending inside a URL or DOI ("https://doi.org/10.1016/j.x.2013.",
# "https:"), which continues on the next line even when it looks like an entry
# end.
_BROKEN_URL: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:https?://|doi\.\s*org/|\b10\.\d{4,9}/)\S*[./_-]"
    r"|\bhttps?:/?)\s*$"
)
# Lines over which the authors of one reference can go on.
_HEAD_LINES: Final[int] = 12
# A line that is the last of an entry or of a part of it: with a full stop, a
# bracket, a number or an address at its end, whose "https:" can stand on the
# line before.
_LINE_END: Final[re.Pattern[str]] = re.compile(
    r"(?:[.)\]\d]|//\S+|\b10\.\d{4,9}/\S+)\s*$"
)
# A line behind which the next number is a part of a reference: "a (4, 6," and
# "1) design".
_IN_A_LINE: Final[re.Pattern[str]] = re.compile(r"[,(–-]\s*$")
# What begins a title in quotation marks.
_QUOTES: Final[tuple[str, ...]] = ("“", "„", "«", '"', "‘")
# A heading in a Word or Markdown file: "## Books".
_MARKDOWN_HEADING: Final[re.Pattern[str]] = re.compile(r"#+\s")
# A line that ends in the middle of a sentence: "in", "In:".
_OPEN_END: Final[re.Pattern[str]] = re.compile(r"(?:[,:;&–-]|\b[a-zß-ÿ]+)\s*$")
# Least share of the names that follow the one before in the alphabet, so that
# a list counts as ordered. Some of the names are those of publishers.
_ORDERED_SHARE: Final[float] = 0.7
# The date of an entry: "(2020)", "(in press)", or a year alone, which is no
# part of a number, a range or an address.
_ENTRY_HAS_YEAR: Final[re.Pattern[str]] = re.compile(
    rf"\((?:(?:1[5-9]|20)\d\d[a-z]?|(?i:{_PAPERS.UNDATED}))[^()]{{0,20}}\)"
    r"|(?<![\w–./-])(?:19|20)\d\d[a-z]?(?![\w–/-])"
)
# A number broken off the line before: the rest of a PMID ("PMID: 1772" /
# "8438"), a DOI or URL ("joss." / "02668"), or a page range ("p. 87–" /
# "90.").
_OPEN_RANGE: Final[re.Pattern[str]] = re.compile(r"\d\s*[–-]\s*$")
# A journal, its volume and the year ("Nat. Phys. 7 (2011)"), without the page.
# It can stand on the next line ("527.").
_OPEN_PAGE: Final[re.Pattern[str]] = re.compile(
    r"[^\W\d_]\.?\s+\d+\s*\((?:19|20)\d\d[a-z]?\)\s*$"
)
_PAGE_LINE: Final[re.Pattern[str]] = re.compile(r"^\s*\d+\.\s*$")
# A volume in front of the page, which can stand alone on the next line: "Kite
# Lett., 75," / "594", "2018; 4:" / "594.".
_OPEN_VOLUME: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:[^\W\d_]\.?|\b(?:19|20)\d\d),\s+\d+,|\d\)?:)\s*$")
_SHORT_PMID: Final[re.Pattern[str]] = re.compile(r"PMID:\s*\d{1,6}\s*$")
# The number of a line in a draft, and how many of them in a row are needed to
# tell them from a page or from the number of a reference.
_LINE_NUMBER: Final[re.Pattern[str]] = re.compile(r"\s*\d{1,5}\s*$")
_LINE_NUMBERS_MIN: Final[int] = 3
_DIGITS_LINE: Final[re.Pattern[str]] = re.compile(r"^\s*\d+\.?\s*$")
_BARE_DIGITS: Final[re.Pattern[str]] = re.compile(r"^\s*\d+\s*$")
# The year, the volume and the pages of an article on a line of their own:
# "3356 (2017).", "1133–1142.", "S163–S172.".
_NUMBERS_LINE: Final[re.Pattern[str]] = re.compile(
    r"\s*(?:[\d\s().,;:–-]+|[A-Za-z]?\d[\w–-]*)[.)]\s*$"
)
# A year, or one or two words, which can be the last line of many references:
# "(2016).", "University Press.".
_LAST_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\s*(?:\(?(?:1[5-9]|20)\d\d[a-z]?\)?[.,;]?"
    r"|(?:[^\W\d_]+\s)?[^\W\d_]{4,}\.)\s*$"
)
# Accents printed apart from their letter, after it ("Fu¨ rth", "Rı´o",
# "Carle´ n") or before it ("Bostr¨om", "Fern´andez"). "Alzheimer´s", "5´UTR"
# and "`Omics" have none.
_SPACING_ACCENT: Final[re.Pattern[str]] = re.compile(
    r"([A-Za-zı])\s?(?!(?<=[^AEIOUaeiouı])[´`]s\b)([¨´`ˆ˜¸])\s?(?=\w)"
)
# An accent, the letters that have it if it stands behind them, and those that
# have it otherwise. PDFs print it behind "ı", but in front of "i".
_ACCENT_FIRST: Final[re.Pattern[str]] = re.compile("|".join([
    r"[¨´`ˆ]ı", r"(?<=[Uu])´e", *(
        rf"(?<![{behind}\d])(?<![{behind}\d]\s)(?:{accent}[{before}])+"
        for accent, behind, before in (
            ("¨", "aeouyıAEOUY", "aeiouyAEIOUY"),
            ("´", "aeouyıAEOUY", "aeiouyAEIOUY"),
            (r"(?!´s\b)´", "aeouyıcnszAEOUYCNSZ", "cnszCNSZ"),
            (r"(?<=\w)`", "aeouıAEOU", "aeiouAEIOU"),
            ("ˆ", "aeouıAEOU", "aeiouAEIOU"),
            ("˜", "anoANO", "aoAO"), ("˜", "nN", "nN"), ("¸", "csCS", "csCS"),
        )
    ),
]))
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
# A printed entry number at a line start, with or without a heading.
# A page of extracted PDF text can start after a form feed. In-text
# citations at a line start ("[35,38] and its saturation") form no run.
_NUMBERED_MARKER: Final[re.Pattern[str]] = re.compile(
    rf"(?:^|(?<=\f))[ \t]*(?:[{_MARK_SIGNS}]+[ \t]*)?{_NUMBER_MARKER}"
    rf"(?:(?=[ \t]+\S|[ \t]*$)|{_NAME_BEHIND})",
    re.M,
)
# A recognizable author or a strong publication identifier is needed.
# A year alone also describes ordinary dated milestones or numbered steps.
_UNTITLED_ENTRIES_MIN: Final[int] = 5
_UNTITLED_REFERENCE_SHARE: Final[float] = 0.6
_UNTITLED_ENTRY_CHARACTERS: Final[int] = 600
# Most lines behind a list that end as references do, by chance: these, or this
# share of them.
_ENDS_BEHIND: Final[int] = 5
_ENDS_SHARE: Final[float] = 0.1
# A line that is shorter than this share of the longest one ends a paragraph.
_SHORT_LINE: Final[float] = 0.75
_PAGE_END: Final[re.Pattern[str]] = re.compile(r"\d\.\s*$")
# Longest text between two references that does not divide their list, and most
# references with such a text behind them or without a clear end, as a share of
# those beyond the fewest of a list.
_BETWEEN_CHARACTERS: Final[int] = 400
_UNCLEAR_SHARE: Final[float] = 0.2
_REFERENCE_MARK: Final[re.Pattern[str]] = re.compile(
    r"\((?:19|20)\d\d[a-z]?\)|\barXiv:|\bdoi\b|doi\.org/", re.I
)
_ADDRESS: Final[re.Pattern[str]] = re.compile(r"https?://\S+")
_ADDRESS_ITEM: Final[re.Pattern[str]] = re.compile(
    rf"\s*{_NUMBER_MARKER}\s+https?://\S+[ \t]*(?:\n|$)")
_INLINE_TEXT: Final[re.Pattern[str]] = re.compile(r"[ \t]+\S")
_FIRST_INITIAL: Final[re.Pattern[str]] = re.compile(r"[^\W\d_a-zß-ÿ]\.")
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
# How many of the first and last lines of a page can be its head and foot, on
# how many pages these stand, how many characters they have at least, and the
# number of the page in them.
_EDGE_LINES: Final[int] = 3
_RUNNING_PAGES: Final[int] = 3
_EDGE_CHARACTERS: Final[int] = 5
_EDGE_NUMBER: Final[re.Pattern[str]] = re.compile(
    r"^\W*(\d+)\W+|\W+(\d+)\W*$")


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
    number: int
        The number of its first reference, if it was inferred. It is not 1
        where a list goes on behind other text.

    """

    start: int
    end: int
    stop: int
    heading: str
    untitled: bool = False
    number: int = 1


@dataclass(frozen=True, slots=True)
class _Run:
    """Numbered references that follow each other.

    Attributes
    ----------
    start: int
        Where the number of the first one stands.
    stop: int
        Where the last one ends.
    number: int
        The number of the first one.

    """

    start: int
    stop: int
    number: int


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

    if count <= 1:
        return _LISTS.UNTITLED
    return _LISTS.UNTITLED_NUMBER.format(number=number)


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

    headings = next(filter(None, (
        list(heading.finditer(text)) for heading in _HEADINGS)), [])
    runs = _untitled_runs(text)
    if not runs and not headings:
        runs = _other_runs(text)
    found = []
    for index, match in enumerate(headings):
        limit = (headings[index + 1].start()
                 if index + 1 < len(headings) else len(text))
        stop = _headed_stop(text, match.end(), limit, runs)
        found.append(_ListSpan(
            match.start(), match.end(), stop, _heading(match.group(0)),
        ))
    if titled_only:
        return found
    independent = [run for run in runs if not any(
        span.start <= run.start < span.stop for span in found
    )]
    begins = [int(run.number == 1) for run in independent]
    found.extend(
        _ListSpan(run.start, run.start, run.stop,
                  _untitled_name(place, sum(begins)), True, run.number)
        for place, run in zip(accumulate(begins), independent)
    )
    return sorted(found, key=lambda span: span.start)


def _heading(line: str) -> str:
    """Return the heading of a list as it is read.

    Parameters
    ----------
    line: str
        The line with the heading, as ``REFERENCES_HEADING`` found it.

    Returns
    -------
    str
        Its words without marks of Markdown, and without the space that some
        journals print between the letters: "REFERENCES" for "RE FE RENCES".

    """

    return _PAPERS.SPACED_WORDS.sub(
        lambda word: "".join(word[0].split()),
        " ".join(line.split()).strip("#*: "),
    )


def _headed_stop(
    text: str, start: int, limit: int, runs: Sequence[_Run],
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
    runs: Sequence[_Run]
        Independently recognized numbered lists with exact bounds.

    Returns
    -------
    int
        Exclusive list end. When the following body cannot be separated,
        keep the conservative explicit bound, so it cannot be cited as
        the body of a later list.

    """

    for run in runs:
        if start <= run.start < limit and not text[start:run.start].strip():
            return run.stop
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
        if number == 1 and last >= 2 and last_offset is not None and not (
                _IN_A_LINE.search(text, last_offset, match.start())):
            # A confirmed next bibliography, or the customary restart
            # after a complete numbered list (possibly a table).
            if last >= _UNTITLED_ENTRIES_MIN or any(
                run.start == match.start() for run in runs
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
    rest = text[start:limit]
    run = next(iter(_numbered_runs(rest)), [])
    if run and not rest[:run[0].start()].strip() and all(
            rest[before.end():after.start()].strip()
            for before, after in zip(run, run[1:])):
        lines = rest[run[-1].start():].splitlines(keepends=True)
        return limit - len("".join(lines[_last_lines(lines):]))
    return limit


def _last_lines(lines: Sequence[str]) -> int:
    """Return how many lines the last reference of a list has.

    An appendix, the lives of the authors or other text without a known
    heading can follow on a list.

    Parameters
    ----------
    lines: Sequence[str]
        The lines from the beginning of the last reference to the end of the
        list, as far as it is known.

    Returns
    -------
    int
        All of them, unless they are too long for one reference and do not
        have the ends of others, whose numbers are missing. Then those up to
        the first one that ends as references do or with a number, behind the
        date, or the first one that ends in the middle of the line, unless
        such an end follows on the next two.

    """

    whole = " ".join(" ".join(lines).split())
    if len(whole) <= _UNTITLED_ENTRY_CHARACTERS or sum(
        _ends_entry(line) or bool(_PAGE_END.search(line)) for line in lines
    ) > max(_ENDS_BEHIND, _ENDS_SHARE * len(lines)):
        return len(lines)
    width = max(len(line.strip()) for line in lines)
    short = 0
    for index, line in enumerate(lines, start=1):
        entry = " ".join(" ".join(lines[:index]).split())
        if len(entry) > _UNTITLED_ENTRY_CHARACTERS or 0 < short < index - 2:
            break
        if _LINE_END.search(line) and has_date(entry) and not (
                only_head(_NUMBERED_MARKER.sub("", entry, count=1))
                or any(map(_CONTINUATION.match, lines[index:index + 1]))):
            if _ends_entry(entry) or _PAGE_END.search(line):
                return index
            # The title can end here, and the journal follow on two lines.
            if not short and len(line.strip()) < _SHORT_LINE * width:
                short = index
    return short or len(lines)


def _numbered_runs(text: str, begin: int = 1) -> list[list[re.Match[str]]]:
    """Collect candidate runs of roughly consecutive numbers.

    Parameters
    ----------
    text: str
        Text that may contain numbered bibliography entries.
    begin: int, optional
        The number with which a run begins. Defaults to 1.

    Returns
    -------
    list[list[re.Match[str]]]
        Numbered markers in order. A restart at ``begin`` starts a new run;
        unrelated page numbers and wrapped locators are not new items.

    """

    runs: list[list[re.Match[str]]] = []
    last = 0
    for match in _NUMBERED_MARKER.finditer(text):
        number = int(match.group(1) or match.group(2))
        if number == begin and not (runs and _IN_A_LINE.search(
                text, runs[-1][-1].start(), match.start())):
            runs.append([match])
            last = begin
        elif runs and last < number <= last + _NUMBER_STEP_MAX:
            runs[-1].append(match)
            last = number
    return runs


def _untitled_runs(text: str) -> list[_Run]:
    """Recognize bounded, sequential reference runs without headings.

    Parameters
    ----------
    text: str
        A paper's text.

    Returns
    -------
    list[_Run]
        Their bounds, up to the end of the last entry. At least five
        numbered items, adequate reference shape, and a recognizable
        last-entry end are required. A restart at 1 starts another
        candidate. Where other text divides a run, its parts follow each
        other (``_divided``), up to the first one that is no list.

    """

    runs = _numbered_runs(text)
    found = []
    for run_index, run in enumerate(runs):
        if len(run) < _UNTITLED_ENTRIES_MIN:
            continue
        limit = (runs[run_index + 1][0].start()
                 if run_index + 1 < len(runs) else len(text))
        parts = list(takewhile(_is_list, _divided(text, run, limit)))
        if parts and len(parts[0]) >= _UNTITLED_ENTRIES_MIN:
            found.append([
                _Run(part[0].start, part[-1].stop, part[0].number)
                for part in parts])
    return [run for parts in found for run in parts] if (
        len(found) <= _UNTITLED_LISTS_MAX) else []


@dataclass(frozen=True, slots=True)
class _Item:
    """One numbered item of a text, which can be a reference.

    Attributes
    ----------
    number: int
        Its number.
    start: int
        Where the number stands.
    stop: int | None
        Where the item ends, or None when that is not clear.
    like: bool
        Whether it reads like a reference.
    clear: bool
        Whether it ends, and the next item follows on it.

    """

    number: int
    start: int
    stop: int | None
    like: bool
    clear: bool


def _divided(
    text: str, run: Sequence[re.Match[str]], limit: int,
) -> list[list[_Item]]:
    """Return the items of a run, divided where other text stands between.

    In two columns, the last lines of a paper can stand above the second half
    of its list. Other journals print the methods in front of the references
    that only these cite.

    Parameters
    ----------
    text: str
        A paper's text.
    run: Sequence[re.Match[str]]
        Numbers that follow each other (``_numbered_runs``).
    limit: int
        Where the next run begins, or the end of the text.

    Returns
    -------
    list[list[_Item]]
        The parts of the run. A short text between two items, such as the head
        of a page or a comment on a reference, divides nothing. Empty when
        the first item is no reference, and when other references stand
        between or behind them: then the columns are mixed, or the numbers
        are printed apart from the references.

    """

    parts: list[list[_Item]] = [[]]
    for index, match in enumerate(run):
        last = index == len(run) - 1
        end = limit if last else run[index + 1].start()
        stop = _item_stop(text, match.start(), end, 0 < index and not last)
        like = stop is not None and _reads_like_entry(
            text[match.start():stop])
        rest = "" if stop is None else text[stop:end]
        if not (index or like) or any(
            # No reference goes on behind this many characters.
            (behind := _entry_stop(
                rest, begin, begin + _UNTITLED_ENTRY_CHARACTERS + 1,
            )) is not None and _reads_like_entry(rest[begin:behind])
            for begin in (0, *(number.start() for number in
                               _NUMBERED_MARKER.finditer(rest)))
        ):
            return []
        between = [] if last else [
            line for line in rest.splitlines()
            if line.strip() and not _PAPERS.PAGE_NUMBER.match(line)
            and not _FURNITURE.search(line) and not _MARK.fullmatch(line)
        ]
        parts[-1].append(_Item(
            int(match.group(1) or match.group(2)), match.start(), stop, like,
            stop is not None and not between,
        ))
        if len(" ".join(between)) > _BETWEEN_CHARACTERS or any(
                map(_ends_list, between)):
            parts.append([])
    return parts


def _is_list(items: Sequence[_Item]) -> bool:
    """Return whether numbered items are references.

    Parameters
    ----------
    items: Sequence[_Item]
        The items of one part of a run.

    Returns
    -------
    bool
        Whether the first, the last and most others read like references, and
        most end where the next one begins. Where a list goes on, its first
        item can also be a note.

    """

    unclear = sum(not item.clear for item in items[:-1])
    return (
        (items[0].like or items[0].number > 1) and items[-1].like
        and sum(item.like for item in items)
        >= _UNTITLED_REFERENCE_SHARE * len(items)
        and unclear <= _UNCLEAR_SHARE * max(
            0, len(items) - _UNTITLED_ENTRIES_MIN)
    )


def _item_stop(text: str, start: int, end: int, inside: bool) -> int | None:
    """Return where a numbered item ends.

    Parameters
    ----------
    text: str
        A paper's text.
    start: int
        Where its number stands.
    end: int
        Where the next number stands, or the end of the text.
    inside: bool
        Whether items stand in front of and behind it. Then a short note
        without the end of a reference goes as far as the next number.

    Returns
    -------
    int | None
        Its end, or None when that is not clear.

    """

    if address := _ADDRESS_ITEM.match(text, start, end):
        return address.end()
    stop = _entry_stop(text, start, end)
    # Do not extend an already completed strong entry into prose.
    if inside and (stop is None or not _reads_like_entry(text[start:stop])):
        return _bounded_item_stop(text, start, end) or stop
    return stop


def _other_runs(text: str) -> list[_Run]:
    """Recognize such runs by the numbers that other journals print.

    The endnotes of a Word file have raised numbers in a PDF, without a space
    behind them, "1A. Ashkin", and no heading.

    Parameters
    ----------
    text: str
        A paper's text, without a heading or a run of usual numbers.

    Returns
    -------
    list[_Run]
        As of ``_untitled_runs``, by the same rules.

    """

    lines = text.splitlines(keepends=True)
    for pattern in _OTHER_NUMBERS:
        usual = [
            f"{match[1]}. {line[match.end():]}"
            if (match := pattern.match(line)) and line[match.end():].strip()
            else line for line in lines]
        offsets = dict(zip(accumulate(map(len, usual), initial=0),
                           accumulate(map(len, lines), initial=0)))
        if runs := _untitled_runs("".join(usual)):
            return [replace(run, start=offsets[run.start],
                            stop=offsets[run.stop]) for run in runs]
    return []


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
    head = read_head(item)
    return bool(_REFERENCE_IDENTIFIER.fullmatch(locator) or (
        _ADDRESS.fullmatch(item)
    ) or (
        (_has_initials(item) or head and head.form == "group") and (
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
            or (_PAGE_LINE.match(stripped) and _OPEN_PAGE.search(previous))
            or (_BARE_DIGITS.match(stripped) and (
                _SHORT_PMID.search(previous) or _BROKEN_URL.search(previous)
            ))
            or (_BROKEN_URL.search(previous) and re.match(
                r"^\S+(?:\s+PMID:\s*\d+)?$", stripped, re.I,
            ))
        ))
        numbers = bool(_NUMBERS_LINE.match(stripped))
        continuation = numbers or broken or bool(
            _CONTINUATION.match(stripped))
        if not broken and (_PAPERS.PAGE_NUMBER.match(line)
                           or _FURNITURE.search(line)):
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
        date_only = only_head(item)
        terminal = previous.rstrip(".")
        identifier_end = any(
            match.end() == len(terminal)
            for match in _REFERENCE_IDENTIFIER.finditer(terminal)
        )
        complete = not date_only and bool(
            _ENTRY_END.search(previous) or identifier_end
        )
        if (complete or numbers and stop is not None) and (
                not _OPEN_RANGE.search(previous)):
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
        if _PAPERS.PAGE_NUMBER.match(line) or _FURNITURE.search(line):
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


def _text_between(
    passages: Sequence[Chunk], parts: Sequence[tuple[int, str]],
    begin: int, end: int,
) -> tuple[Chunk, ...]:
    """Project an interval between lists onto original indexed passages.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The original indexed passages, in order.
    parts: Sequence[tuple[int, str]]
        Their overlap-free text with skipped-head lengths.
    begin: int
        Where the interval begins in the joined text of these parts.
    end: int
        Where it ends.

    Returns
    -------
    tuple[Chunk, ...]
        Only the text in this interval, retaining original physical paths,
        page metadata, identifiers and clipped line ranges. The heads and
        feet of pages are blank. Empty when it seems to have another list,
        which has no clear bounds.

    """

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
            # Without the heads and feet of the pages.
            whole = passage.text[:dropped] + kept
            if whole[first:last] == passage.text:
                body.append(passage)
            else:
                body.append(replace(
                    passage, text=whole[first:last],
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
        The entry as printed, without its number or label.
    printed: bool
        Whether the paper prints the number with this entry.
    label: str, optional
        What the paper prints in place of a number: "Ash70", or "Ashkin et
        al., 1986". Defaults to "".

    """

    number: int
    text: str
    printed: bool
    label: str = ""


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
    left_out: tuple[str, ...]
        Texts that stand in the list and do not look like references: a note
        below the heading, and paragraphs of a Word, Markdown or text file.
    behind: tuple[Chunk, ...]
        The passages behind the last list, which can cite it as well, such as
        the methods in some journals. Empty for other lists.

    """

    index: int
    heading: str
    entries: tuple[ReferenceEntry, ...]
    body: tuple[Chunk, ...] = ()
    left_out: tuple[str, ...] = ()
    behind: tuple[Chunk, ...] = ()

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
            return _LISTS.WITHOUT_ENTRIES.format(heading=self.heading)
        first, last = self.entries[0].number, self.entries[-1].number
        count = len(self.entries)
        return counted(count, _LISTS.WITH_ENTRIES, heading=self.heading,
                       first=first, last=last)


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
        information"), the note of a publisher, a table or figure caption,
        or another reference list's heading.

    """

    return any(pattern.match(line) for pattern in _ENDS)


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
        Says whether an entry with a printed number, but fewer than
        ``layout.entry_min_words`` words, has enough about the work to
        keep it ("Nature 2020;12:22."). In a list that is split at its
        numbers, and in a file without pages, two words, an identifier or
        an address are always enough. Defaults to ``None``: no short entry
        is kept.
    cached_pdf: SourceFile | None, optional
        Accepted indexed PDF representation, when available. Defaults to
        None; OCR pages are then reconstructed from indexed passages.

    Returns
    -------
    list[ReferenceList]
        In the paper's order, with the corresponding citing passages;
        lists without entries (a heading in a table of contents, for
        example) are left out, but ``index`` still counts them.

    """

    parts, furniture = _reference_parts(passages)
    indexed = citing = "\n".join(kept for _, kept in parts)
    between = partial(_text_between, passages, parts)
    text = _source_text(passages, file, cached_pdf=cached_pdf)
    found = _lists_in(text, passages, layout, accept_short)
    # Where both texts have the same lists, the one by columns is read already.
    if text == indexed and any(
            chunk.pdf_extraction is not None for chunk in passages):
        columns = _by_columns(passages, furniture, file, cached_pdf)
        better = _lists_in(columns, passages, layout, accept_short)
        if _worth(_together(better)) > _worth(_together(found)):
            found, citing = better, columns
            between = partial(_lines_between, passages, parts, columns)
    if not citing:
        return _together(found)  # No passages can cite them.
    spans = _list_spans(citing)
    # "References" in a table of contents is no list.
    found = [item for item in found if len(found) == 1 or 2 * _worth(
        [item])[0] >= len(item.entries)] or found
    ends = [0, *(spans[item.index].stop for item in found)]
    return _together([replace(
        item, body=between(before, spans[item.index].start),
        behind=between(ends[-1], len(citing)) if item is found[-1] else (),
    ) for item, before in zip(found, ends)])


def _together(lists: Sequence[ReferenceList]) -> list[ReferenceList]:
    """Return lists, with those that go on with the numbers of one in it.

    Parameters
    ----------
    lists: Sequence[ReferenceList]
        The lists of a paper, in order.

    Returns
    -------
    list[ReferenceList]
        One list for "1–56" before the methods of a paper and "57–74" behind
        them, with the heading of the first and the text that cites both.

    """

    whole: list[ReferenceList] = []
    for item in lists:
        first, before = item.entries[0], whole[-1] if whole else None
        if before and first.printed and (
                0 < first.number - before.entries[-1].number
                <= _NUMBER_STEP_MAX):
            whole[-1] = replace(
                before, entries=(*before.entries, *item.entries),
                body=(*before.body, *item.body), behind=item.behind,
                left_out=(*before.left_out, *item.left_out))
        else:
            whole.append(item)
    return whole


def _lists_in(
    text: str, passages: Sequence[Chunk], layout: ReferenceLayout,
    accept_short: Callable[[str], bool] | None,
) -> list[ReferenceList]:
    """Return the reference lists of one text, without what cites them.

    Parameters
    ----------
    text: str
        The indexed text of a paper, or its text by columns.
    passages: Sequence[Chunk]
        The paper's passages.
    layout: ReferenceLayout
        The caller's thresholds.
    accept_short: Callable[[str], bool] | None
        As in ``reference_lists``.

    Returns
    -------
    list[ReferenceList]
        The lists with entries, in order.

    """

    found = []
    for index, span in enumerate(_list_spans(text, titled_only=not passages)):
        entries, left_out = _parse_entries(
            text, span, layout, accept_short, _paged(passages))
        heads = [read_head(entry.text) for entry in entries]
        if entries and (
            # A section about the work of others can have this heading, too.
            not _PAPERS.LITERATURE_HEADING.match(span.heading)
            or 2 * sum(head is not None and head.form != "group"
                       for head in heads) >= len(heads)
        ):
            found.append(ReferenceList(
                index, span.heading, tuple(entries), (), left_out))
    return found


def _worth(lists: Sequence[ReferenceList]) -> tuple[int, int]:
    """Return how many references of some lists are read well.

    Parameters
    ----------
    lists: Sequence[ReferenceList]
        The lists of one text.

    Returns
    -------
    tuple[int, int]
        The number of references with a date that are not as long as two,
        whose printed number, if they have one, follows the one before, and
        which do not begin with the number of another one. In a text with
        mixed columns, lists end early, and references have pieces of others.
        Then the number of those that end as references do.

    """

    worth = ends = 0
    for item in lists:
        before = 0
        for entry in item.entries:
            worth += (has_date(entry.text)
                      and len(entry.text) <= _UNTITLED_ENTRY_CHARACTERS
                      and not _ENTRY_START.match(entry.text)
                      and (not entry.printed or entry.number == before + 1))
            before = entry.number
            ends += _ends_entry(entry.text)
    return worth, ends


def _lines_between(
    passages: Sequence[Chunk], parts: Sequence[tuple[int, str]],
    columns: str, begin: int, end: int,
) -> tuple[Chunk, ...]:
    """Return the passages with an interval between lists by columns.

    The passages have the lines of each page in another order, so they have
    no place where a list begins.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The original indexed passages, in order.
    parts: Sequence[tuple[int, str]]
        Their overlap-free text with skipped-head lengths.
    columns: str
        The text by columns, with the same lines on each page
        (``_by_columns``).
    begin: int
        Where the interval begins in this text.
    end: int
        Where it ends.

    Returns
    -------
    tuple[Chunk, ...]
        The passages with the lines of this interval. Empty lines stand for
        all others, so each line keeps its number. None when these lines seem
        to have another list (``_text_between``).

    """

    if _contains_uncertain_list(columns[begin:end]):
        return ()
    numbers = sorted({chunk.pdf_extraction.page for chunk in passages
                      if chunk.pdf_extraction is not None})
    others, position = {}, 0
    for number, page in zip(numbers, columns.split("\n\f\n")):
        first = min(max(begin - position, 0), len(page))
        last = min(max(end - position, first), len(page))
        others[number] = _layout_lines(f"{page[:first]}\n{page[last:]}")
        position += len(page) + 3
    body = []
    for passage, (dropped, kept) in zip(passages, parts):
        lines = []
        left = others.get(getattr(passage.pdf_extraction, "page", None), {})
        for line in kept.splitlines(keepends=True):
            words = " ".join(unicodedata.normalize("NFKC", line).split())
            if left.get(words):
                left[words] -= 1
                line = "\n"
            lines.append(line)
        if "".join(lines).strip():
            body.append(replace(
                passage, text="".join(lines), start_line=passage.start_line
                + passage.text[:dropped].count("\n")))
    return tuple(body)


def reference_lines(text: str) -> list[tuple[int, int]]:
    """Return where a text has lists of references.

    Parameters
    ----------
    text: str
        The text of a paper.

    Returns
    -------
    list[tuple[int, int]]
        First and last line of each list, from one, with its heading. Lists
        are found as for ``reference_lists``, also without a heading.

    """

    found = []
    for span in _list_spans(text):
        listed = text[span.start:span.stop].strip()
        start = text.index(listed, span.start)
        first = text.count("\n", 0, start) + 1
        found.append((first, first + listed.count("\n")))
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
        The paper on disk, for a PDF's column order (``pdf_text``).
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
) -> list[ReferenceEntry]:
    """Split the paper's last reference list into numbered entries.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order.
    layout: ReferenceLayout
        The caller's thresholds for splitting and filtering entries.
    file: pathlib.Path | bytes | None, optional
        The paper on disk, for a PDF's column order (``pdf_text``).
        Defaults to ``None``.

    Returns
    -------
    list[ReferenceEntry]
        One entry per reference, without the paper's own number, with
        lines joined (and words hyphenated across lines rejoined).
        Inferred lists are split at the discovered printed markers,
        including detached numbers, and headed lists of items ("- ...") at
        each item, numbered by its place. Other headed lists are split

        - at their numbers ("12. ...", "[12] ...", or as ``_usual_numbers``
          reads them), when at least ``layout.numbered_entries_min`` lines
          start with one and none stands alone;
        - also after a line that ends an entry (a year, volume and pages, a
          PMID, or a DOI), unless the next line is a DOI or PMID, and at
          authors with a year, when some numbers stand alone, as two-column
          PDFs print them, or when they are few;
        - where authors begin (``_begins``), when the list has no numbers,
          or only some stray ones;
        - in a file without pages, at each paragraph, except those that go
          on with the one before or are no reference
          (``_paragraph_begins``).

        A reference can also begin with a dash for the authors of the one
        before ("———, 2016."), and is given with their names. A URL or DOI
        broken over lines is joined without a space.
        Numbers broken off a PMID, DOI or page range
        are joined back, and accents printed apart from their letters
        ("Fu¨ rth") are joined. A number
        that does not follow the previous entry's (more than
        ``_NUMBER_STEP_MAX`` ahead, or back) starts no entry: it is part
        of the entry ("…919–\\n927. https://doi…"); a list that starts
        again at 1 ends there. Numbers printed alone ("6.", "7.") are
        given, in order, to the entries that start without one. Page
        numbers, running heads and footers (short lines repeated
        ``layout.running_line_repeats`` or more times in the paper), and
        entries of fewer than ``layout.entry_min_words`` words are
        dropped. The list stops at a following heading such as
        "Acknowledgements", a table or figure caption, or another list's
        heading. An entry without a printed number takes the number after
        the previous entry's (``printed`` is then False); when fewer than
        half the entries print one, the list is numbered in order and none
        counts as printed. Empty when no reference list can be reliably
        identified.

    """

    lists = reference_lists(passages, layout, file)
    return list(lists[-1].entries) if lists else []


def _paged(passages: Sequence[Chunk]) -> bool:
    """Return whether a text was read from printed pages.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The passages of the document; none when it is a PDF that was read
        from its file.

    Returns
    -------
    bool
        True for a PDF, whose empty lines can come from the spacing of its
        lines; False for Word, Markdown and text files.

    """

    return not passages or any(
        chunk.kind == "pdf_page" for chunk in passages)


def _inferred_lines(
    text: str, number: int, repeats: Counter[str], layout: ReferenceLayout,
) -> list[str]:
    """Put each bounded inferred item on one numbered line.

    Parameters
    ----------
    text: str
        Text within one inferred bibliography, possibly length-limited.
    number: int
        The number of its first item.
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

    runs = _numbered_runs(text, number)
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
            if index == 0 or line.strip() and (
                repeats[" ".join(line.split())] < layout.running_line_repeats
            )
        ])
        content = _lines_joined([
            line for index, line in enumerate(lines) if line.strip()
            and (index == 0 or (
                not _PAPERS.PAGE_NUMBER.match(line)
                and not _FURNITURE.search(line)
            ))
        ])
        if content:
            result.append(f"{marker.group().strip()} {content}")
    return result


def _parse_entries(
    text: str, span: _ListSpan, layout: ReferenceLayout,
    accept_short: Callable[[str], bool] | None, paged: bool,
) -> tuple[list[ReferenceEntry], tuple[str, ...]]:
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
    paged: bool
        Whether the text was read from printed pages, so that an empty line
        is no sign of a new paragraph.

    Returns
    -------
    tuple[list[ReferenceEntry], tuple[str, ...]]
        Copied entries, in their printed or inferred order, and the note
        above them and the paragraphs between them that do not look like
        references.

    """

    end = min(span.stop, span.end + layout.max_characters)
    raw = text[span.end:end].strip()
    # Running heads and footers repeat across pages; count them in the
    # exact representation from which the selected list was read.
    repeats = Counter(
        " ".join(line.split()) for line in text.splitlines()
        if 0 < len(line.split()) <= layout.running_line_words
        and not _LAST_WORDS.match(line)
    )
    if span.untitled:
        raw = "\n".join(_usual_numbers(raw.splitlines(), span.number))
        lines = _inferred_lines(raw, span.number, repeats, layout)
    else:
        lines = [
            line for line in raw.splitlines() if (line.strip() or not paged)
            and repeats[" ".join(line.split())] < layout.running_line_repeats
        ]
        lines = _joined_numbers([_accents_joined(line) for line in lines])

    lines = [_MARK_BEFORE_NUMBER.sub("", line) for line in lines]
    start = _first_reference(lines)
    left_out = [
        " ".join(part.split())
        for part in re.split(r"\n\s*\n", "\n".join(lines[:start]))
        if part.strip()
    ]
    lines = lines[start:]
    if paged:
        lines = _marks_joined(lines)

    labelled, labels = _labels(lines)
    items = labelled or _items(lines)
    lines = items or _usual_numbers(lines)
    numbered = sum(bool(_ENTRY_START.match(line)) for line in lines)
    lone_numbers = sum(bool(_LONE_NUMBER.match(line)) for line in lines)
    marked = numbered + lone_numbers
    by_number = span.untitled or bool(items) or (
        numbered >= layout.numbered_entries_min and not lone_numbers
    )
    lines = [
        line.strip() for line in lines
        if not _PAPERS.PAGE_NUMBER.match(line) and not _FURNITURE.search(line)
        and not _MARK.fullmatch(line)
    ]
    # In a document without pages, an empty line ends a paragraph.
    apart = [not before for before, line in zip(["", *lines], lines) if line]
    lines = [line for line in lines if line]
    plain = [_MARK.sub("", line) for line in lines]
    # A few numbers do not make a list of authors and years a numbered one.
    by_name = not by_number and (
        not marked or 2 * marked < sum(map(_dated_authors, plain)))
    heads, style = _heads(plain)

    # The list in order: entries (printed number or None, lines) and the
    # numbers printed alone, which belong to entries without a number.
    sequence: list[tuple[int | None, list[str]] | int] = []
    complete = True
    last_printed: int | None = None
    name = ""  # The first author of the entry before.
    for index, (line, head) in enumerate(zip(lines, heads)):
        if not paged and _MARKDOWN_HEADING.match(line):
            if _goes_on(lines[index:], heads[index:]):
                continue
            break

        if not by_name and (lone_number := _LONE_NUMBER.match(line)):
            number = int(lone_number.group(1) or lone_number.group(2))
            sequence.append(number)
            if last_printed is None or (
                last_printed < number <= last_printed + _NUMBER_STEP_MAX
            ):
                last_printed = number
            continue

        match = None if by_name else _ENTRY_START.match(line)
        if match and last_printed is not None:
            number = int(match.group(1) or match.group(2))
            if (number == 1 and last_printed >= layout.numbered_entries_min
                    and not _IN_A_LINE.search(lines[index - 1])):
                break  # Numbering starts again: another list.
            if not last_printed < number <= last_printed + _NUMBER_STEP_MAX:
                match = None  # A number inside the entry.
        text = (match.group(3) if match else line).strip()
        entries = [item for item in sequence if isinstance(item, tuple)]
        # What follows on the last reference can be long, such as the names of
        # a thousand authors.
        before = entries[-1][1] if entries else []
        before = [*before[:_HEAD_LINES], *before[_HEAD_LINES:][-_HEAD_LINES:]]
        comment = False
        if not entries or match:
            begins = True
        elif SAME_AUTHORS.match(text) and not by_number:
            begins = True
        elif apart[index]:
            begins = _paragraph_begins(text, head, before)
            if begins is None:
                left_out.append(text)
                continue
        elif by_name:
            begins = _begins(text, head, before, name, style)
        elif by_number:
            begins = False
        else:
            ready = complete and not _CONTINUATION.match(text)
            comment = ready and not _can_begin(plain[index:], heads[index:])
            begins = ready and not comment or bool(
                _dated_authors(plain[index])
                and _ENTRY_HAS_YEAR.search(" ".join(before))
            )
        if begins:
            number = int(match.group(1) or match.group(2)) if match else None
            if number is not None:
                last_printed = number
            text = _MARK.sub("", text)
            sequence.append((number, [text]))
            if not SAME_AUTHORS.match(text):
                name = head.names[0] if head else text
        else:
            entries[-1][1].append(text)
        complete = comment or _ends_entry(" ".join(
            [text] if begins else [*before, text]))

    if paged and sequence and isinstance(sequence[-1], tuple):
        last = sequence[-1][1]
        del last[_last_lines(last):]

    # Short fragments are dropped before lone numbers are paired, so they
    # cannot take a number. On a page, they are parts of its print.
    kept: list[tuple[int | None, str] | int] = []
    for item in sequence:
        if isinstance(item, int):
            kept.append(item)
            continue
        joined = re.sub(r"-\s+(?=[a-z])", "", _lines_joined(item[1]))
        words = joined.split()
        joined = " ".join(words)
        # Where every number begins an entry, a short one is an entry too:
        # "J. Rossi, private communication." So is a short paragraph.
        whole = (by_number or not paged) and (
            len(words) > 1 or "://" in joined
            or _REFERENCE_IDENTIFIER.search(joined))
        named = by_name and not only_head(joined) and bool(
            (head := read_head(joined)) and head.year)
        if (
            len(words) >= layout.entry_min_words or named
            or (
                (item[0] is not None or not paged)
                and accept_short is not None
                and (whole or accept_short(joined))
            )
        ):
            kept.append((item[0], joined))
        elif not paged:
            left_out.append(joined)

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
        cleaned.append(ReferenceEntry(
            previous, item[1], number is not None, labels.get(previous, "")))

    printed = sum(entry.printed for entry in cleaned)
    if items or printed < _PRINTED_SHARE_MIN * len(cleaned):
        # The places of items, or a few stray numbers in an unnumbered list:
        # number it in order.
        cleaned = [
            replace(entry, number=position, printed=False)
            for position, entry in enumerate(cleaned, start=1)
        ]
    texts = with_authors([entry.text for entry in cleaned])
    return [
        replace(entry, text=text) for entry, text in zip(cleaned, texts)
    ], tuple(left_out)


@dataclass(frozen=True, slots=True)
class _ListStyle:
    """How the references of a list without numbers begin.

    Attributes
    ----------
    form: str
        The form in which most name their authors (``EntryHead.form``).
    named: bool
        Whether most begin with authors that can be read.
    dated: bool
        Whether most have the year behind the authors.
    ordered: bool
        Whether they stand in the order of the alphabet.

    """

    form: str
    named: bool
    dated: bool
    ordered: bool


def _heads(
    lines: Sequence[str],
) -> tuple[list[EntryHead | None], _ListStyle]:
    """Read the authors with which lines begin, and the style of the list.

    Parameters
    ----------
    lines: Sequence[str]
        The list's lines, without page numbers and the like.

    Returns
    -------
    tuple[list[EntryHead | None], _ListStyle]
        For each line, the authors that begin there and can go on in the
        next lines, or None; and what most references have in common, by
        the first line and those behind a finished one.

    """

    texts = [
        " ".join(lines[index:index + _HEAD_LINES])
        if read_head(line) or _name_alone(lines, index) else ""
        for index, line in enumerate(lines)
    ]
    first = [
        index for index in range(len(lines)) if index == 0
        or _LINE_END.search(lines[index - 1])
    ]
    heads = [read_head(text) for text in texts]
    form = usual_form(heads[index] for index in first)
    heads = [read_head(text, form) for text in texts]
    behind = [
        heads[index] for index in first
        if (index == 0 or _ends_entry(lines[index - 1]))
        and not SAME_AUTHORS.match(lines[index])
    ]
    usual = [
        head for index in first if (head := heads[index]) and head.form == form
    ]
    right = sum(
        _in_order(before.names[0], after.names[0])
        for before, after in zip(usual, usual[1:])
    )
    dated = sum(bool(head.year) for head in usual)
    named = sum(head is not None for head in behind)
    return heads, _ListStyle(
        form, 2 * max(named, dated) >= len(behind), 2 * dated >= len(usual),
        right >= _ORDERED_SHARE * (len(usual) - 1) > 0,
    )


def _begins(
    line: str, head: EntryHead | None, entry: Sequence[str], name: str,
    style: _ListStyle,
) -> bool:
    """Return whether a line begins the next reference of a list.

    Parameters
    ----------
    line: str
        The line.
    head: EntryHead | None
        The authors that begin there.
    entry: Sequence[str]
        The lines of the reference before, as far as it goes.
    name: str
        Its first author.
    style: _ListStyle
        The style of the list.

    Returns
    -------
    bool
        True when the reference before has its date, and the line begins
        with authors and their date, or with several authors. One author
        without a date has to follow the end of a reference; in a list with
        the year at the end, a line that could be the last one is enough,
        if the name has the form of the others and goes on in the alphabet.
        Without authors, a line has to begin with a title in quotation
        marks, or to follow an end and be a whole reference; where most
        references begin with something else, each line behind an end
        begins one.

    """

    text, last = _lines_joined(entry), entry[-1]
    ends, finished = _ends_entry(text), bool(_LINE_END.search(text))
    dated = has_date(text)
    if head is None and line[:1] in _QUOTES and not only_head(text):
        return dated and finished
    if head is None:
        whole = has_date(line) and _ends_entry(line)
        return ends and not _CONTINUATION.match(line) and (
            whole or not style.named)
    if only_head(text):
        return False  # Its title follows: "Vitamin D, sand and kites".
    initials, count = head.form in ("comma", "space"), len(head.names)
    # "Sand Press, Skagen, 2016" is no author with a date.
    if head.year and (initials or finished and style.dated):
        return dated or finished and style.dated
    if not dated:
        return False
    if count > 2 and (initials or finished):
        return True
    if count == 2 and initials and not _OPEN_END.search(last):
        return True
    # One name can also be a journal or a publisher: "J. Neurosci. 31, 1".
    likely = ends and initials if style.dated else ends or (
        finished and style.ordered and head.form in (style.form, "group"))
    return likely and (
        not style.ordered or _in_order(name, head.names[0]))


def _paragraph_begins(
    text: str, head: EntryHead | None, entry: Sequence[str],
) -> bool | None:
    """Return whether a paragraph begins the next reference of a list.

    Most paragraphs of a Word file are one reference each, but text that was
    pasted from a PDF has one for each line, and notes can stand in between.

    Parameters
    ----------
    text: str
        The paragraph.
    head: EntryHead | None
        The authors with which it begins.
    entry: Sequence[str]
        The paragraphs and lines of the reference before, as far as it goes.

    Returns
    -------
    bool | None
        False when it goes on with the reference before, such as with its
        DOI or the second half of a sentence. None when that one is
        complete, and the paragraph has neither authors at its beginning
        nor a year, an identifier or an address.

    """

    before = " ".join(entry)
    dated, finished = has_date(before), bool(_LINE_END.search(before))
    if _CONTINUATION.match(text):
        # A second address is that of another work.
        return "://" in before and text.startswith("http")
    if only_head(before):
        return dated and head is not None and bool(head.year)
    if head is not None:
        return dated or finished
    small = text[:1].islower() or text[:1].isdigit()
    if not dated or _BROKEN_URL.search(before) or (
        small and not (finished and has_date(text))
    ):
        return False
    return True if has_date(text) else None


def _goes_on(lines: Sequence[str], heads: Sequence[EntryHead | None]) -> bool:
    """Return whether references follow on a heading inside a list.

    Parameters
    ----------
    lines: Sequence[str]
        The lines from the heading on.
    heads: Sequence[EntryHead | None]
        The authors with which each begins.

    Returns
    -------
    bool
        True for "# Books" before "Smith, J. (2001). ..."; False for "# Notes
        on the method", where the list ends.

    """

    return next((
        head is not None or bool(_ENTRY_START.match(line))
        for line, head in zip(lines, heads)
        if not _MARKDOWN_HEADING.match(line)
    ), False)


def _can_begin(
    lines: Sequence[str], heads: Sequence[EntryHead | None],
) -> bool:
    """Return whether the next reference can begin behind a finished one.

    Journals can print a comment on a reference below it: "The authors compare
    all kites of the beach."

    Parameters
    ----------
    lines: Sequence[str]
        The lines from the one in question on.
    heads: Sequence[EntryHead | None]
        The authors with which each begins.

    Returns
    -------
    bool
        False for a text that begins with neither authors nor a number and
        has no date, up to the next reference that does. A number alone can
        stand below the first line of its reference.

    """

    end = next((
        index for index, (line, head) in enumerate(zip(lines, heads))
        if head is not None or _ENTRY_START.match(line)
    ), len(lines))
    return end == 0 or has_date(" ".join(lines[:end]))


def has_date(text: str) -> bool:
    """Return whether a text has the year of a work, or says where it is.

    Parameters
    ----------
    text: str
        An entry or a part of one.

    Returns
    -------
    bool
        Whether it has a year, "(in press)" or the like, a DOI, a PMID, the
        number of a preprint, or a web address.

    """

    return "://" in text or bool(
        _ENTRY_HAS_YEAR.search(text) or _REFERENCE_IDENTIFIER.search(text))


def _in_order(before: str, name: str) -> bool:
    """Return whether a name can follow another one in the alphabet.

    Parameters
    ----------
    before: str
        The name of the reference before.
    name: str
        The next name.

    Returns
    -------
    bool
        Whether its first letter is the same or a later one. "de la Tour"
        stands under D or T. Where "Ø" and "É" stand depends on the
        language, so they can follow and precede every letter.

    """

    first, last = (
        {text[:1].casefold(), text.split()[-1][:1].casefold()}
        for text in (before, name)
    )
    return not (first | last) <= set("abcdefghijklmnopqrstuvwxyz") or (
        min(first) <= max(last))


def _ends_entry(text: str) -> bool:
    """Return whether a text ends as entries do, and no address goes on.

    Parameters
    ----------
    text: str
        A line of a list, or an entry as far as it goes. Its end can be
        broken over two lines: "2021;144:" / "863–74.".

    Returns
    -------
    bool
        Whether it ends with a year, pages, a PMID or a DOI.

    """

    return bool(_ENTRY_END.search(text)) and not _BROKEN_URL.search(text)


def _dated_authors(text: str) -> bool:
    """Return whether a line begins with initials and a date, or the like.

    Parameters
    ----------
    text: str
        A line of a list.

    Returns
    -------
    bool
        True for "Smith, J. (2020)", "Smith JA. 2020", and for two authors
        with initials, whose date can come later.

    """

    head = read_head(text)
    return head is not None and head.form != "group" and (
        bool(head.year) or head.form in ("comma", "space")
        and len(head.names) > 1
    )


def _has_initials(text: str) -> bool:
    """Return whether a text begins with an author that has initials.

    Parameters
    ----------
    text: str
        An entry.

    Returns
    -------
    bool
        True for "Smith, J.", "Smith JA" and "J. Smith".

    """

    head = read_head(text)
    return head is not None and (
        head.form in ("comma", "space")
        or head.form == "spoken" and bool(_FIRST_INITIAL.match(text))
    )


def _first_reference(lines: Sequence[str]) -> int:
    """Return where the first reference of a list begins.

    A note can stand between the heading and the references: "References
    marked with an asterisk are part of the analysis."

    Parameters
    ----------
    lines: Sequence[str]
        The list's lines below its heading.

    Returns
    -------
    int
        The place of the first line with a number, with authors, or with a
        heading. Zero when a year or an address stands above it, because a
        reference can also begin with its title, and when there is none.

    """

    for index, line in enumerate(lines):
        begin = _MARK.sub("", line)
        if read_head(begin) or _name_alone(lines, index) or any(
                pattern.match(begin) for pattern in (
                    _ENTRY_START, _LONE_NUMBER, _MARKDOWN_HEADING, _LABELLED,
                    _LONE_LABEL, *_OTHER_NUMBERS)):
            return index
        if has_date(begin):
            break
    return 0


def _name_alone(lines: Sequence[str], index: int) -> bool:
    """Return whether a line has a family name, and the next one its initials.

    Parameters
    ----------
    lines: Sequence[str]
        Lines of a list.
    index: int
        The place of the line.

    Returns
    -------
    bool
        True for "Smith," above "J. A., Lee, B., 2020. Kites.": a PDF can have
        what stands behind a wide space on a line of its own.

    """

    return lines[index].rstrip().endswith(",") and any(
        _FIRST_INITIAL.match(line.lstrip())
        for line in lines[index + 1:index + 2])


def _first_line(lines: Sequence[str]) -> str:
    """Return the first line of a list that is no heading or page number.

    Parameters
    ----------
    lines: Sequence[str]
        The list's lines below its heading.

    Returns
    -------
    str
        The line, or an empty text when the list has none.

    """

    return next((
        line for line in lines if line.strip()
        and not _MARKDOWN_HEADING.match(line)
        and not _PAPERS.PAGE_NUMBER.match(line) and not _FURNITURE.search(line)
    ), "")


def _items(lines: Sequence[str]) -> list[str]:
    """Return the lines of a list of items, with numbers for the marks.

    Word and Markdown can number a list themselves. Then the text has a mark
    for each entry, and no number.

    Parameters
    ----------
    lines: Sequence[str]
        The list's lines below its heading.

    Returns
    -------
    list[str]
        "1. Smith, J." for "- Smith, J." and so on. Lines without the mark
        of the first one, such as the items of a list inside the list,
        belong to the entry before. Empty when the first line has no mark, or
        when it marks only some references ("* Smith, J.").

    """

    mark = _ITEM_MARK.match(_first_line(lines))
    if mark is None:
        return []
    marked = sum(line.startswith(mark[0]) for line in lines)
    others = sum(
        _dated_authors(line) and bool(_LINE_END.search(before))
        for before, line in zip(lines, lines[1:])
    )
    if _OTHERS_MAX * marked < others:
        return []
    number = 0
    changed = []
    for line in lines:
        if line.startswith(mark[0]):
            number += 1
            line = f"{number}. {line[len(mark[0]):]}"
        changed.append(line)
    return changed


def _marks_joined(lines: list[str]) -> list[str]:
    """Return lines with a number that stands alone in front of its text.

    TeX prints a wide space behind "[5]" and "[CL95]". In some lines, a PDF
    then has the number or the label as a line of its own.

    Parameters
    ----------
    lines: list[str]
        The list's lines below its heading.

    Returns
    -------
    list[str]
        "[5] J. Smith" for "[5]" and below it "J. Smith", when the list begins
        with a number or a label, and each one that stands alone is between
        a finished line and a text. Otherwise the numbers can stand in a
        column of their own, and the lines are as they were.

    """

    filled = [line for line in lines if line.strip()]
    alone, marks, last = [], [], 0
    for index, line in enumerate(filled):
        lone = _LONE_NUMBER.match(line)
        if match := lone or _ENTRY_START.match(line):
            number = int(match[1] or match[2])
            if not 0 < number - last <= _NUMBER_STEP_MAX:
                continue  # A number inside an entry, such as a page.
            last = number
        elif lone := _LONE_LABEL.match(line):
            pass
        elif not _LABELLED.match(line):
            continue
        marks.append(index)
        if lone:
            alone.append(index)
    if not alone or marks[0] or any(
        index + 1 in (*marks, len(filled))
        or index and not _LINE_END.search(filled[index - 1])
        for index in alone
    ):
        return lines
    return [
        f"{line.rstrip()} {filled[index + 1].lstrip()}"
        if index in alone else line
        for index, line in enumerate(filled) if index - 1 not in alone
    ]


def _labels(lines: Sequence[str]) -> tuple[list[str], dict[int, str]]:
    """Return the lines of a list with numbers for labels, and the labels.

    Parameters
    ----------
    lines: Sequence[str]
        The list's lines below its heading.

    Returns
    -------
    tuple[list[str], dict[int, str]]
        "1. A. Ashkin" for "[Ash70] A. Ashkin" and so on, and "Ash70" for 1,
        or "Ashkin et al., 1986" where the labels have whole names. Both
        empty when the list does not begin with a label, or has too few:
        two with digits are enough, otherwise ``_LABELS_MIN``.

    """

    found = [_LABELLED.match(line) for line in lines]
    printed = [match["label"] for match in found if match]
    dated = sum(any(map(str.isdigit, label)) for label in printed)
    if not _LABELLED.match(_first_line(lines)) or (
            dated < 2 and len(printed) < _LABELS_MIN):
        return [], {}
    short = all(match["short"] for match in found if match)
    labels: dict[int, str] = {}
    changed = []
    for line, match in zip(lines, found):
        if match:
            number = len(labels) + 1
            words = match["label"].split()
            labels[number] = "".join(words) if short else re.sub(
                rf"{_LABEL_YEAR}$", r", \g<year>", " ".join(words))
            line = f"{number}. {line[match.end():]}"
        changed.append(line)
    return changed, labels


def _usual_numbers(lines: list[str], begin: int = 1) -> list[str]:
    """Return the lines of a list with the numbers of its entries as "1. ".

    Parameters
    ----------
    lines: list[str]
        The list's lines below its heading.
    begin: int, optional
        The number of its first entry. Defaults to 1.

    Returns
    -------
    list[str]
        "1. Smith" for "(1) Smith", "1 Smith", "1Smith" and "1.Smith", and
        "1." for a "1" that stands alone, when the list begins with such a
        number and goes on with the next ones. A number may be missing
        (``_NUMBER_STEP_MAX``) if it stands nowhere below. All other lines
        are as they were: "12 June 2019" can be a part of an entry, and a
        number alone can be one of a page.

    """

    first = _first_line(lines)
    if _ENTRY_START.match(first):
        return lines
    for pattern in _OTHER_NUMBERS:
        numbers = [
            int(match[1]) if (match := pattern.match(line)) else 0
            for line in lines
        ]
        changed, last = list(lines), begin - 1
        for index, number in enumerate(numbers):
            # The number of a page also stands in front of its entry.
            alone = lines[index].strip().isdigit()
            if last < number <= last + _NUMBER_STEP_MAX and not (
                set(range(last + 1, number + alone))
                & set(numbers[index + 1:])
            ):
                rest = pattern.sub("", lines[index], count=1)
                changed[index] = f"{number}. {rest}"
                last = number
            if last < begin and lines[index] == first:
                break  # The list does not begin with such a number.
        if last > begin:
            return changed
    return lines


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

    joined: list[str] = []
    for line in lines:
        # An address can have a space in it: "doi. org/10.1101/".
        if joined and not _BROKEN_URL.search("".join(joined[-3:])):
            joined.append(" ")
        joined.append(line.strip())
    return "".join(joined)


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
        (``_SPACING_ACCENT``) and "r¨o" written "rö" (``_ACCENT_FIRST``), in
        composed form.

    """

    def joined(letter: str, accent: str) -> str:
        """Return a letter with its accent.

        Parameters
        ----------
        letter: str
            The letter. "ı", which PDFs print below an accent, is an "i".
        accent: str
            The accent as a character of its own.

        Returns
        -------
        str
            The accented letter, composed.

        """

        return unicodedata.normalize(
            "NFC", letter.replace("ı", "i") + _COMBINING[accent]
        )

    line = _ACCENT_FIRST.sub(lambda match: "".join(
        map(joined, match[0][1::2], match[0][::2])
    ), line)
    return _SPACING_ACCENT.sub(lambda match: joined(match[1], match[2]), line)


def _line_numbers(lines: Sequence[str]) -> set[int]:
    """Return the places of the numbers that count the lines of a draft.

    Parameters
    ----------
    lines: Sequence[str]
        The reference list's lines.

    Returns
    -------
    set[int]
        The indices of numbers that stand alone, at least three in a row.
        Each is larger than the one before by as many as lines of text stand
        between the two: "44" / "Wind, 4, 111–120." / "45" / "Cole, R." /
        "46", or every fifth line.

    """

    found: set[int] = set()
    row: list[int] = []
    last = texts = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        if not _LINE_NUMBER.match(line):
            texts += 1
            continue
        number = int(line)
        if number - last != texts:
            row = []
        row.append(index)
        if len(row) >= _LINE_NUMBERS_MIN:
            found.update(row[-_LINE_NUMBERS_MIN:])
        last, texts = number, 0
    return found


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
        entry number. One with a full stop is the page of an article when
        a journal, its volume and the year stand before it ("Nat. Phys. 7
        (2011)" / "527."); other numbers printed alone with a full stop
        ("6.") in a two-column list are kept. The number of a line in a draft
        is left out where it would be joined.

    """

    joined: list[str] = []
    counted = _line_numbers(lines)
    for index, line in enumerate(lines):
        while joined and not joined[-1].strip() and _DIGITS_LINE.match(line):
            joined.pop()  # An empty line before a number says nothing.
        if index in counted and joined and any(
            unfinished.search(joined[-1]) for unfinished in (
                _OPEN_VOLUME, _OPEN_RANGE, _SHORT_PMID, _BROKEN_URL)
        ):
            continue
        if joined and (
            _PAGE_LINE.match(line) and _OPEN_PAGE.search(joined[-1])
            or _DIGITS_LINE.match(line) and _OPEN_VOLUME.search(joined[-1])
        ):
            joined[-1] = f"{joined[-1].rstrip()} {line.strip()}"
        elif joined and (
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
    if any(chunk.pdf_extraction is not None for chunk in passages):
        return _with_list(
            _by_columns(passages, furniture, file, cached_pdf),
            joined, joined)
    text = pdf_text(file) if file is not None else ""
    native = text.split("\f")
    cached = (
        authors_text(cached_pdf.text).split("\f") if cached_pdf else []
    )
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
        return _with_list("\n\f\n".join(pages), "\n".join(cached), joined)
    return _with_list(text, joined, joined)


def _by_columns(
    passages: Sequence[Chunk], furniture: Mapping[int, set[str]],
    file: Path | bytes | None, cached_pdf: SourceFile | None,
) -> str:
    """Return the text of the indexed pages by columns.

    Parameters
    ----------
    passages: Sequence[Chunk]
        The paper's passages, in order, with their physical pages.
    furniture: Mapping[int, set[str]]
        The lines that are no text, by page (``_reference_parts``).
    file: pathlib.Path | bytes | None
        The paper on disk, or None.
    cached_pdf: SourceFile | None
        Accepted indexed representation with physical page metadata.

    Returns
    -------
    str
        The pages in order, with a form feed on a line between them. A page
        whose lines are not those of the passages is the indexed one.

    """

    text = pdf_text(file) if file is not None else ""
    native = text.split("\f")
    cached = (
        authors_text(cached_pdf.text).split("\f") if cached_pdf else []
    )
    # Recover layout only on pages actually represented by the index.
    indexed: dict[int, list[Chunk]] = {}
    for chunk in passages:
        if chunk.pdf_extraction is not None:
            indexed.setdefault(chunk.pdf_extraction.page, []).append(chunk)
    pages = []
    for number, chunks in sorted(indexed.items()):
        page_text = joined_text(chunks)
        method = chunks[0].pdf_extraction.method
        if method == "native" and text and number <= len(native):
            preferred = native[number - 1]
        elif number <= len(cached):
            preferred = cached[number - 1]
        else:
            preferred = page_text
        # The physical page number is not sufficient when the
        # cached or alternate extraction contains different text.
        if method == "native":
            matches = _layout_lines(preferred) == _layout_lines(page_text)
        else:
            # The accepted OCR order is part of the indexed text.
            matches = " ".join(preferred.split()) == " ".join(
                page_text.split())
        pages.append(_mask_page_lines(
            preferred if matches else page_text, furniture.get(number, set()),
        ))
    return "\n\f\n".join(pages)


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
        if line.strip() and not _PAPERS.PAGE_NUMBER.match(line)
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
                     if any(words.search(text) for words in _HEADINGS)), "")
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
    for number, lines in _running_lines(pages).items():
        furniture.setdefault(number, set()).update(lines)

    return [
        (dropped, _mask_page_lines(
            kept, furniture.get(chunk.pdf_extraction.page, set()),
        ))
        for chunk, (dropped, kept) in zip(passages, parts)
    ], furniture


def _running_lines(
    pages: Mapping[int, Sequence[str]],
) -> dict[int, set[str]]:
    """Return the heads and feet that the pages of a paper have in common.

    Parameters
    ----------
    pages: Mapping[int, Sequence[str]]
        The text of each page, in pieces.

    Returns
    -------
    dict[int, set[str]]
        For each page, those of its first and last lines that stand on at
        least three pages, or on both of two, also with a number at the
        beginning or the end that counts the pages: "Smith (2020). Kites. 5",
        and then "Smith (2020). Kites. 6", which is no reference. Other
        numbers are those of references: "[PubMed: 18723035]". The heading
        of a list counts if the page before has it as well: some papers
        print it on each page of the list, and the first one is the heading.

    """

    edges: dict[int, dict[str, list[tuple[str, int]]]] = {}
    for number, pieces in pages.items():
        lines = [line.strip() for line in "\n".join(pieces).splitlines()
                 if line.strip()]
        edges[number] = {
            # The same words, and how far a number is from that of the page.
            line: [(line, 0), *(
                (words, int(match[1] or match[2]) - number)
                for match in _EDGE_NUMBER.finditer(line))]
            for line in (*lines[:_EDGE_LINES], *lines[-_EDGE_LINES:])
            if len(words := _EDGE_NUMBER.sub("", line)) >= _EDGE_CHARACTERS
        }
    found = Counter(chain.from_iterable(
        set(chain.from_iterable(lines.values())) for lines in edges.values()))
    least = max(2, min(_RUNNING_PAGES, len(pages)))
    return {
        number: {
            line for line, signs in lines.items()
            if (line in edges.get(number - 1, ()) if any(
                heading.match(line) for heading in _HEADINGS)
                else any(found[sign] >= least for sign in signs))
        } for number, lines in edges.items()
    }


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
    columns of a page (reference 1-4, then 23-28, then 5 ...). Here each
    column of a page with two or three of the same width (``_columns``) is
    read from top to bottom, and then the next one. Lines over several
    columns stand in the one where they begin. The pieces of a printed line
    stay together, and so do those at the same height, such as a number apart
    from its reference. Other pages keep the order of ``pdfminer.six``.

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
        from kilin.sources.extensions._pdf_tables import read_texts

        pages, _ = read_texts(file)
    except Exception:  # Unreadable PDF: the caller uses the passages.
        return ""

    texts: list[str] = []
    for page in pages:
        lines: list[_PrintedLine] = []
        for text_box in page.boxes:
            for index, (box, text) in enumerate(text_box.lines):
                # A piece below the middle of the line begins the next one.
                if index and (box.y0 + box.y1) / 2 >= lines[-1].bottom:
                    lines[-1].right = max(lines[-1].right, box.x1)
                    lines[-1].pieces.append(text)
                else:
                    lines.append(_PrintedLine(
                        box.x0, box.x1, box.y0, box.y1, [text]))
        # As in the passages, with which these lines are compared.
        texts.append(_readable_signs("\n".join(
            text.rstrip("\r\n")
            for line in _in_columns(lines) for text in line.pieces
        )))

    return "\f".join(texts)


@dataclass(slots=True)
class _PrintedLine:
    """One printed line of a page.

    Attributes
    ----------
    left, right: float
        Where it begins and ends.
    bottom, top: float
        The height of its first piece.
    pieces: list[str]
        Its texts, from left to right.

    """

    left: float
    right: float
    bottom: float
    top: float
    pieces: list[str]


def _in_columns(lines: list[_PrintedLine]) -> list[_PrintedLine]:
    """Return the lines of a page, one column after the other.

    Parameters
    ----------
    lines: list[_PrintedLine]
        The lines in the order of the file.

    Returns
    -------
    list[_PrintedLine]
        The same lines. Those at the same height of a column, such as a
        number and the reference beside it, stand from left to right.

    """

    edges = _columns(lines)
    if not edges:
        return lines
    columns = [[
        line for line in lines
        if sum(line.left >= edge for edge in edges) == column
    ] for column in range(len(edges) + 1)]
    top = _list_top(columns)
    ordered: list[_PrintedLine] = []
    for below, column in product((False, True), columns):
        level: list[_PrintedLine] = []
        for line in sorted((
            line for line in column if (line.bottom < top) == below
        ), key=lambda line: -line.top):
            if level and (line.bottom + line.top) / 2 < level[0].bottom:
                ordered += sorted(level, key=lambda line: line.left)
                level = []
            level.append(line)
        ordered += sorted(level, key=lambda line: line.left)
    return ordered


def _list_top(columns: Sequence[Sequence[_PrintedLine]]) -> float:
    """Return the height at which a list begins in all columns of a page.

    Parameters
    ----------
    columns: Sequence[Sequence[_PrintedLine]]
        The lines of each column.

    Returns
    -------
    float
        The top of a heading such as "References" with a free space above
        it that goes through all columns: the text ends above it in each of
        them, and the list goes on below it. 0 if there is none.

    """

    for heading in chain.from_iterable(columns):
        if not any(words.fullmatch("".join(heading.pieces))
                   for words in _HEADINGS):
            continue
        above = [[line.bottom for line in column
                  if line.bottom >= heading.top] for column in columns]
        below = [[line.top for line in column
                  if line.bottom < heading.top] for column in columns]
        if all(above) and all(below) and (
                min(map(min, above)) - max(map(max, below))
                >= heading.top - heading.bottom):
            return heading.top
    return 0


def _columns(lines: Sequence[_PrintedLine]) -> list[float]:
    """Return where the columns of a page begin, without the first.

    Parameters
    ----------
    lines: Sequence[_PrintedLine]
        The lines of the page.

    Returns
    -------
    list[float]
        One or two positions for two or three columns of the same width, by
        the number with fewer lines that go over the space between them. The
        text is divided, not the page, because its margins can differ. Empty
        when few lines begin a column, or many go over the space.

    """

    if not lines:
        return []
    # The few lines that reach farther can be a mark at the edge of the page.
    few = len(lines) // 20
    left = sorted(line.left for line in lines)[few]
    right = sorted(line.right for line in lines)[-1 - few]
    slack = _EDGE_SLACK * (right - left)
    found = []
    for count in (2, 3):
        width = (right - left) / count
        edges = [left + number * width for number in range(count)]
        across = sum(any(
            line.left < edge - slack and line.right > edge + slack
            for edge in edges[1:]) for line in lines)
        begin = min(
            sum(-slack <= line.left - edge <= _INDENT_MAX * width
                for line in lines) for edge in edges)
        if across <= _ACROSS_MAX * len(lines) and (
                begin >= _COLUMN_SHARE * len(lines)):
            found.append((across, [edge - slack for edge in edges[1:]]))
    return min(found, key=lambda item: item[0], default=(0, []))[1]
