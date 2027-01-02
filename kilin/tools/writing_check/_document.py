"""Read a document into sections and paragraphs of prose.

Private to ``writing_check``. The checker works one paragraph at a time
and reports each finding with its section and line, so a document is read
from its source file into:

1. **Sections**: each heading with its level, its number ("2.3", from
   standard LaTeX counters or a numbered Markdown title) and its line
   range, subsections included. A LaTeX ``abstract`` environment is a
   section.
2. **Paragraphs**: runs of prose lines, with their source text, their
   readable text (``_shared.latex_text`` for LaTeX; Markdown links and
   emphasis reduced to words), their line range, and their position in
   their section.

Lines that are not prose are left out: LaTeX setup, math and float
environments (a float's ``\\caption`` is read), verbatim and code, Markdown
code fences, and the rows of tables. Caption paragraphs are marked in every
format. A paragraph ends at a blank line, a heading, a list item, or a line
that prints nothing. Plain text has paragraphs and no sections. A PDF's text
has sections from the headings found in it (numbered in order, or usual
names such as "Methods"); a sentence the layout cut with a blank line is
one paragraph again (on the same page only), and words broken at a line
end are rejoined.

Key Features
------------

- **Source lines kept**

    Every paragraph keeps the lines it came from, so findings point at
    the file.

- **Section numbers as printed**

    A standard inferred "Section 2.3" may differ when custom LaTeX
    counter commands or macros change printed numbering.

Module Structure
----------------

- ``Section``, ``Paragraph`` and ``Document``

    The parts of a document.

- ``read_document``

    Read a ``.tex``, ``.md`` or ``.txt`` source into sections and
    paragraphs.

Examples
--------
>>> from pathlib import Path
>>> from kilin.tools.writing_check._document import read_document
>>> document = read_document(Path("notes.md"), "# Results\\n\\nIt works.\\n")
>>> [(p.section, p.text) for p in document.paragraphs]
[(0, 'It works.')]

"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Final

from kilin.sources import SourceFile
from kilin.sources._extraction import (
    PdfPageExtraction, _validate_page_records,
)
from kilin.sources._tables import find_tables
from kilin.sources.pdf_marks import authors_text
from kilin.sources.extensions.sources_md import markdown_headings
from kilin.sources.extensions.sources_tex import latex_headings
from kilin.tools._shared.latex_text import (
    LATEX_COMMENT,
    NOT_CITING,
    own_commands,
    readable_latex,
)
from .languages import DOCUMENTS as _PAPER

__all__ = [
    "Document",
    "Paragraph",
    "Section",
    "read_document",
]

# File types read as LaTeX and as Markdown. All others are plain text.
LATEX_SUFFIXES: Final[frozenset[str]] = frozenset({".tex"})
MARKDOWN_SUFFIXES: Final[frozenset[str]] = frozenset({".md", ".markdown"})

# LaTeX environments whose content is not prose to check.
_SKIPPED: Final[frozenset[str]] = frozenset({
    "equation", "equation*", "align", "align*", "gather", "gather*",
    "multline", "multline*", "eqnarray", "eqnarray*", "displaymath",
    "math", "figure", "figure*", "table", "table*", "tabular", "tabular*",
    "tabularx", "longtable", "verbatim", "verbatim*", "Verbatim",
    "lstlisting", "minted", "comment", "thebibliography", "tikzpicture",
    "algorithm", "algorithmic", "wrapfigure", "subfigure",
})
_BEGIN: Final[re.Pattern[str]] = re.compile(r"\\begin\s*\{([^{}]+)\}")
_END: Final[re.Pattern[str]] = re.compile(r"\\end\s*\{([^{}]+)\}")
_DISPLAY_OPEN: Final[re.Pattern[str]] = re.compile(r"^\s*(\\\[|\$\$)")
_DISPLAY_CLOSE: Final[re.Pattern[str]] = re.compile(r"(\\\]|\$\$)\s*$")
_ITEM: Final[re.Pattern[str]] = re.compile(r"^\s*\\item\b")
_SECTIONING: Final[re.Pattern[str]] = re.compile(
    r"^\s*\\(?:part|chapter|section|subsection|subsubsection)(?![A-Za-z])"
)
_ABSTRACT_BEGIN: Final[re.Pattern[str]] = re.compile(
    r"^\s*\\begin\s*\{abstract\}"
)
# Markdown lines that are not prose, and list items.
_FENCE: Final[re.Pattern[str]] = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_TABLE_ROW: Final[re.Pattern[str]] = re.compile(r"^\s*\|")
_MARKDOWN_ITEM: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:[-*+]|\d+[.)])\s+"
)
_LINK: Final[re.Pattern[str]] = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_EMPHASIS: Final[re.Pattern[str]] = re.compile(r"(\*{1,3}|_{1,3}|`)")
# Words a PDF's layout breaks at a line end: a hyphenated word
# ("analy-" / "sis"), and a URL cut at the column edge
# ("https://example.org/sof" / "tware/page").
_LINE_HYPHEN: Final[re.Pattern[str]] = re.compile(r"[^\W\d_]+-$")
_LINE_URL: Final[re.Pattern[str]] = re.compile(r"(?:https?://|www\.)\S*$")
_HYPHENATED_WORD: Final[re.Pattern[str]] = re.compile(
    r"[^\W\d_]+-[^\W\d_]+"
)
# Skipped environments with literal text: a "\\caption" in them is not a
# caption.
_LITERAL: Final[frozenset[str]] = frozenset({
    "verbatim", "verbatim*", "Verbatim", "lstlisting", "minted", "comment",
})
# The caption command up to the opening brace of its argument.
_CAPTION_COMMAND: Final[re.Pattern[str]] = re.compile(
    r"\\caption\*?\s*(?:\[[^\]]*\])?\s*\{"
)
# The keywords of a LaTeX article, as an environment or a command.
_LATEX_KEYWORDS: Final[re.Pattern[str]] = re.compile(
    r"\\begin\s*\{(?P<name>keywords?|IEEEkeywords)\}.*?"
    r"\\end\s*\{(?P=name)\}"
    r"|\\keywords?\s*\{(?:[^{}]|\{[^{}]*\})*\}", re.DOTALL
)
# The end of a PDF paragraph cut mid-sentence ("for the new"), not a page
# header ending in a number ("Journal 12 (2024) 1234").
_UNFINISHED: Final[re.Pattern[str]] = re.compile(r"(?:[^\W\d_]|[,;-])$")
# A PDF's headings, found in its text: a short paragraph, either numbered
# in order ("2. Methods", "2.1. Data") or a usual heading name, letters
# possibly spaced ("A B S T R A C T").
_PDF_HEADING_WORDS: Final[int] = 12
_SPACED_LETTER: Final[re.Pattern[str]] = re.compile(r"\b(\w) (?=\w\b)")
# A heading title that starts with its number ("2.3 Data").
_NUMBERED_TITLE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(\d+(?:\.\d+)*)\.?\s+"
)


@dataclass(frozen=True, slots=True)
class Section:
    """One heading of a document and the lines under it.

    Attributes
    ----------
    title: str
        The heading as plain words.
    number: str
        The number the reader sees ("2.3"), or ``""``.
    level: int
        Nesting level; smaller is higher (a LaTeX ``\\section`` is 1, a
        Markdown ``##`` is 2).
    start_line: int
        The heading's line, one-based.
    end_line: int
        The last line before the next heading of the same or a higher
        level: subsections are inside their section.

    """

    title: str
    number: str
    level: int
    start_line: int
    end_line: int


@dataclass(frozen=True, slots=True)
class Paragraph:
    """One paragraph of prose.

    Attributes
    ----------
    section: int | None
        Index of the innermost section holding it, or None before the
        first heading.
    position: int
        Its position among the paragraphs of that section (subsections
        not counted), from one.
    start_line: int
        First source line, one-based.
    end_line: int
        Last source line.
    source: str
        The source lines as written.
    text: str
        Its readable text on one line: LaTeX reduced to what it prints,
        citations as "[cite]", Markdown links and emphasis as words.
    pdf_extraction: PdfPageExtraction | None
        The page of a PDF, and how its text was read; None otherwise.
    page_line_offset: int
        Lines of the pages before, which the line numbers of a PDF count
        too. Without them, the numbers are those of the page.
    caption: bool
        Whether it is a figure or table caption (a LaTeX ``\\caption``, or
        a paragraph starting "Fig. 1.", "Table 2:" in other files).
    keywords: bool
        Whether it is a list of keywords (an environment or a command of
        LaTeX, or a paragraph starting "Keywords:").

    """

    section: int | None
    position: int
    start_line: int
    end_line: int
    source: str
    text: str
    pdf_extraction: PdfPageExtraction | None = None
    page_line_offset: int = 0
    caption: bool = False
    keywords: bool = False


@dataclass(frozen=True, slots=True)
class Document:
    """A document read into sections and paragraphs.

    Attributes
    ----------
    path: pathlib.Path
        The document's path, as indexed.
    sections: tuple[Section, ...]
        Its headings, in order.
    paragraphs: tuple[Paragraph, ...]
        Its paragraphs of prose, in order.
    others: tuple[str, ...]
        Its lines that are not prose, as written, such as the rows of
        tables; LaTeX without its comments. None for a PDF, where every line
        is read as prose.

    """

    path: Path
    sections: tuple[Section, ...]
    paragraphs: tuple[Paragraph, ...]
    others: tuple[str, ...] = ()


def read_document(path: Path, text: str) -> Document:
    """Read a source file into sections and paragraphs.

    Parameters
    ----------
    path: pathlib.Path
        The document's path; its suffix chooses how it is read.
    text: str
        Its content.

    Returns
    -------
    Document
        Sections and paragraphs. A suffix that is not LaTeX or Markdown
        is read as plain text: paragraphs separated by blank lines, no
        sections.

    """

    lines = text.splitlines()
    suffix = path.suffix.lower()
    captions: frozenset[int] | None = None  # Caption lines, in LaTeX.
    keywords: set[int] = set()  # Lines with keywords, in LaTeX.
    if suffix in LATEX_SUFFIXES:
        sections, prose, captions = _latex(text, lines)
        for found in _LATEX_KEYWORDS.finditer(text):
            first = text.count("\n", 0, found.start()) + 1
            keywords.update(range(first, first + found[0].count("\n") + 1))
    elif suffix in MARKDOWN_SUFFIXES:
        sections, prose = _markdown(lines)
    else:
        sections, prose = [], _plain_lines(lines)
    paragraphs = tuple(
        replace(paragraph, caption=bool(
            paragraph.start_line in captions if captions is not None
            else _PAPER.CAPTION.match(paragraph.text)
        ), keywords=bool(
            paragraph.start_line in keywords
            or _PAPER.KEYWORDS.match(paragraph.text)
        ))
        for paragraph in _paragraphs(prose, sections, lines)
    )
    others = tuple(
        line if captions is None else LATEX_COMMENT.sub("", line)
        for number, line in enumerate(lines, start=1)
        if not prose.get(number)
    )
    return Document(path, tuple(sections), paragraphs, others)


def _read_pdf_document(source: SourceFile) -> Document:
    """Read a PDF into sections and paragraphs, page by page.

    Parameters
    ----------
    source: SourceFile
        The text of the PDF as it was indexed, with its pages.

    Returns
    -------
    Document
        Paragraphs that never go over the end of a page. Their line numbers
        count through all pages.

    Notes
    -----
    The end of a page counts as one line, so that each line of the document
    has its own number, and "rephrase line 75" means one place. Evidence
    names the page and the line on it instead (``page_line_offset``).

    """

    _validate_page_records(source.text, source.pdf_pages)
    # Hyphenated words the PDF writes within a line ("long-term"), so a
    # line break after their hyphen keeps it.
    hyphenated = frozenset(
        word.casefold() for word in _HYPHENATED_WORD.findall(source.text)
    )
    paragraphs = []
    offset = 0
    pages = authors_text(source.text).split("\f")
    for page, metadata in zip(pages, source.pdf_pages):
        parsed = read_document(source.path.with_suffix(".txt"), page)
        for paragraph in _joined_on_page(parsed.paragraphs, page):
            paragraphs.append(replace(
                paragraph, position=len(paragraphs) + 1,
                start_line=paragraph.start_line + offset,
                end_line=paragraph.end_line + offset,
                text=_pdf_text(paragraph.source, hyphenated),
                pdf_extraction=metadata, page_line_offset=offset,
            ))
        offset += len(page.splitlines()) + 1
    sections, prose = _pdf_sections(paragraphs, offset)
    return Document(source.path, tuple(sections), tuple(prose))


def _joined_on_page(
    paragraphs: tuple[Paragraph, ...], page: str
) -> list[Paragraph]:
    """Return one page's paragraphs with sentences cut by a blank line joined.

    Parameters
    ----------
    paragraphs: tuple[Paragraph, ...]
        The page's paragraphs, read as plain text.
    page: str
        The page's text.

    Returns
    -------
    list[Paragraph]
        The paragraphs, each joined with the next when it ends mid-sentence
        (``_UNFINISHED``: a letter, comma, semicolon or hyphen) and the
        next starts with a small letter: a PDF's layout can put a blank
        line inside a sentence ("• Setup: creates the folder for the" /
        "project."). Paragraphs on different pages are never joined.

    """

    lines = page.splitlines()
    joined: list[Paragraph] = []
    for paragraph in paragraphs:
        if (
            joined and paragraph.text[:1].islower()
            and _UNFINISHED.search(joined[-1].text)
        ):
            first = joined[-1]
            joined[-1] = replace(
                first, end_line=paragraph.end_line,
                source="\n".join(lines[first.start_line - 1:
                                       paragraph.end_line]),
                text=f"{first.text} {paragraph.text}",
            )
        else:
            joined.append(paragraph)
    return joined


def _pdf_sections(
    paragraphs: list[Paragraph], last: int
) -> tuple[list[Section], list[Paragraph]]:
    """Return a PDF's sections from its headings, and its other paragraphs.

    Parameters
    ----------
    paragraphs: list[Paragraph]
        The PDF's paragraphs, headings included.
    last: int
        The last line.

    Returns
    -------
    tuple[list[Section], list[Paragraph]]
        Sections from the paragraphs that are headings (``_PDF_HEADING_*``;
        numbered ones only when at least two follow in order, so a lone
        "1 Signal" in a figure is not one), and the remaining
        paragraphs with their section and position in it.

    """

    named, numbered = [], []
    previous: tuple[int, ...] = ()
    for index, paragraph in enumerate(paragraphs):
        text = " ".join(_SPACED_LETTER.sub(r"\1", paragraph.text).split())
        if len(text.split()) > _PDF_HEADING_WORDS or text.endswith(
            (".", ",", ";")
        ):
            continue
        number = _NUMBERED_TITLE.match(text)
        if number:
            parts = tuple(int(part) for part in number.group(1).split("."))
            title = text[number.end():]
            if title[:1].isupper() and _follows(previous, parts):
                numbered.append((index, len(parts), title, number.group(1)))
                previous = parts
        elif text.strip(" :").casefold() in _PAPER.PDF_HEADING_NAMES:
            title = text.strip(" :")
            named.append((index, 1, title.capitalize() if title.isupper()
                          else title, ""))
    headings = sorted(named + (numbered if len(numbered) > 1 else []))
    sections = _sections([
        (paragraphs[index].start_line, level, title, number)
        for index, level, title, number in headings
    ], last)
    skipped = {index for index, _, _, _ in headings}
    prose = []
    counts: dict[int | None, int] = {}
    for index, paragraph in enumerate(paragraphs):
        if index in skipped:
            continue
        section = _innermost(sections, paragraph.start_line)
        counts[section] = counts.get(section, 0) + 1
        prose.append(replace(
            paragraph, section=section, position=counts[section]
        ))
    return sections, prose


def _follows(previous: tuple[int, ...], number: tuple[int, ...]) -> bool:
    """Whether a heading number follows the one before in order.

    Parameters
    ----------
    previous: tuple[int, ...]
        The last heading number, ``()`` before the first.
    number: tuple[int, ...]
        This heading's number.

    Returns
    -------
    bool
        True for the first subsection ("2" then "2.1"), the next heading
        at the same or a higher level ("2.1" then "2.2" or "3"), and "1"
        as the first number.

    """

    if number == previous + (1,):
        return True
    depth = len(number)
    return (
        0 < depth <= len(previous)
        and number[:-1] == previous[:depth - 1]
        and number[-1] == previous[depth - 1] + 1
    )


def _pdf_text(source: str, hyphenated: frozenset[str]) -> str:
    """Return a PDF paragraph's text with words broken by lines rejoined.

    Parameters
    ----------
    source: str
        The paragraph's extracted lines.
    hyphenated: frozenset[str]
        Hyphenated words the document writes within a line, case-folded.

    Returns
    -------
    str
        Its lines on one line. A word hyphenated at a line end is joined
        ("analy-" and "sis" give "analysis"), keeping its hyphen when
        the document writes it with one elsewhere ("long-term") or the
        word has a hyphen before the break ("region-of-interest"); a URL
        cut at a line end is joined to the next line when that line goes
        on with a path ("tware/page").

    """

    text = ""
    for line in source.splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        first = line.split(" ", 1)[0]
        broken = _LINE_HYPHEN.search(text)
        if broken and first[:1].islower():
            word = broken.group(0) + first.rstrip(".,;:)")
            # "region-of-" / "interest": a word already hyphenated before
            # the break keeps the hyphen.
            compound = "-" in text.rsplit(" ", 1)[-1][:-1]
            if not compound and word.casefold() not in hyphenated:
                text = text[:-1]
            text += line
        elif (_LINE_URL.search(text) and "/" in first
              and not _LINE_URL.match(first)):
            text += line
        else:
            text += f" {line}" if text else line
    return text


def _latex(
    text: str, lines: list[str]
) -> tuple[list[Section], dict[int, str], frozenset[int]]:
    """Return a LaTeX document's sections and readable prose lines.

    Parameters
    ----------
    text: str
        LaTeX source.
    lines: list[str]
        Its lines.

    Returns
    -------
    tuple[list[Section], dict[int, str], frozenset[int]]
        Sections (the abstract environment included); the readable text
        of each prose line by line number, a float's ``\\caption``
        included (lines that are not prose are absent; a line that breaks
        a paragraph without being prose, such as a heading, ``\\item`` or
        a command printing nothing, maps to ``""``); and the lines with
        caption text.

    """

    commands = own_commands(text)
    first, last, headings = latex_headings(text)
    marks = [
        (heading.line, heading.level, heading.title, heading.number)
        for heading in headings
    ]
    prose: dict[int, str] = {}
    captions: set[int] = set()
    skipped: str | None = None
    caption = 0  # Open braces of a float's \caption argument.
    display = False
    for number in range(first, last + 1):
        line = lines[number - 1]
        code = LATEX_COMMENT.sub("", line)
        if skipped is not None:
            part = ""
            if skipped not in _LITERAL:
                part, caption = _caption_part(code, caption)
            if not caption and any(
                name == skipped for name in _END.findall(code)
            ):
                skipped = None
            prose[number] = (
                _latex_line(part, commands).strip() if part else ""
            )
            if prose[number]:
                captions.add(number)
            continue
        if display:
            if _DISPLAY_CLOSE.search(code):
                display = False
            prose[number] = ""
            continue
        opened = [name for name in _BEGIN.findall(code) if name in _SKIPPED]
        if opened:
            if opened[-1] not in _END.findall(code):
                skipped = opened[-1]
            prose[number] = ""
            continue
        opening_math = _DISPLAY_OPEN.match(code)
        if opening_math is not None:
            if not _DISPLAY_CLOSE.search(code[opening_math.end():]):
                display = True
            prose[number] = ""
            continue
        if _ABSTRACT_BEGIN.match(code):
            marks.append((number, 1, "Abstract", ""))
        if not code.strip():
            if line.strip():
                continue  # A comment line does not break a paragraph.
            prose[number] = ""
            continue
        if _SECTIONING.match(code) or _ITEM.match(code):
            readable = (
                "" if _SECTIONING.match(code) else _latex_line(code, commands)
            )
            prose[number] = ""
            if readable.strip():
                prose[number] = "\0" + readable.strip()
            continue
        prose[number] = _latex_line(code, commands)
    marks.sort()
    return _sections(marks, last), prose, frozenset(captions)


def _caption_part(code: str, depth: int) -> tuple[str, int]:
    """Return the part of a float's line inside its ``\\caption`` argument.

    Parameters
    ----------
    code: str
        One line of a float, comments removed.
    depth: int
        Open braces of the caption argument before the line; ``0`` when
        no caption is open.

    Returns
    -------
    tuple[str, int]
        The caption's source on this line (from after ``\\caption{`` when
        it starts here, up to its closing brace), and the open braces after
        the line.

    """

    start = 0
    if not depth:
        opened = _CAPTION_COMMAND.search(code)
        if opened is None:
            return "", 0
        start, depth = opened.end(), 1
    position = start
    while position < len(code):
        character = code[position]
        if character == "\\":
            position += 2
            continue
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if not depth:
                return code[start:position], 0
        position += 1
    return code[start:], depth


def _latex_line(line: str, commands: dict[str, str]) -> str:
    """Return one LaTeX line as readable text, citations as "[cite]".

    Parameters
    ----------
    line: str
        One line.
    commands: dict[str, str]
        The commands that the file defines (``own_commands``).

    Returns
    -------
    str
        Its readable text (``readable_latex``); ``\\citeauthor`` and
        similar commands as "[author]" or "[year]", ``\\nocite`` removed.

    """

    def cite(match: re.Match[str]) -> str:
        """Return the placeholder of one citation command.

        Parameters
        ----------
        match: re.Match[str]
            The citation command.

        Returns
        -------
        str
            The text the paragraph shows in its place.

        """

        name = match["name"].lower()
        if name == "nocite":
            return ""
        if name in NOT_CITING:
            return "[author]" if "author" in name else "[year]"
        return "[cite]"

    return readable_latex(line, cite, commands)


def _markdown(lines: list[str]) -> tuple[list[Section], dict[int, str]]:
    """Return Markdown sections and readable prose lines.

    Parameters
    ----------
    lines: list[str]
        Markdown lines.

    Returns
    -------
    tuple[list[Section], dict[int, str]]
        Sections from the ATX headings (numbered when the title starts
        with a number), and the readable text of each prose line; code
        fences and table rows are not prose.

    """

    headings = markdown_headings(lines)
    rows = _table_lines(lines)
    marks = []
    for line, level, title in headings:
        numbered = _NUMBERED_TITLE.match(title)
        marks.append((
            line, level,
            title[numbered.end():] if numbered else title,
            numbered.group(1) if numbered else "",
        ))
    heading_lines = {line for line, _, _ in headings}
    prose: dict[int, str] = {}
    fence: str | None = None
    for number, line in enumerate(lines, start=1):
        opening = _FENCE.match(line)
        if fence is not None:
            if (
                opening and opening.group(1)[0] == fence[0]
                and len(opening.group(1)) >= len(fence)
                and not line[opening.end():].strip()
            ):
                fence = None
            prose[number] = ""
            continue
        if opening:
            fence = opening.group(1)
            prose[number] = ""
            continue
        if (
            number in heading_lines or number in rows
            or _TABLE_ROW.match(line)
        ):
            prose[number] = ""
            continue
        text = line.lstrip("> ").rstrip()
        item = _MARKDOWN_ITEM.match(text)
        if item:
            text = "\0" + text[item.end():]
        text = _LINK.sub(r"\1", text)
        prose[number] = _EMPHASIS.sub("", text)
    return _sections(marks, len(lines)), prose


def _plain_lines(lines: list[str]) -> dict[int, str]:
    """Return plain-text lines as prose.

    Parameters
    ----------
    lines: list[str]
        Text lines.

    Returns
    -------
    dict[int, str]
        Each line by number, stripped of trailing space. The rows of a table
        are not prose.

    """

    rows = _table_lines(lines)
    return {
        number: "" if number in rows else line.rstrip()
        for number, line in enumerate(lines, start=1)
    }


def _table_lines(lines: list[str]) -> set[int]:
    """Return the numbers of the lines that belong to tables.

    Parameters
    ----------
    lines: list[str]
        Lines of Markdown or plain text, without line ends.

    Returns
    -------
    set[int]
        One-based numbers of rows, and of the shortened caption above a
        further part of a long table.

    """

    text = "\n".join(lines)
    found = set()
    for table in find_tables(text):
        first = text.count("\n", 0, table.start) + 1
        last = text.count("\n", 0, table.rows[-1].start) + 1
        found.update(range(first, last + 1))
    return found


def _sections(
    marks: list[tuple[int, int, str, str]], last: int
) -> list[Section]:
    """Return sections from headings, each up to the next one at its level.

    Parameters
    ----------
    marks: list[tuple[int, int, str, str]]
        Line, level, title and number of each heading, in line order.
    last: int
        The document's last line.

    Returns
    -------
    list[Section]
        One section per heading; each ends before the next heading of the
        same or a higher level, or at ``last``.

    """

    sections = []
    for index, (line, level, title, number) in enumerate(marks):
        end = last
        for later, later_level, _, _ in marks[index + 1:]:
            if later_level <= level:
                end = later - 1
                break
        sections.append(Section(title, number, level, line, end))
    return sections


def _paragraphs(
    prose: dict[int, str], sections: list[Section], lines: list[str]
) -> tuple[Paragraph, ...]:
    """Group prose lines into paragraphs.

    Parameters
    ----------
    prose: dict[int, str]
        Readable text by line number: ``""`` breaks a paragraph, a text
        starting with ``"\\0"`` starts a new one (a list item), and an
        absent line is ignored.
    sections: list[Section]
        The document's sections.
    lines: list[str]
        Source lines.

    Returns
    -------
    tuple[Paragraph, ...]
        Paragraphs in order, each with its innermost section and its
        position among that section's paragraphs.

    """

    runs: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    for number in sorted(prose):
        text = prose[number]
        if text.startswith("\0"):
            if current:
                runs.append(current)
            current = [(number, text[1:])]
        elif text.strip():
            current.append((number, text))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)

    paragraphs = []
    counts: dict[int | None, int] = {}
    for run in runs:
        start, end = run[0][0], run[-1][0]
        section = _innermost(sections, start)
        counts[section] = counts.get(section, 0) + 1
        paragraphs.append(Paragraph(
            section,
            counts[section],
            start,
            end,
            "\n".join(lines[start - 1:end]),
            " ".join(" ".join(text.split()) for _, text in run),
        ))
    return tuple(paragraphs)


def _innermost(sections: list[Section], line: int) -> int | None:
    """Return the index of the innermost section holding a line.

    Parameters
    ----------
    sections: list[Section]
        The document's sections.
    line: int
        A line number.

    Returns
    -------
    int | None
        The section that starts last before the line and still holds it;
        None before the first heading.

    """

    found = None
    for index, section in enumerate(sections):
        if section.start_line <= line <= section.end_line:
            found = index
    return found
