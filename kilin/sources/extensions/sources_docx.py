"""Read Word ``.docx`` files as Markdown-style text with heading sections.

The specialized reader opens the document with ``python-docx`` and walks the
body in reading order. Headings become Markdown ``#`` lines, list items
become ``-`` lines, and each table row becomes one line with its cells
separated by `` | ``. Empty cells stay, and a merged cell counts for each of
its columns and rows, so that each value stands below its header. Blocks are
separated by blank lines. Because the text is Markdown-style, extraction
reuses the Markdown heading sections, so a Word passage is cited by its line
range and its heading like a Markdown passage. Line numbers refer to the
extracted text, not to Word pages.

Tracked changes count as accepted: inserted text is read, deleted text is
not. Footnotes and endnotes stand below the paragraph or table that has their
mark. Headers, footers, comments, text boxes, images, equations, and the table
of contents that Word inserts are not read. Macros and embedded objects are
never executed.

A file is recognized by its first bytes, not by its name: a ``.docx`` file
that is really an old ``.doc`` file is read by the ``.doc`` reader.

Key Features
------------

- **Reading order**

    Keep paragraphs, headings, list items, and tables in document order.

- **Heading sections**

    Turn Word heading styles into Markdown headings, so each passage keeps
    the heading it belongs to.

- **Clear failures**

    Report damaged or password-protected files, and a missing reader
    package, with a readable message.

Module Structure
----------------

- ``read_source_file``

    Extract the text of one Word file without executing embedded content.

- ``extract_source_units``

    Return Markdown-style heading sections of the extracted text.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".docx"])
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

The Word hook requires the ``python-docx`` package when imported.

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
import re
from typing import Final

try:
    from docx import Document as _open_document
    from docx.document import Document
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import nsmap, qn
    from docx.table import Table, _Cell
    from docx.text.paragraph import Paragraph
    from lxml.etree import XPath, _Element
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        "Reading Word (.docx) files needs the python-docx package. "
        "Reinstall KíLín, or run: pip install python-docx",
        name=error.name,
    ) from error

from kilin.languages import DOCUMENTS
from kilin.sources._tables import table_text, with_table_parts
from kilin.sources._word_metadata import OLE_SIGNATURE
from kilin.sources.extensions import sources_md
from kilin.sources.extensions.sources_md import _BLOCK_SEPARATOR, _plain_line
from kilin.sources.sources import SourceFile, SourceUnit, _read_failure

__all__ = [
    "read_source_file",
    "extract_source_units",
]

_WORDS: Final = DOCUMENTS.papers

# Word style names such as "Heading 1"; Markdown has six heading levels.
_HEADING_STYLE: Final[re.Pattern[str]] = re.compile(r"^Heading ([1-9])$")
_TITLE_STYLE: Final[str] = "Title"
_MAX_HEADING_LEVEL: Final[int] = 6
_BUILTIN_LIST_STYLE: Final[re.Pattern[str]] = re.compile(
    r"^List (?:Bullet|Number)(?: ([2-9]))?$"
)
# Elements that only stand around text, rows or cells: content controls (such
# as the citations of Word and Mendeley), tracked insertions, simple fields,
# tags, and marks of the writing direction.
_CONTENT_CONTROL: Final[str] = qn("w:sdt")
_WRAPPERS: Final[tuple[str, ...]] = (_CONTENT_CONTROL, *map(qn, (
    "w:ins", "w:moveTo", "w:fldSimple", "w:smartTag", "w:customXml",
    "w:dir", "w:bdo",
)))
# Text that was deleted, or moved to another place where it stands again.
_REMOVED: Final[tuple[str, ...]] = (qn("w:del"), qn("w:moveFrom"))
# Content controls without text of the author: a prompt such as "Click here to
# enter text", and the table of contents, which repeats the headings.
_NO_CONTENT: Final[XPath] = XPath(
    "w:sdtPr/w:showingPlcHdr | w:sdtPr/w:docPartObj/w:docPartGallery"
    "[@w:val = 'Table of Contents']", namespaces=nsmap,
)
# The font "Symbol" has signs of its own at the codes of other characters.
# Word writes such a code as 0xF000 plus the number in the font.
_SYMBOL_FONT: Final[str] = "Symbol"
_SYMBOL_SIGNS: Final[dict[int, str]] = {
    0xF000 + first + number: sign
    for first, signs in (
        (0x20, " !∀#∃%&∋()∗+,−./0123456789:;<=>?"),
        (0x40, "≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_"),
        (0x61, "αβχδεφγηιϕκλµνοπθρστυϖωξψζ{|}∼"),
        (0xA1, "ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…"),
        (0xBF, "↵ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓"),
        (0xE0, "◊⟨®©™∑"),
        (0xF1, "⟩∫"),
    )
    for number, sign in enumerate(signs)
}
_SYMBOL_TEXTS: Final[XPath] = XPath(
    ".//w:r[w:rPr/w:rFonts[@w:ascii = $font or @w:hAnsi = $font]]/w:t",
    namespaces=nsmap,
)
# The two kinds of notes: the mark in the text, the part of the file with the
# notes, and the word in front of a note.
_NOTES: Final[tuple[tuple[str, str, str], ...]] = (
    (qn("w:footnoteReference"), RELATIONSHIP_TYPE.FOOTNOTES, "Footnote"),
    (qn("w:endnoteReference"), RELATIONSHIP_TYPE.ENDNOTES, "Endnote"),
)
_OFF: Final[tuple[str, ...]] = ("0", "false", "off")
# Settings with which notes are not simply counted from 1 on.
_OTHER_COUNT: Final[XPath] = XPath(
    "//w:numStart[@w:val != '1'] | //w:numRestart[@w:val != 'continuous']",
    namespaces=nsmap,
)


def read_source_file(target: Path, relative_path: Path) -> SourceFile:
    """Extract the text of one Word file without executing embedded content.

    Parameters
    ----------
    target: pathlib.Path
        Absolute ``.docx`` path that has already passed the safety checks.
    relative_path: pathlib.Path
        File path relative to the repository root.

    Returns
    -------
    SourceFile
        Markdown-style text of the document body; empty when the document
        has no text.

    Raises
    ------
    ValueError
        If the file is not a readable Word document, for example because it
        is damaged or password-protected.

    """

    with target.open("rb") as handle:
        start = handle.read(len(OLE_SIGNATURE))
    if start == OLE_SIGNATURE:
        # Only an OLE file needs the ``.doc`` reader and olefile.
        from kilin.sources.extensions import sources_doc

        return sources_doc.read_source_file(target, relative_path)

    try:
        # Read from memory: there, a wrong position in a damaged file gives
        # no ``OSError`` with a number, the sign of trouble with the computer.
        document = _open_document(BytesIO(target.read_bytes()))
        _unwrap_content(document.element.body)
        _write_symbols(document.element.body)
        _insert_notes(document)
        blocks = _block_texts(document.iter_inner_content())
    except Exception as error:  # Damage gives errors of many kinds.
        raise _read_failure(
            error, "Cannot read Word file; it may be damaged or "
            f"password-protected: {relative_path.as_posix()}",
        ) from error

    text = _BLOCK_SEPARATOR.join(blocks)
    return SourceFile(relative_path, f"{text}\n" if text else "")


def _unwrap_content(body: _Element) -> None:
    """Leave only what the document shows, without elements around it.

    Parameters
    ----------
    body: lxml.etree._Element
        Body of the opened document, changed in memory only.

    Notes
    -----
    ``python-docx`` reads paragraphs, tables, rows, cells and runs only where
    nothing stands around them; it leaves out other text without a message.

    """

    for element in list(body.iter(*_REMOVED)):
        element.getparent().remove(element)
    for element in list(body.iter(*_WRAPPERS)):
        content = list(element)
        if element.tag == _CONTENT_CONTROL:
            content = [] if _NO_CONTENT(element) else element.findall(
                f"{qn('w:sdtContent')}/*"
            )
        parent = element.getparent()
        position = parent.index(element)
        parent[position:position + 1] = content


def _write_symbols(body: _Element) -> None:
    """Write inserted symbols, such as µ and ≤, as ordinary characters.

    Parameters
    ----------
    body: lxml.etree._Element
        Body or notes of the opened document, changed in memory only.

    Notes
    -----
    Word saves an inserted symbol as a font and a code, or as text in that
    font. ``python-docx`` leaves out the first and gives the bare code of the
    second. Pictures of other such fonts, such as "Wingdings", are left out.

    """

    for symbol in list(body.iter(qn("w:sym"))):
        try:
            code = int(symbol.get(qn("w:char"), ""), 16)
        except ValueError:
            continue
        if symbol.get(qn("w:font")) == _SYMBOL_FONT:
            sign = _SYMBOL_SIGNS.get(code | 0xF000, "")
        else:
            # Below are control characters, above the codes of pictures.
            sign = chr(code) if 0x20 <= code < 0xD800 else ""
        text = OxmlElement("w:t")
        text.text = sign
        symbol.getparent().replace(symbol, text)
    for text in _SYMBOL_TEXTS(body, font=_SYMBOL_FONT):
        text.text = (text.text or "").translate(_SYMBOL_SIGNS)


def _insert_notes(document: Document) -> None:
    """Put each note below the paragraph or table that has its mark.

    Parameters
    ----------
    document: docx.document.Document
        Opened document, changed in memory only.

    Notes
    -----
    A note becomes one paragraph, such as "Footnote 2: Smith (2020), p. 5."
    The file does not save the numbers, so they are counted here as Word
    counts them. A note whose mark the author chose ("*") has no number, and
    none has one if the count begins again on each page or in each section.

    """

    texts = _note_texts(document)
    kinds = {mark: kind for mark, _, kind in _NOTES}
    counted = not (_OTHER_COUNT(document.element)
                   or _OTHER_COUNT(document.settings.element))
    numbers: Counter[str] = Counter()
    lines = []
    for mark in document.element.body.iter(*kinds):
        label = kinds[mark.tag]
        if counted and mark.get(qn("w:customMarkFollows"), "0") in _OFF:
            numbers[label] += 1
            label += f" {numbers[label]}"
        text = texts.get((mark.tag, mark.get(qn("w:id"))))
        if text:
            lines.append((mark, f"{label}: {text}"))

    # From the last mark to the first: notes of one block keep their order.
    for block, line in reversed(lines):
        while block.getparent() is not document.element.body:
            block = block.getparent()
        paragraph = OxmlElement("w:p")
        paragraph.add_r().text = line
        block.addnext(paragraph)


def _note_texts(document: Document) -> dict[tuple[str, str], str]:
    """Return the text of each footnote and endnote on one line.

    Parameters
    ----------
    document: docx.document.Document
        Opened document.

    Returns
    -------
    dict[tuple[str, str], str]
        Texts by the kind of mark in the body and the identifier of the note.
        The lines that separate notes from the body have an empty text.

    """

    texts = {}
    for mark, relationship, _ in _NOTES:
        try:
            part = document.part.part_related_by(relationship)
        except KeyError:
            continue
        notes = parse_xml(part.blob)
        _unwrap_content(notes)
        _write_symbols(notes)
        for note in notes:
            paragraphs = (item.text for item in note.iter(qn("w:p")))
            texts[mark, note.get(qn("w:id"))] = " ".join(
                " ".join(paragraphs).split()
            )
    return texts


def _block_texts(blocks: Iterable[Paragraph | Table]) -> list[str]:
    """Convert body paragraphs and tables into nonblank text blocks.

    Parameters
    ----------
    blocks: Iterable[Paragraph | Table]
        Paragraphs and tables in reading order, as returned by
        ``iter_inner_content``.

    Returns
    -------
    list[str]
        One text block per nonblank paragraph or table, in reading order.

    """

    texts: list[str] = []
    for block in blocks:
        if isinstance(block, Table):
            above = texts[-1] if texts else ""
            title = above if _WORDS.TABLE_CAPTION.match(above) else ""
            text = "\n".join(map(
                _plain_line,
                table_text(_table_rows(block), title).splitlines(),
            ))
        else:
            text = _paragraph_text(block)
        if text:
            texts.append(text)
    return texts


def _paragraph_text(paragraph: Paragraph) -> str:
    """Return one paragraph as a Markdown heading, list item, or text.

    Parameters
    ----------
    paragraph: docx.text.paragraph.Paragraph
        Body paragraph.

    Returns
    -------
    str
        Markdown-style text, or an empty string for a blank paragraph.

    """

    lines = [line.strip() for line in paragraph.text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""

    level = _heading_level(paragraph)
    if level is not None:
        return f"{'#' * level} {' '.join(lines)}"

    lines = [_plain_line(line) for line in lines]
    depth = _list_depth(paragraph)
    if depth is not None:
        indent = "  " * depth
        lines[0] = f"{indent}- {lines[0]}"
        lines[1:] = [f"{indent}  {line}" for line in lines[1:]]
    return "\n".join(lines)


def _heading_level(paragraph: Paragraph) -> int | None:
    """Return the Markdown heading level of a Word heading paragraph.

    Parameters
    ----------
    paragraph: docx.text.paragraph.Paragraph
        Body paragraph.

    Returns
    -------
    int | None
        Level from 1 to 6 for the "Title" and "Heading N" styles; None for
        other paragraphs.

    Notes
    -----
    Word stores the names of its built-in styles in English, so documents
    written in other languages are recognized too.

    """

    style = paragraph.style
    name = style.name if style is not None else None
    if name == _TITLE_STYLE:
        return 1
    match = _HEADING_STYLE.match(name or "")
    if match is None:
        return None
    return min(int(match.group(1)), _MAX_HEADING_LEVEL)


def _list_depth(paragraph: Paragraph) -> int | None:
    """Return the nesting depth of a bulleted or numbered list item.

    Parameters
    ----------
    paragraph: docx.text.paragraph.Paragraph
        Body paragraph.

    Returns
    -------
    int | None
        Zero for a top-level item, larger for nested items; None when the
        paragraph is not a list item.

    Notes
    -----
    ``python-docx`` has no public list API. Numbering comes from paragraph
    or inherited style XML; indented but unnumbered styles stay plain text.
    Built-in nested list styles specify indentation without an ``ilvl``.

    """

    properties = paragraph._p.pPr
    direct = properties.numPr if properties is not None else None

    # Numbering can be on the paragraph or inherited from a paragraph
    # style. "List Paragraph" has indentation but no numbering and must
    # not be treated as a bullet merely because its name starts "List ".
    style = paragraph.style
    inherited = None
    seen: set[str] = set()
    while style is not None and style.style_id not in seen:
        seen.add(style.style_id)
        properties = style._element.pPr
        candidate = properties.numPr if properties is not None else None
        if candidate is not None:
            inherited = candidate
            break
        style = style.base_style

    if direct is not None and direct.numId is not None:
        if direct.numId.val == 0:
            # Word uses numId=0 to suppress numbering from the style.
            return None
    elif inherited is None or inherited.numId is None:
        return None

    if direct is not None and direct.ilvl is not None:
        return int(direct.ilvl.val)
    if inherited is not None and inherited.ilvl is not None:
        return int(inherited.ilvl.val)

    # Built-in List Bullet/Number 2 and 3 use distinct numbering IDs with
    # a level-zero definition but are visibly indented. Their style name
    # supplies the logical depth when no explicit level is recorded.
    style = paragraph.style
    while style is not None:
        match = _BUILTIN_LIST_STYLE.match(style.name or "")
        if match is not None:
            return int(match.group(1) or 1) - 1
        style = style.base_style
    return 0


def _table_rows(table: Table) -> list[list[str]]:
    """Return the cells of each table row.

    Parameters
    ----------
    table: docx.table.Table
        Word table, possibly with merged or nested cells.

    Returns
    -------
    list[list[str]]
        The text of each cell.

    Notes
    -----
    A merged cell counts for each column and row over which it goes. If a row
    has only one, such as the heading of a group, its text stands in the first
    column.

    """

    rows: list[list[str]] = []
    for row in table.rows:
        cells = row.cells
        # The same merged cell is there once for each column.
        texts = {cell._tc: _cell_text(cell) for cell in cells}
        if len(texts) == 1:
            rows.append(list(texts.values()))
        else:
            rows.append([
                *[""] * row.grid_cols_before,
                *(texts[cell._tc] for cell in cells),
            ])
    return rows


def _cell_text(cell: _Cell) -> str:
    """Return a table cell's text, including nested tables, on one line.

    Parameters
    ----------
    cell: docx.table._Cell
        Table cell.

    Returns
    -------
    str
        Cell text with all whitespace runs collapsed to single spaces.

    """

    parts: list[str] = []
    for block in cell.iter_inner_content():
        if isinstance(block, Table):
            parts.append(table_text(_table_rows(block)))
        else:
            parts.append(block.text)
    return " ".join(" ".join(parts).split())


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return Markdown-style heading sections of the extracted text.

    Parameters
    ----------
    source_file: SourceFile
        Text returned by ``read_source_file``.

    Returns
    -------
    list[SourceUnit]
        ``markdown_preamble`` and ``markdown_section`` units in reading
        order; empty for a document without text.

    """

    return list(map(
        with_table_parts, sources_md.extract_source_units(source_file)
    ))
