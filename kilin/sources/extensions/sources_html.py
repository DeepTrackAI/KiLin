"""Read HTML files as page text, or as code in code projects.

A saved web page, an exported report or a documentation page is read like
a Word file: the text a reader sees, with headings as Markdown ``#`` lines,
list items as ``-`` lines and each table row as one line with its cells
separated by `` | ``. Scripts, styles and other markup are left out, and
extraction reuses the Markdown heading sections, so a passage is cited with
its heading. Line numbers then refer to the extracted text.

A table keeps all of its cells, also empty ones, so that each value stands
below its header. Some pages use tables only to arrange their parts: a cell
has a heading, code, another table or a very long text. The rows of such a
table are paragraphs of their own, without empty cells.

In a project that reads its files as code (``code_graph`` set to true),
the HTML is kept as written, tags and scripts included, because the
markup is what a developer asks about. A large file is split where its
main parts start, such as ``<head>``, ``<body>``, each ``<section>``,
``<script>`` and ``<style>``, and each part is labelled, for example
``section#settings`` or ``script src=app.js``. A part of a few lines,
such as one ``<script src>`` tag, joins the part before it. Line
numbers then refer to the file itself. No script is ever run.

Key Features
------------

- **Page text**

    Keep headings, paragraphs, lists, tables and preformatted text in
    reading order; leave out scripts, styles and markup.

- **Code**

    Keep the file as written and label its main parts.

Module Structure
----------------

- ``read_source_file``

    Read the page text of one HTML file.

- ``extract_source_units``

    Return Markdown-style heading sections of the page text.

- ``extract_code_units``

    Return one HTML file as written, split at its main parts.

- ``page_text``

    The text a reader sees in an HTML document, as Markdown-style lines.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/site", extensions=[".html"])
>>> pages = kilin.extract_source_units(kilin.read_repository_files(report))
>>> code = kilin.extract_source_units(
...     kilin.read_repository_files(report, as_code=True), as_code=True
... )

"""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
import re
from typing import Final, NamedTuple

from kilin.languages import DOCUMENTS
from kilin.sources._tables import table_text, with_table_parts
from kilin.sources.extensions import sources_md
from kilin.sources.extensions.sources_md import (
    _BLOCK_SEPARATOR,
    _CELL_SEPARATOR,
    _plain_line,
)
from kilin.sources.sources import (
    _SourceContentError,
    SourceFile,
    SourceUnit,
    _source_unit,
)

__all__ = [
    "read_source_file",
    "extract_source_units",
    "extract_code_units",
    "page_text",
]

# Elements whose content a reader never sees as text.
_HIDDEN: Final[frozenset[str]] = frozenset(
    {
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "canvas",
        "iframe",
        "object",
        "head",
    }
)
# Elements that belong to <head>. Any other one ends it, because the tags
# </head> and <body> may be left out.
_HEAD: Final[frozenset[str]] = frozenset(
    {"base", "link", "meta", "noscript", "script", "style", "template",
     "title"}
)
# Elements that start a new block of text.
_BLOCKS: Final[frozenset[str]] = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "caption",
        "center",
        "dd",
        "details",
        "dialog",
        "dir",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "header",
        "hgroup",
        "hr",
        "legend",
        "main",
        "menu",
        "nav",
        "ol",
        "optgroup",
        "option",
        "p",
        "search",
        "section",
        "summary",
        "ul",
    }
)
# Parts of a table. Their end tags may be left out: each part ends where the
# next one begins.
_CELLS: Final[frozenset[str]] = frozenset({"td", "th"})
_ROWS: Final[frozenset[str]] = frozenset({"tr", "thead", "tbody", "tfoot"})
# A cell with more characters has a part of the page, not a value.
_LONGEST_CELL: Final[int] = 1000
# Pages can name any number of columns for a cell.
_WIDEST_CELL: Final[int] = 100
_HEADINGS: Final[dict[str, int]] = {
    f"h{level}": level for level in range(1, 7)
}
# Marks a <br> in collected text; line ends in the source are only spaces.
_LINE_BREAK: Final[str] = "\x00"
_CHARSET: Final[re.Pattern[bytes]] = re.compile(
    rb"<meta[^>]+charset\s*=\s*[\"']?([\w-]+)", re.IGNORECASE
)
# The parts of a page a large file is split at when it is read as code.
_PART: Final[re.Pattern[str]] = re.compile(
    r"^\s*<(head|body|header|nav|main|section|article|aside|footer|form"
    r"|dialog|template|script|style)\b([^>]*)",
    re.IGNORECASE,
)
# Shorter parts join the part before them.
_MIN_PART_LINES: Final[int] = 10
_ATTRIBUTE: Final[str] = r"\b{}\s*=\s*[\"']([^\"']+)[\"']"
_WORDS: Final = DOCUMENTS.papers


class _Cell(NamedTuple):
    """A cell of a table.

    Attributes
    ----------
    text: str
        Its text on one line.
    columns: int
        Over how many columns it goes.
    rows: int
        Over how many rows it goes.

    """

    text: str
    columns: int = 1
    rows: int = 1


@dataclass(slots=True)
class _Table:
    """A table whose rows are read.

    Attributes
    ----------
    rows: list[list[_Cell]]
        The rows so far.
    cells: list[_Cell] | None
        Cells of the open row, or None between rows.
    size: tuple[int, int] | None
        Over how many columns and rows the open cell goes, or None between
        cells.
    title: str
        Its caption.
    arranges: bool
        Whether it only arranges parts of the page, because a cell has a
        heading, code or another table.

    """

    rows: list[list[_Cell]] = field(default_factory=list)
    cells: list[_Cell] | None = None
    size: tuple[int, int] | None = None
    title: str = ""
    arranges: bool = False

    def is_data(self) -> bool:
        """Tell whether the table has values below their headers.

        Returns
        -------
        bool
            True if it has at least two rows and two columns with text, and
            no cell has a part of the page.

        """

        longest = max(
            (len(cell.text) for row in self.rows for cell in row), default=0
        )
        return (
            not self.arranges and longest <= _LONGEST_CELL
            and len(self.rows) > 1 and any(
                sum(bool(cell.text) for cell in row) > 1 for row in self.rows
            )
        )

    def grid(self) -> list[list[str]]:
        """Return the text of each row and column.

        Returns
        -------
        list[list[str]]
            The rows. A cell over several columns or rows counts for each of
            them. If a row has only one, such as the heading of a group, its
            text stands in the first column.

        """

        grid = []
        # Cells that go on in the next rows: their text, and in how many rows.
        hanging: dict[int, tuple[str, int]] = {}
        for cells in self.rows:
            row = {column: text for column, (text, _) in hanging.items()}
            hanging = {
                column: (text, rows - 1)
                for column, (text, rows) in hanging.items() if rows > 1
            }
            if len(cells) == 1 and not row:
                cells = [cells[0]._replace(columns=1)]
            column = 0
            for cell in cells:
                while column in row:
                    column += 1
                for column in range(column, column + cell.columns):
                    row[column] = cell.text
                    if cell.rows > 1:
                        hanging[column] = cell.text, cell.rows - 1
            grid.append([row.get(place, "") for place in range(max(row) + 1)])
        return grid


def _span(attributes: list[tuple[str, str | None]], name: str) -> int:
    """Return over how many columns or rows a cell goes.

    Parameters
    ----------
    attributes: list[tuple[str, str | None]]
        Attributes of the cell.
    name: str
        ``colspan`` or ``rowspan``.

    Returns
    -------
    int
        The number; 1 without a valid one.

    """

    text = dict(attributes).get(name) or ""
    number = int(text) if text.isascii() and text.isdigit() else 1
    return min(max(number, 1), _WIDEST_CELL)


class _PageText(HTMLParser):
    """Collect the visible text of an HTML document as Markdown lines.

    Notes
    -----
    Pages may leave out the end tags of rows, cells, list items and
    paragraphs, and many leave out others by mistake. So a block, a cell or a
    row ends where the next one begins, and nothing waits for its end tag.

    """

    def __init__(self) -> None:
        """Start with no text."""

        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self.title: list[str] = []
        self.words: list[str] = []
        self.prefix = ""
        # Open hidden elements, innermost last.
        self.hidden: list[str] = []
        self.in_title = False
        self.preformatted = 0
        # Open tables, innermost last.
        self.tables: list[_Table] = []

    @property
    def in_cell(self) -> bool:
        """Return whether text belongs to a cell.

        Returns
        -------
        bool
            False between rows and outside of tables.

        """

        return bool(self.tables) and self.tables[-1].cells is not None

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        """Open an element.

        Parameters
        ----------
        tag: str
            Lowercase element name.
        attrs: list[tuple[str, str | None]]
            Element attributes. Only those that make a cell wider or higher
            are used.

        """

        if tag == "title" and all(
            name == "head" for name in self.hidden
        ):
            # SVG and other hidden elements can have their own <title>.
            self.in_title = True
        if tag == "body" or self.hidden == ["head"] and tag not in _HEAD:
            self.hidden = [name for name in self.hidden if name != "head"]
        if tag in _HIDDEN:
            self.hidden.append(tag)
        if self.hidden:
            return
        if tag in _HEADINGS:
            self._start_lines()
            self.prefix = "#" * _HEADINGS[tag] + " "
        elif tag == "li":
            self._end_block()
            if not self.in_cell:
                self.prefix = "- "
        elif tag == "table":
            self._start_lines()
            self.tables.append(_Table())
        elif tag in _ROWS and self.tables:
            self._end_row()
        elif tag in _CELLS and self.tables:
            if self.in_cell:
                self._end_cell()
            else:
                self._end_block()
                self.tables[-1].cells = []
            self.tables[-1].size = (
                _span(attrs, "colspan"), _span(attrs, "rowspan")
            )
        elif tag == "pre":
            self._start_lines()
            self.preformatted += 1
        elif tag == "br":
            self._end_line()
        elif tag in _BLOCKS or tag in _ROWS or tag in _CELLS:
            self._end_block()

    def handle_endtag(self, tag: str) -> None:
        """Close an element.

        Parameters
        ----------
        tag: str
            Lowercase element name.

        """

        if tag == "title":
            self.in_title = False
        if tag in _HIDDEN:
            if tag in self.hidden:
                del self.hidden[
                    len(self.hidden) - 1 - self.hidden[::-1].index(tag)
                ]
            return
        if self.hidden:
            return
        if tag in _CELLS and self.in_cell:
            self._end_cell()
        elif tag == "caption" and self.tables and not self.in_cell:
            self.tables[-1].title = "".join(self.words)
            self._end_block()
        elif tag in _ROWS:
            self._end_row()
        elif tag == "table":
            self._end_table()
        elif tag == "pre" and self.preformatted:
            self.preformatted -= 1
            self._end_code()
        elif tag in _HEADINGS or tag == "li" or tag in _BLOCKS:
            self._end_block()
            # A heading or list item without text, such as one with a picture,
            # must not make a heading or item of the next block.
            if tag in _HEADINGS or tag in ("li", "ol", "ul"):
                self.prefix = ""

    def handle_data(self, data: str) -> None:
        """Keep visible text.

        Parameters
        ----------
        data: str
            Text between tags, with character references converted.

        """

        if self.in_title:
            self.title.append(data)
        elif self.hidden == ["head"] and data.strip():
            self.hidden = []
            self._end_block()
        if not self.hidden:
            self.words.append(data)

    def text(self) -> str:
        """Return the collected text.

        Returns
        -------
        str
            Blocks separated by blank lines, with the page title first when
            the page has no top-level heading.

        """

        if self.preformatted:
            self._end_code()
        while self.tables:
            self._end_table()
        self._end_row()
        title = " ".join("".join(self.title).split())
        blocks = list(self.blocks)
        if title and not any(block.startswith("# ") for block in blocks):
            blocks.insert(0, f"# {title}")
        return _BLOCK_SEPARATOR.join(blocks) + "\n" if blocks else ""

    def _end_cell(self) -> None:
        """Finish the current cell of the open row."""

        if self.prefix:
            # A heading in the cell, without its end tag.
            self._end_block()
        text = " ".join("".join(self.words).split())
        self.words = []
        table = self.tables[-1]
        if table.size is not None:
            table.cells.append(_Cell(text, *table.size))
        elif text and table.cells:
            # Text behind the end of a cell belongs to it.
            last = table.cells.pop()
            table.cells.append(last._replace(text=f"{last.text} {text}"))
        elif text:
            table.cells.append(_Cell(text))
        table.size = None

    def _end_row(self) -> None:
        """Finish the open table row, or the text between rows."""

        if not self.in_cell:
            self._end_block()
            return
        self._end_cell()
        table = self.tables[-1]
        if any(cell.text for cell in table.cells):
            table.rows.append(table.cells)
        table.cells = None

    def _end_table(self) -> None:
        """Finish the innermost table, and go on in the row around it."""

        self._end_row()
        if self.tables:
            self._write_rows()
            self.tables.pop()

    def _write_rows(self) -> None:
        """Write the rows of the innermost table."""

        table = self.tables[-1]
        if table.is_data():
            title = table.title or self._caption_above()
            self.blocks += [
                "\n".join(map(_plain_line, part.splitlines()))
                for part in table_text(
                    table.grid(), title
                ).split(_BLOCK_SEPARATOR)
            ]
        else:
            self.blocks += [
                _plain_line(_CELL_SEPARATOR.join(
                    cell.text for cell in row if cell.text
                ))
                for row in table.rows
            ]
        table.rows = []

    def _caption_above(self) -> str:
        """Return the paragraph above a table if it is a caption.

        Returns
        -------
        str
            Its text, such as "Table 2. Doses", or an empty text.

        """

        above = self.blocks[-1] if self.blocks else ""
        return above if _WORDS.TABLE_CAPTION.match(above) else ""

    def _start_lines(self) -> None:
        """Write all text so far, before a block that needs its own lines.

        In a table cell, the row goes on after the block.

        """

        inside = self.in_cell
        self._end_row()
        if inside:
            table = self.tables[-1]
            table.arranges = True
            self._write_rows()
            table.cells = []

    def _end_code(self) -> None:
        """Finish a block of preformatted text."""

        text = "".join(self.words).strip("\n")
        self.words = []
        if text.strip():
            self.blocks.append(f"```\n{text}\n```")

    def _end_line(self) -> None:
        """Finish a line inside the current block (for ``<br>``)."""

        if self.preformatted:
            self.words.append("\n")
        else:
            self.words.append(" " if self.in_cell else _LINE_BREAK)

    def _end_block(self) -> None:
        """Finish the current block of text; in a table cell, only a word."""

        if self.preformatted:
            if self.words and not self.words[-1].endswith("\n"):
                self.words.append("\n")
            return
        if self.in_cell and not self.prefix:
            self.words.append(" ")
            return
        lines = [
            " ".join(line.split())
            for line in "".join(self.words).split(_LINE_BREAK)
        ]
        self.words = []
        lines = [line for line in lines if line]
        # A list item or heading whose text is in a nested block keeps its
        # prefix until that text arrives.
        if not lines:
            return
        if self.prefix.startswith("#"):
            lines = [" ".join(lines)]
        # A heading keeps its "#"; any other block is escaped, prefix included
        # ("- # 1" cannot read as a heading, so escaping it is harmless).
        first = (
            self.prefix + lines[0] if self.prefix else _plain_line(lines[0])
        )
        self.blocks.append(
            "\n".join([first, *(_plain_line(line) for line in lines[1:])])
        )
        self.prefix = ""


def page_text(html: str) -> str:
    """The text a reader sees in an HTML document, as Markdown-style lines.

    Parameters
    ----------
    html: str
        HTML source.

    Returns
    -------
    str
        Headings as ``#`` lines, list items as ``-`` lines, table rows with
        cells separated by `` | `` and preformatted text in code fences,
        with blank lines between blocks; empty when the page has no text. The
        rows of a table stand together, with all of their cells.

    """

    parser = _PageText()
    parser.feed(html)
    parser.close()
    return parser.text()


def _decode(data: bytes, relative_path: Path) -> str:
    """Decode an HTML file as UTF-8 or as the charset it declares.

    Parameters
    ----------
    data: bytes
        File contents.
    relative_path: pathlib.Path
        Repository-relative path, for the error message.

    Returns
    -------
    str
        Decoded text.

    Raises
    ------
    ValueError
        If the text is neither UTF-8 nor in a declared, known charset.

    """

    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    declared = _CHARSET.search(data[:4096])
    if declared is not None:
        try:
            return data.decode(declared.group(1).decode("ascii"))
        except (LookupError, UnicodeDecodeError):
            pass
    raise _SourceContentError(
        f"Selected file is not UTF-8 text: {relative_path.as_posix()}"
    )


def read_source_file(target: Path, relative_path: Path) -> SourceFile:
    """Read the page text of one HTML file.

    Parameters
    ----------
    target: pathlib.Path
        Resolved on-disk file path to read.
    relative_path: pathlib.Path
        Repository-relative path stored in the returned source record.

    Returns
    -------
    SourceFile
        The page text, as returned by ``page_text``.

    Raises
    ------
    ValueError
        If the file is neither UTF-8 nor in the charset it declares.
    OSError
        If the file cannot be read.

    """

    html = _decode(target.read_bytes(), relative_path)
    return SourceFile(relative_path, page_text(html))


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return Markdown-style heading sections of the page text.

    Parameters
    ----------
    source_file: SourceFile
        Page text from ``read_source_file``.

    Returns
    -------
    list[SourceUnit]
        Natural units in reading order.

    """

    return list(map(
        with_table_parts, sources_md.extract_source_units(source_file)
    ))


def _part_label(tag: str, attributes: str) -> str:
    """Name one main part of a page, such as ``section#settings``.

    Parameters
    ----------
    tag: str
        Element name.
    attributes: str
        Text after the element name in its opening tag.

    Returns
    -------
    str
        The element name with its id, else its first class, else the file
        a script or style loads.

    """

    tag = tag.lower()
    identifier = re.search(_ATTRIBUTE.format("id"), attributes, re.I)
    if identifier is not None:
        return f"{tag}#{identifier.group(1)}"
    classes = re.search(_ATTRIBUTE.format("class"), attributes, re.I)
    if classes is not None and classes.group(1).split():
        return f"{tag}.{classes.group(1).split()[0]}"
    loaded = re.search(_ATTRIBUTE.format("(?:src|href)"), attributes, re.I)
    if loaded is not None:
        return f"{tag} src={loaded.group(1)}"
    return tag


def extract_code_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return one HTML file as written, split at its main parts.

    Parameters
    ----------
    source_file: SourceFile
        HTML source read as written.

    Returns
    -------
    list[SourceUnit]
        One unit for the whole file. Its children start at each main part,
        such as ``<head>``, ``<section id="settings">`` or ``<script>``; a
        part shorter than ten lines joins the part before it. The children
        are used only when the file is too large for one passage.

    """

    lines = source_file.text.splitlines(keepends=True)
    if not lines:
        return []
    starts = [
        (number, _part_label(match.group(1), match.group(2)))
        for number, line in enumerate(lines, start=1)
        if (match := _PART.match(line)) is not None
    ]
    # Each part as [start, end, label]; the text before the first part has
    # no label. A part of a few lines, such as one <script src> tag, joins
    # the part before it, so passages are not a line long.
    parts: list[list[int | str | None]] = []
    first = starts[0][0] if starts else len(lines) + 1
    if first > 1:
        parts.append([1, first - 1, None])
    for index, (start, label) in enumerate(starts):
        end = (
            starts[index + 1][0] - 1 if index + 1 < len(starts) else len(lines)
        )
        if parts and end - start + 1 < _MIN_PART_LINES:
            parts[-1][1] = end
            # The text before the first part takes the first label.
            parts[-1][2] = parts[-1][2] or label
        else:
            parts.append([start, end, label])
    children = tuple(
        unit
        for start, end, label in parts
        if (
            unit := _source_unit(
                source_file.path,
                lines,
                int(start),
                int(end),
                kind="html_context" if label is None else "html_element",
                section=None if label is None else str(label),
            )
        )
        is not None
    )
    whole = _source_unit(
        source_file.path,
        lines,
        1,
        len(lines),
        kind="html_file",
        children=children if len(children) > 1 else (),
    )
    return [] if whole is None else [whole]
