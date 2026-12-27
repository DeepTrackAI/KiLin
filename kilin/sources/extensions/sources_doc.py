"""Read the text of old binary Word ``.doc`` files.

The old Word format (Word 97-2003) stores a document as streams inside one
container file. The text sits in the ``WordDocument`` stream, and a small
index there, the piece table, says which byte ranges hold text and whether
each range uses one byte (Windows-1252) or two bytes (UTF-16) per letter.
The reader opens the container with ``olefile``, follows the piece table,
and keeps the body text with its footnotes and endnotes. Headers, footers,
comments, text boxes, images, and formatting are not read, and headings are
not recognized, so a ``.doc`` passage is cited by line range only. Deleted
text of tracked changes is read too. Macros and embedded objects are never
executed.

Paragraphs become blocks separated by blank lines, each table row becomes
one line with its cells separated by `` | ``, and a note stands below the
paragraph or table row that has its mark, as for ``.docx``. If the rows of a
table have different numbers of cells, each row is a block of its own.
Field codes, such as the target of a link, are dropped and the shown text
kept. Line numbers refer to the extracted text, not to Word pages.

A file is recognized by its first bytes, not by its name: a ``.doc`` file
that is really a ``.docx`` file is read by the ``.docx`` reader.

Key Features
------------

- **Content only**

    Read the body text in reading order without Word or LibreOffice.

- **Same layout as .docx**

    Use the same blocks and table rows as the ``.docx`` reader.

- **Clear failures**

    Report damaged, password-protected, and pre-1997 Word files with a
    readable message.

Module Structure
----------------

- ``read_source_file``

    Extract the body text of one old Word file.

- ``extract_source_units``

    Return Markdown-style sections of the extracted text.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".doc"])
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

The old Word hook requires the ``olefile`` package when imported.

"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
import re
import struct
from typing import Final

try:
    import olefile
except ModuleNotFoundError as error:
    raise ModuleNotFoundError(
        "Reading old Word (.doc) files needs the olefile package. "
        "Reinstall KíLín, or run: pip install olefile",
        name=error.name,
    ) from error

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
    _read_failure,
)

__all__ = [
    "read_source_file",
    "extract_source_units",
]

_WORDS: Final = DOCUMENTS.papers

# First bytes of a zip (.docx) file.
_ZIP_SIGNATURE: Final[bytes] = b"PK\x03\x04"

# File information block (FIB) at the start of the WordDocument stream.
_WORD_IDENT: Final[int] = 0xA5EC
_WORD_97_VERSION: Final[int] = 0x00C1
_FLAGS_OFFSET: Final[int] = 0x000A
_FLAG_TABLE_1: Final[int] = 0x0200
_FLAG_ENCRYPTED: Final[int] = 0x0100
_FLAG_OBFUSCATED: Final[int] = 0x8000
_FIB_BASE_SIZE: Final[int] = 32
# Position of the main text length, of the document settings and of the piece
# table in the FIB.
_TEXT_LENGTH_INDEX: Final[int] = 3
_SETTINGS_INDEX: Final[int] = 31
_PIECE_TABLE_INDEX: Final[int] = 33
# The two kinds of notes: the word in front of a note, the position in the FIB
# of the length of their texts, of their marks and of the beginnings of their
# texts, and the place of the rule for their numbers in the settings.
_NOTES: Final[tuple[tuple[str, int, int, int, int], ...]] = (
    ("Footnote", 4, 2, 3, 2), ("Endnote", 8, 46, 47, 52),
)
# The rule "count from 1 through the whole document".
_COUNT_THROUGH: Final[bytes] = b"\x04\x00"

# Piece table records and their flags.
_CLX_PROPERTIES: Final[int] = 0x01
_CLX_PIECES: Final[int] = 0x02
_PIECE_SIZE: Final[int] = 8
_PIECE_COMPRESSED: Final[int] = 0x40000000
_PIECE_OFFSET: Final[int] = 0x3FFFFFFF

# Word control characters in the text.
_FIELD_BEGIN: Final[str] = "\x13"
_FIELD_SEPARATOR: Final[str] = "\x14"
_FIELD_END: Final[str] = "\x15"
_ROW_END: Final[str] = "\x07\x07"
_CELL_END: Final[str] = "\x07"
_PARAGRAPH_END: Final[str] = "\r"
# Line, page, section, and column breaks start a new block.
_BREAKS: Final[re.Pattern[str]] = re.compile(r"[\x0b\x0c\x0e]")
# What ends a paragraph, or the table row that a mark of a note stands in.
_BLOCK_END: Final[re.Pattern[str]] = re.compile(r"\x07\x07|[\r\x0c]")
# Other control characters (pictures, notes, optional hyphens) carry no text.
_CONTROL: Final[re.Pattern[str]] = re.compile(r"[\x00-\x06\x08\x0f-\x1f]")
_NON_BREAKING_HYPHEN: Final[str] = "\x1e"


def read_source_file(target: Path, relative_path: Path) -> SourceFile:
    """Extract the body text of one old Word file.

    Parameters
    ----------
    target: pathlib.Path
        Absolute ``.doc`` path that has already passed the safety checks.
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
        is damaged, password-protected, or made by Word 95 or older.

    """

    with target.open("rb") as handle:
        start = handle.read(len(_ZIP_SIGNATURE))
    if start == _ZIP_SIGNATURE:
        # A .docx file with a .doc name; imported here to avoid a cycle.
        from kilin.sources.extensions import sources_docx

        return sources_docx.read_source_file(target, relative_path)

    name = relative_path.as_posix()
    try:
        raw = _raw_text(target)
    except _DocumentProblem as problem:
        raise _SourceContentError(f"{problem}: {name}") from None
    except Exception as error:  # Damage gives errors of many kinds.
        raise _read_failure(
            error, "Cannot read Word file; it may be damaged or "
            f"password-protected: {name}",
        ) from error

    text = _BLOCK_SEPARATOR.join(_blocks(raw))
    return SourceFile(relative_path, f"{text}\n" if text else "")


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return Markdown-style sections of the extracted text.

    Parameters
    ----------
    source_file: SourceFile
        Text returned by ``read_source_file``.

    Returns
    -------
    list[SourceUnit]
        ``markdown_preamble`` and ``markdown_section`` units in reading
        order; empty for a document without text. The text has no headings
        unless it came from a ``.docx`` file with a ``.doc`` name.

    """

    return list(map(
        with_table_parts, sources_md.extract_source_units(source_file)
    ))


class _DocumentProblem(Exception):
    """A readable Word file that KíLín cannot extract, with the reason."""


def _raw_text(target: Path) -> str:
    """Return the main body text of a Word 97-2003 file as stored.

    Parameters
    ----------
    target: pathlib.Path
        Old Word file to read.

    Returns
    -------
    str
        Body text with Word's control characters still in place.

    Raises
    ------
    _DocumentProblem
        If the file is protected or older than Word 97.
    OSError
        If the file is not an old Office container or lacks a stream.
    struct.error
        If a stream is shorter than its records say.

    """

    with olefile.OleFileIO(str(target)) as container:
        word = container.openstream("WordDocument").read()
        ident, version = struct.unpack_from("<HH", word, 0)
        if ident != _WORD_IDENT:
            raise OSError("Not a Word document.")
        if version < _WORD_97_VERSION:
            raise _DocumentProblem(
                "Word file made by Word 95 or older; open it in Word or "
                "LibreOffice and save it as .docx"
            )
        (flags,) = struct.unpack_from("<H", word, _FLAGS_OFFSET)
        if flags & (_FLAG_ENCRYPTED | _FLAG_OBFUSCATED):
            raise _DocumentProblem("Word file is password-protected")
        table_name = "1Table" if flags & _FLAG_TABLE_1 else "0Table"
        table = container.openstream(table_name).read()

    lengths, places = _fib_arrays(word)
    offset, size = places[_PIECE_TABLE_INDEX]
    stored = _stored_text(word, table[offset:offset + size])
    text = _part(stored, 0, max(lengths[_TEXT_LENGTH_INDEX], 0))
    # From the last mark to the first: notes of one block keep their order.
    for position, line in sorted(
        _note_lines(stored, table, lengths, places), reverse=True,
    ):
        block = _BLOCK_END.search(text, len(_part(stored, 0, position)))
        end = len(text) if block is None else block.end()
        text = _PARAGRAPH_END.join((text[:end], line, text[end:]))
    return text


def _fib_arrays(
    word: bytes,
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Return the lengths and the places that the FIB stores.

    Parameters
    ----------
    word: bytes
        Content of the ``WordDocument`` stream.

    Returns
    -------
    tuple[tuple[int, ...], tuple[tuple[int, int], ...]]
        Lengths of the texts in characters, and the offset and size of each
        table in the table stream.

    """

    # The FIB has a fixed base, then three arrays, each after its length.
    position = _FIB_BASE_SIZE
    (short_count,) = struct.unpack_from("<H", word, position)
    position += 2 + 2 * short_count
    (long_count,) = struct.unpack_from("<H", word, position)
    lengths = struct.unpack_from(f"<{long_count}i", word, position + 2)
    position += 2 + 4 * long_count
    (pair_count,) = struct.unpack_from("<H", word, position)
    places = struct.unpack_from(f"<{2 * pair_count}I", word, position + 2)
    return lengths, tuple(zip(places[::2], places[1::2]))


def _part(stored: bytes, start: int, end: int) -> str:
    """Return the text between two character positions of Word.

    Parameters
    ----------
    stored: bytes
        All text in UTF-16, two bytes for each position.
    start: int
        First position.
    end: int
        Position after the last one.

    Returns
    -------
    str
        Text with Word's control characters.

    """

    return stored[2 * start:2 * end].decode("utf-16-le")


def _note_lines(
    stored: bytes, table: bytes, lengths: tuple[int, ...],
    places: tuple[tuple[int, int], ...],
) -> list[tuple[int, str]]:
    """Return each footnote and endnote as one paragraph.

    Parameters
    ----------
    stored: bytes
        All text in UTF-16. The notes come after the body.
    table: bytes
        Content of the table stream.
    lengths: tuple[int, ...]
        Lengths of the texts from the FIB.
    places: tuple[tuple[int, int], ...]
        Offset and size of each table from the FIB.

    Returns
    -------
    list[tuple[int, str]]
        Position of the mark in the body, and the note, such as "Footnote 2:
        Smith (2020), p. 5." A note whose mark the author chose ("*") has no
        number, and none has one if the count begins again on each page or in
        each section.

    """

    lines = []
    settings = places[_SETTINGS_INDEX][0]
    for kind, length, marks, texts, rule in _NOTES:
        offset, size = places[marks]
        # n + 1 positions, then two bytes for each of the n marks.
        count = (size - 4) // 6
        if count < 1:
            continue
        positions = struct.unpack_from(f"<{count}I", table, offset)
        automatic = struct.unpack_from(
            f"<{count}H", table, offset + 4 * (count + 1)
        )
        borders = struct.unpack_from(
            f"<{count + 1}I", table, places[texts][0]
        )
        start = sum(lengths[_TEXT_LENGTH_INDEX:length])
        counted = table[settings + rule:][:2] == _COUNT_THROUGH
        number = 0
        for position, numbered, (first, last) in zip(
            positions, automatic, pairwise(borders)
        ):
            label = kind
            if counted and numbered:
                number += 1
                label += f" {number}"
            text = _part(stored, start + first, start + last)
            text = _BREAKS.sub(" ", text.replace(_PARAGRAPH_END, " "))
            if _blocks(text):
                lines.append((position, f"{label}: {text}"))
    return lines


def _stored_text(word: bytes, clx: bytes) -> bytes:
    """Join the text pieces listed in the piece table, in order.

    Parameters
    ----------
    word: bytes
        Content of the ``WordDocument`` stream, which holds the text.
    clx: bytes
        Piece table records from the table stream.

    Returns
    -------
    bytes
        Document text in UTF-16, including notes and headers after the body.

    Raises
    ------
    ValueError
        If the records have no piece table.

    """

    # Formatting records come first; each gives its own size.
    position = 0
    while position < len(clx) and clx[position] == _CLX_PROPERTIES:
        (size,) = struct.unpack_from("<H", clx, position + 1)
        position += 3 + size
    if position >= len(clx) or clx[position] != _CLX_PIECES:
        raise ValueError("No piece table.")

    (size,) = struct.unpack_from("<I", clx, position + 1)
    pieces = clx[position + 5 : position + 5 + size]
    # n + 1 character positions, then n piece descriptors.
    count = (len(pieces) - 4) // (4 + _PIECE_SIZE)
    positions = struct.unpack_from(f"<{count + 1}I", pieces, 0)
    descriptors = 4 * (count + 1)

    parts = []
    for index in range(count):
        length = positions[index + 1] - positions[index]
        (location,) = struct.unpack_from(
            "<I", pieces, descriptors + _PIECE_SIZE * index + 2
        )
        start = location & _PIECE_OFFSET
        if location & _PIECE_COMPRESSED:
            start //= 2
            data = word[start:start + length]
            parts.append(data.decode("cp1252").encode("utf-16-le"))
        else:
            parts.append(word[start:start + 2 * length])
    return b"".join(parts)


def _blocks(raw: str) -> list[str]:
    """Turn stored Word text into paragraphs and tables.

    Parameters
    ----------
    raw: str
        Body text with Word's control characters.

    Returns
    -------
    list[str]
        Nonempty blocks in reading order, with spaces normalized and
        Markdown markup escaped.

    """

    text = _shown_text(raw).replace(_NON_BREAKING_HYPHEN, "-")
    text = _BREAKS.sub(_PARAGRAPH_END, text)
    text = _CONTROL.sub("", text)

    blocks: list[str] = []
    for paragraph in text.split(_PARAGRAPH_END):
        *cells, rest = paragraph.split(_CELL_END)
        rows = _table_rows(cells)
        above = blocks[-1] if blocks else ""
        table = table_text(
            rows, above if _WORDS.TABLE_CAPTION.match(above) else "",
        )
        # Without clear rows, two marks after each other end one, and each row
        # is a block of its own.
        lines = [] if rows else [
            line.replace(_CELL_END, _CELL_SEPARATOR)
            for line in "".join(
                f"{cell}{_CELL_END}" for cell in cells
            ).split(_ROW_END)
        ]
        blocks += [
            "\n".join(map(_plain_line, block.splitlines())) for block in (
                table.rstrip("\n"),
                *(" ".join(line.split()) for line in [*lines, rest]),
            ) if block
        ]
    return blocks


def _table_rows(cells: list[str]) -> list[list[str]]:
    """Divide the cells of a table into rows.

    Parameters
    ----------
    cells: list[str]
        The texts in front of all cell marks.

    Returns
    -------
    list[list[str]]
        The rows. None if there is only one row or column, or if the rows
        have different numbers of cells.

    Notes
    -----
    Each cell ends with a mark, and each row with one more. After an empty cell
    this looks the same as at the end of a row. So the number of columns is the
    smallest one with which every row ends where nothing stands before a mark.

    """

    for count in range(1, len(cells) // 2):
        size = count + 1
        if len(cells) % size == 0 and not any(
            cell.strip() for cell in cells[count::size]
        ):
            return [
                cells[start:start + count]
                for start in range(0, len(cells), size)
            ] if count > 1 else []
    return []


def _shown_text(raw: str) -> str:
    """Drop field codes and keep the text each field shows.

    Parameters
    ----------
    raw: str
        Body text with Word's field marks.

    Returns
    -------
    str
        The text without field codes, such as ``HYPERLINK "..."``.

    """

    kept = []
    # One entry per open field: True while in its code part.
    fields: list[bool] = []
    for character in raw:
        if character == _FIELD_BEGIN:
            fields.append(True)
        elif character == _FIELD_SEPARATOR:
            if fields:
                fields[-1] = False
        elif character == _FIELD_END:
            if fields:
                fields.pop()
        elif not any(fields):
            kept.append(character)
    return "".join(kept)
