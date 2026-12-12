"""Preserve physical source coordinates at the evidence boundary.

PDF page numbers are one-based physical positions supplied by the extractor,
not printed page labels. These helpers keep source text separate from the
location metadata used for prompts, identity comparisons and citations.

"""

from __future__ import annotations

from pathlib import Path, PureWindowsPath
import re
from typing import Protocol

from kilin.chunking import Chunk

__all__ = []


class _Passage(Protocol):
    """Common coordinates and text of indexed and saved passages.

    Attributes
    ----------
    path: pathlib.Path
        Source-relative file path.
    start_line: int
        First line in the physical unit.
    end_line: int
        Last line in the physical unit.
    symbol: str | None
        Optional code symbol or source heading.
    text: str
        Original source text.
    cell: int | None
        Notebook cell, when known.

    """

    path: Path
    start_line: int
    end_line: int
    symbol: str | None
    text: str
    cell: int | None


def _page_from_section(path: Path, section: str | None) -> int | None:
    """Return a physical PDF page from exact extractor metadata.

    Parameters
    ----------
    path: pathlib.Path
        Original source path.
    section: str | None
        Source-unit section, such as ``"Page 3"``.

    Returns
    -------
    int | None
        Positive one-based physical page, or None when unknown.

    """

    if path.suffix.lower() != ".pdf" or not section:
        return None
    match = re.fullmatch(r"Page ([1-9][0-9]*)", section)
    if match is None or len(match.group(1)) > 12:
        return None
    return int(match.group(1))


def _page_number(item: _Passage) -> int | None:
    """Read the explicit page or the indexed PDF section, never the text.

    Parameters
    ----------
    item: _Passage
        Indexed chunk or saved evidence.

    Returns
    -------
    int | None
        Physical PDF page, when known.

    """

    if isinstance(item, Chunk):
        return _page_from_section(item.path, item.section)
    return getattr(item, "page", None)


def _chunk_evidence(chunk: Chunk, citation: int) -> dict[str, object]:
    """Convert an original chunk to numbered, provenance-bearing evidence.

    Parameters
    ----------
    chunk: Chunk
        Original indexed passage.
    citation: int
        One-based answer citation number.

    Returns
    -------
    dict[str, object]
        Exact evidence fields, with the physical page when known.

    """

    fields: dict[str, object] = {
        "citation": citation,
        "path": chunk.path,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "symbol": chunk.symbol,
        "text": chunk.text,
        "cell": chunk.cell,
    }
    page = _page_number(chunk)
    if page is not None:
        fields["page"] = page
    return fields


def _source_location(item: _Passage) -> str:
    """Render a source location without confusing local and file lines.

    Parameters
    ----------
    item: _Passage
        Indexed or saved passage.

    Returns
    -------
    str
        Portable path and physical coordinates, with unknown pages explicit.

    """

    path = PureWindowsPath(str(item.path)).as_posix()
    lines = f"{item.start_line}-{item.end_line}"
    page = _page_number(item)
    cell = getattr(item, "cell", None)
    if page is not None:
        return f"{path} | Page {page} | Lines {lines}"
    if cell is not None:
        return f"{path} | Cell {cell} | Lines {lines}"
    if item.path.suffix.lower() == ".pdf":
        return f"{path} | Page unknown | Lines {lines}"
    return f"{path}:{lines}"


def _located_text(item: _Passage) -> str:
    """Add location metadata for model input, not for quotation matching.

    Parameters
    ----------
    item: _Passage
        Original passage.

    Returns
    -------
    str
        Exact text with a separate location header for paginated sources.

    """

    if item.path.suffix.lower() == ".pdf" or item.cell is not None:
        return f"Source: {_source_location(item)}\n{item.text}"
    return item.text


def _legacy_identity(item: _Passage) -> tuple:
    """Identify exact text under the earlier page-less evidence schema.

    Parameters
    ----------
    item: _Passage
        Indexed or saved passage.

    Returns
    -------
    tuple
        Original comparison key without PDF page information.

    """

    return (item.path, item.start_line, item.end_line, item.symbol,
            getattr(item, "cell", None), item.text)


def _exact_evidence_identity(item: _Passage) -> tuple:
    """Identify exact text and all original physical coordinates.

    Parameters
    ----------
    item: _Passage
        Indexed or saved passage.

    Returns
    -------
    tuple
        Exact passage identity, independent of citation number and role.

    """

    return (*_legacy_identity(item), _page_number(item))


def _coordinate_identity(item: _Passage) -> tuple:
    """Preserve distinct pages and cells in ordinary evidence reuse.

    Parameters
    ----------
    item: _Passage
        Indexed or saved passage.

    Returns
    -------
    tuple
        Physical passage identity under the ordinary deduplication rule.

    Notes
    -----
    Keep the established coordinate-only behavior for file-wide text.
    For page-local or cell-local sources retain exact text as well, so
    missing or repeated coordinates cannot discard distinct passages.

    """

    if item.path.suffix.lower() == ".pdf" or item.cell is not None:
        return _exact_evidence_identity(item)
    return (str(item.path), item.start_line, item.end_line)
