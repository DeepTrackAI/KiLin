"""Preserve physical source coordinates at the evidence boundary.

PDF page numbers are one-based physical positions supplied by the extractor,
not printed page labels. These helpers keep source text separate from the
location metadata used for prompts, identity comparisons and citations.

Key Features
------------
- **Physical provenance**

    Preserve PDF pages, notebook cells, source-unit kinds and sections
    when converting indexed chunks to answer evidence.

- **Consistent reference locations**

    Format source coordinates consistently for model prompts and the GUI,
    distinguishing extracted lines from original file lines.

- **Evidence identity**

    Retain distinct physical passages during deduplication and recover
    missing legacy metadata only from a unique compatible indexed passage.

Module Structure
----------------
- ``_chunk_evidence``

    Convert a chunk to numbered evidence without changing its text.

- ``_format_location`` and ``_source_location``

    Describe recorded source coordinates in a common format.

- ``_exact_evidence_identity`` and ``_coordinate_identity``

    Compare passages using their physical provenance.

Examples
--------
>>> from pathlib import Path
>>> import kilin._evidence_provenance
>>> kilin._evidence_provenance._format_location(
...     Path("paper.pdf"), 2, 4, page=3,
... )
'paper.pdf | Page 3 | Lines 2-4'

"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PureWindowsPath
import re
from typing import Protocol

from kilin.chunking import Chunk

__all__ = []

# Raw-document tools can use coordinates other than indexed chunk units.
_RAW_TEXT_KIND = "raw_text"
_EXTRACTED_TEXT_KIND = "extracted_text"
_HTML_CODE_KINDS = frozenset({
    "html_file", "html_context", "html_element", _RAW_TEXT_KIND,
})
_HTML_DOCUMENT_KINDS = frozenset({
    "markdown_section", "markdown_preamble", _EXTRACTED_TEXT_KIND,
})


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
    kind: str | None
        Original source-unit kind, when known.
    section: str | None
        Original source-unit section, when known.

    """

    path: Path
    start_line: int
    end_line: int
    symbol: str | None
    text: str
    cell: int | None
    kind: str | None
    section: str | None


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
        Exact evidence fields, with the original source-unit metadata.

    """

    fields: dict[str, object] = {
        "citation": citation,
        "path": chunk.path,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "symbol": chunk.symbol,
        "text": chunk.text,
        "cell": chunk.cell,
        "kind": chunk.kind,
    }
    if chunk.section is not None:
        fields["section"] = chunk.section
    page = _page_number(chunk)
    if page is not None:
        fields["page"] = page
    return fields


def _html_as_code(kind: str | None) -> bool | None:
    """Recover the HTML reading mode from recorded source-unit metadata.

    Parameters
    ----------
    kind: str | None
        Recorded source-unit kind, not the current project setting.

    Returns
    -------
    bool | None
        True for raw markup, False for extracted document text, or None
        when the original mode is not established.

    """

    if kind in _HTML_CODE_KINDS:
        return True
    if kind in _HTML_DOCUMENT_KINDS:
        return False
    return None


def _format_location(
    path: Path, start_line: int, end_line: int, *,
    page: int | None = None, cell: int | None = None,
    kind: str | None = None, section: str | None = None,
    symbol: str | None = None, name: str | None = None,
) -> str:
    """Render authoritative source coordinates for prompts and the GUI.

    Parameters
    ----------
    path: pathlib.Path
        Original source-relative path.
    start_line: int
        Inclusive one-based first line in the recorded coordinate system.
    end_line: int
        Inclusive one-based last line in the recorded coordinate system.
    page: int | None, optional
        Physical PDF page, when known. Defaults to None.
    cell: int | None, optional
        Physical notebook cell, when known. Defaults to None.
    kind: str | None, optional
        Recorded source-unit kind. Defaults to None.
    section: str | None, optional
        Recorded source-unit section or heading. Defaults to None.
    symbol: str | None, optional
        Recorded source symbol, when known. Defaults to None.
    name: str | None, optional
        Alternative display name, for example a disambiguated short path.

    Returns
    -------
    str
        A location label distinguishing file, extracted, page, and cell
        lines. A section named "Page 7" is not itself a page citation.

    """

    path_label = (name if name is not None else
                  PureWindowsPath(str(path)).as_posix())
    suffix = path.suffix.lower()
    labels = []
    line_label = "Lines"
    if page is not None:
        labels.append(f"Page {page}")
    elif cell is not None:
        labels.append(f"Cell {cell}")
    elif kind == _EXTRACTED_TEXT_KIND or suffix in (".doc", ".docx"):
        line_label = "Extracted lines"
    elif suffix == ".pdf":
        labels.append("Page unknown")
    elif suffix == ".ipynb" and kind != _RAW_TEXT_KIND:
        labels.append("Cell unknown")
    elif suffix == ".html":
        mode = _html_as_code(kind)
        if mode is True:
            line_label = "Source lines"
        elif mode is False:
            line_label = "Extracted lines"
        else:
            line_label = "Lines (reading mode unknown)"

    # A PDF section is its extractor page label. Display it only through
    # the explicit page coordinate; other formats may have real headings.
    pdf_page_section = (
        suffix == ".pdf" and _page_from_section(path, section) is not None
    )
    if section and not pdf_page_section:
        label = "Section"
        if suffix == ".json":
            label = "Key"
        elif suffix == ".bib":
            label = "Entry type"
        elif suffix == ".html" and _html_as_code(kind) is True:
            label = "Element"
        labels.append(f"{label}: {' '.join(section.split())}")

    lines = f"{start_line}-{end_line}"
    if labels or line_label != "Lines":
        labels.append(f"{line_label} {lines}")
        location = " | ".join((path_label, *labels))
    else:
        location = f"{path_label}:{lines}"
    # Some earlier tools used section labels as the symbol. Do not display
    # these twice. Real code symbols retain their existing representation.
    if (symbol and symbol != section
            and not (suffix == ".pdf" and
                     _page_from_section(path, symbol) is not None)):
        location += f" ({symbol})"
    return location


def _source_location(item: _Passage, *, name: str | None = None) -> str:
    """Render an indexed or saved passage using the common formatter.

    Parameters
    ----------
    item: _Passage
        Indexed or saved passage.
    name: str | None, optional
        Alternative display name. Defaults to the original source path.

    Returns
    -------
    str
        Portable source location with the recorded coordinates and metadata.

    """

    return _format_location(
        item.path, item.start_line, item.end_line,
        page=_page_number(item), cell=getattr(item, "cell", None),
        kind=getattr(item, "kind", None),
        section=getattr(item, "section", None), symbol=item.symbol,
        name=name,
    )


def _located_text(item: _Passage) -> str:
    """Add location metadata for model input, not for quotation matching.

    Parameters
    ----------
    item: _Passage
        Original passage.

    Returns
    -------
    str
        Exact text with a separate header when structural or non-file
        coordinates need to be conveyed.

    """

    if _has_structural_location(item):
        return f"Source: {_source_location(item)}\n{item.text}"
    return item.text


def _has_structural_location(item: _Passage) -> bool:
    """Identify passages needing additional structural location labels.

    Parameters
    ----------
    item: _Passage
        Indexed or saved passage.

    Returns
    -------
    bool
        Whether a section, local coordinate or extracted-text mode matters
        beyond ordinary file lines. Simple text keeps its existing format.

    """

    return (
        item.path.suffix.lower() in (".pdf", ".ipynb", ".doc", ".docx",
                                     ".html")
        or getattr(item, "cell", None) is not None
        or getattr(item, "section", None) is not None
        or getattr(item, "kind", None) == _EXTRACTED_TEXT_KIND
    )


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

    return (*_legacy_identity(item), _page_number(item),
            getattr(item, "kind", None), getattr(item, "section", None))


def _unique_indexed_match(
    item: _Passage, candidates: Sequence[Chunk],
) -> Chunk | None:
    """Resolve older evidence against compatible exact indexed passages.

    Parameters
    ----------
    item: _Passage
        Saved passage, possibly missing structural metadata.
    candidates: Sequence[Chunk]
        Indexed candidates sharing the original text and coordinates.

    Returns
    -------
    Chunk | None
        A unique compatible original chunk, or None. Known metadata must
        match; callers must separately verify source identity and scope.

    Notes
    -----
    For historical HTML without a known reading mode, a current index
    cannot establish whether the same bytes were read as markup or text.
    Do not promote those historical references to current evidence.

    """

    kind = getattr(item, "kind", None)
    if item.path.suffix.lower() == ".html" and _html_as_code(kind) is None:
        return None
    page = _page_number(item)
    section = getattr(item, "section", None)
    identity = _legacy_identity(item)
    matches = [
        chunk for chunk in candidates
        if _legacy_identity(chunk) == identity
        and (page is None or _page_number(chunk) == page)
        and (kind is None or chunk.kind == kind)
        and (section is None or chunk.section == section)
    ]
    return matches[0] if len(matches) == 1 else None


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

    if (item.path.suffix.lower() in (".pdf", ".ipynb", ".html")
            or getattr(item, "cell", None) is not None):
        return _exact_evidence_identity(item)
    return (str(item.path), item.start_line, item.end_line)
