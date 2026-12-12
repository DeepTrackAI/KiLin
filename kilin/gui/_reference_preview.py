"""Reuse verified source text for interactive reference previews.

The desktop preview worker owns its cache, independently of the source
index. Repeated clicks avoid expensive PDF, Word and HTML extraction and
notebook parsing. Each lookup still validates the workspace path and checks
current file content. The ordinary source reader remains authoritative.

Key Features
------------
- Lazy, bounded least-recently-used cache of extracted source text.
- Physical PDF page and notebook cell access without relocating evidence.
- Content-based invalidation, including edits that preserve file size and
  modification time. No persistent cache files or model calls.

Module Structure
----------------
- ``_ReferencePreviewCache``: GUI-owned source reader and cache.
- ``_PreviewSource``: extracted text and optional page or cell lookup.
- ``_PreviewTurns``: evidence snapshots of the active and viewed chats.
- ``_preview_saved_evidence``: shared read-only source preview operation.

Examples
--------
>>> import kilin.gui._reference_preview
>>> cache = kilin.gui._reference_preview._ReferencePreviewCache(
...     max_entries=2,
... )

The desktop keeps only evidence from committed turns already delivered to
its view; it never consults the live answering session. A preview validates
workspace ownership and the source path again before reading.

"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import file_digest
import os
from pathlib import Path
from sys import getsizeof
from typing import Final

from kilin._evidence_provenance import (
    _EXTRACTED_TEXT_KIND, _RAW_TEXT_KIND, _html_as_code, _source_location,
)
from kilin._source_access import selected_source_file
from kilin.conversation_format import _validate_evidence
from kilin.project import open_project
from kilin.project_layout import validate_project_sources
from kilin.rag import Evidence
from kilin.sources import SourceFile, SourceUnit, read_repository_files
from kilin.sources.extensions.sources_ipynb import extract_source_units
from kilin.workspace import _source_records

__all__ = []

# Keep the cache small even when a project has many large documents. The
# byte budget estimates retained Python objects, not total process memory.
_MAX_ENTRIES: Final[int] = 32
_MAX_BYTES: Final[int] = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class _PreviewSource:
    """Current source text prepared for a preview, not saved evidence.

    Attributes
    ----------
    text: str
        File-wide text from the original reader. Empty for parsed notebooks,
        whose JSON and outputs are not retained.
    pages: tuple[str, ...] | None
        Physical PDF pages in extractor order, including empty pages.
    cells: dict[int, SourceUnit] | None
        Nonempty original notebook units keyed by physical cell number.
        Treat this private lookup as read-only.

    """

    text: str
    pages: tuple[str, ...] | None = None
    cells: dict[int, SourceUnit] | None = None

    def retained_bytes(self) -> int:
        """Estimate memory retained by this cached representation.

        Returns
        -------
        int
            Size of the record, strings and page/cell containers, including
            notebook unit metadata. Shared objects may be counted twice.

        """

        size = getsizeof(self) + getsizeof(self.text)
        if self.pages is not None:
            size += getsizeof(self.pages)
            size += sum(getsizeof(page) for page in self.pages)
        if self.cells is not None:
            size += getsizeof(self.cells)
            for number, unit in self.cells.items():
                size += getsizeof(number) + getsizeof(unit)
                size += sum(getsizeof(value) for value in (
                    unit.text, unit.path, unit.kind, unit.section,
                    unit.symbol, unit.children,
                ))
        return size


@dataclass(frozen=True, slots=True)
class _CacheEntry:
    """Associate extracted text with the bytes from which it was read.

    Attributes
    ----------
    digest: str
        SHA-256 of the current physical source file.
    source: _PreviewSource
        Prepared source text.
    size: int
        Estimated retained size used for eviction.

    """

    digest: str
    source: _PreviewSource
    size: int


def _file_state(stat: os.stat_result) -> tuple[int, ...]:
    """Identify a physical file and detectable changes during a read.

    Parameters
    ----------
    stat: os.stat_result
        File metadata obtained from an open file descriptor.

    Returns
    -------
    tuple[int, ...]
        Device, inode, size, modification time and descriptor ctime.
        These checks supplement content hashing; timestamps alone never
        authorize reuse.

    """

    return (stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def _source_digest(target: Path) -> str:
    """Hash current file bytes, rejecting detectable concurrent changes.

    Parameters
    ----------
    target: pathlib.Path
        Previously validated regular workspace file.

    Returns
    -------
    str
        SHA-256 digest of the bytes read from the file.

    Raises
    ------
    OSError
        If the file cannot be opened, read or checked.
    ValueError
        If its identity or state changes while it is hashed.

    Notes
    -----
    File-state comparisons use only descriptor metadata, because Windows
    path-based stat and fstat may report different ctime values. Reopening
    the current path while the original handle is open also checks file
    identity without comparing metadata from different APIs.

    This is not a filesystem sandbox or a lock against another process.
    Source readers and path validation retain their existing race limits.

    """

    with target.open("rb") as stream:
        before = _file_state(os.fstat(stream.fileno()))
        digest = file_digest(stream, "sha256").hexdigest()
        after = _file_state(os.fstat(stream.fileno()))
        # Reopen the current path using the same metadata API. On Windows,
        # stat() and fstat() may disagree on ctime for an unchanged file.
        with target.open("rb") as current:
            current_state = _file_state(os.fstat(current.fileno()))
    if before != after or after != current_state:
        raise ValueError("Source file changed during preview.")
    return digest


class _ReferencePreviewCache:
    """Read and retain expensive preview text for the active GUI project.

    Parameters
    ----------
    max_entries: int, optional
        Maximum number of cached source/mode pairs. Defaults to 32.
    max_bytes: int, optional
        Estimated retained-text budget in bytes. Defaults to 16 MiB.
        A source larger than the budget is read but never retained.

    Notes
    -----
    Calls on each cache instance are sequential. The cache
    does not establish access to a source: the caller first authorizes the
    saved citation and validates the current project ownership. Each read
    additionally resolves that exact source through the core path helper.
    Historical source paths never grant access to external original files.

    """

    def __init__(
        self, max_entries: int = _MAX_ENTRIES, max_bytes: int = _MAX_BYTES,
    ) -> None:
        """Initialize an empty bounded cache, without reading any files.

        Parameters
        ----------
        max_entries: int, optional
            Positive maximum number of retained entries. Defaults to 32.
        max_bytes: int, optional
            Positive estimated retained-byte limit. Defaults to 16 MiB.

        Raises
        ------
        ValueError
            If either limit is not a positive integer.

        """

        if (type(max_entries) is not int or max_entries <= 0
                or type(max_bytes) is not int or max_bytes <= 0):
            raise ValueError("Preview cache limits must be positive integers.")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._entries: OrderedDict[tuple[Path, Path, bool, bool],
                                   _CacheEntry] = OrderedDict()
        self._bytes = 0

    def _discard(self, key: tuple[Path, Path, bool, bool]) -> None:
        """Remove a cached entry and its retained-size contribution.

        Parameters
        ----------
        key: tuple
            Source root, relative file path, reading mode and cell mode.

        """

        entry = self._entries.pop(key, None)
        if entry is not None:
            self._bytes -= entry.size

    def read(
        self, project_root: Path, source_root: Path, path: Path, *,
        as_code: bool, notebook_cells: bool = False,
        reader: Callable[..., list[SourceFile]] = read_repository_files,
    ) -> _PreviewSource:
        """Read one authorized preview operand or reuse verified text.

        Parameters
        ----------
        project_root: pathlib.Path
            Active workspace root, whose ownership the caller validated.
        source_root: pathlib.Path
            Validated canonical source directory of that workspace.
        path: pathlib.Path
            Source-relative path of the authorized saved citation.
        as_code: bool
            Original reading mode, including raw versus converted HTML.
        notebook_cells: bool, optional
            Use the notebook adapter's physical code/Markdown cells instead
            of retaining raw JSON. Defaults to False.
        reader: callable, optional
            Selected-file reader. Defaults to the original source reader;
            tests can count calls without an actual document parser.

        Returns
        -------
        _PreviewSource
            Current file text, physical pages or notebook cell lookup.

        Raises
        ------
        OSError, ValueError
            If the source is missing, unsafe, invalid, or changes during
            extraction. The preview then displays the saved passage.

        Notes
        -----
        Only expensive converted documents and parsed notebooks are cached.
        Ordinary text and raw markup keep the existing inexpensive read path.
        Cold PDF extraction is unchanged so its page/line semantics and
        document-wide fallback to the alternate parser remain authoritative.
        Hash every cacheable file on access and again after extraction on a
        miss, rather than assuming that a file's timestamps imply identity.

        """

        key = (source_root, path, as_code, notebook_cells)
        # The authorized operand is the saved citation, not an arbitrary
        # filename supplied by the frontend. Recheck all path components on
        # hits as well as misses; a deleted or linked file is not a hit.
        target = selected_source_file(
            project_root, source_root, path, (path,),
        )
        if target is None:
            self._discard(key)
            raise ValueError("Reference source is unavailable or unsafe.")
        suffix = path.suffix.lower()
        cacheable = (
            suffix in (".pdf", ".doc", ".docx")
            or (suffix == ".html" and not as_code)
            or notebook_cells
        )
        report = {"repository": str(source_root),
                  "selected_files": [path.as_posix()]}
        if not cacheable:
            return _PreviewSource(reader(report, as_code=as_code)[0].text)

        try:
            digest = _source_digest(target)
        except (OSError, ValueError):
            self._discard(key)
            raise
        entry = self._entries.get(key)
        if entry is not None and entry.digest == digest:
            self._entries.move_to_end(key)
            return entry.source

        # Do not keep an old extraction after any detected source change,
        # even if the new version fails to parse.
        self._discard(key)
        source = reader(report, as_code=as_code)[0]
        if notebook_cells:
            cells = {unit.cell: unit for unit in extract_source_units(source)
                     if unit.cell is not None}
            prepared = _PreviewSource("", cells=cells)
        elif suffix == ".pdf":
            prepared = _PreviewSource(
                source.text, pages=tuple(source.text.split("\f")),
            )
        else:
            prepared = _PreviewSource(source.text)
        if (selected_source_file(project_root, source_root, path, (path,))
                != target or _source_digest(target) != digest):
            raise ValueError("Source file changed during extraction.")

        size = prepared.retained_bytes() + getsizeof(key) + getsizeof(digest)
        if size <= self._max_bytes:
            while (len(self._entries) >= self._max_entries
                   or self._bytes + size > self._max_bytes):
                self._discard(next(iter(self._entries)))
            self._entries[key] = _CacheEntry(digest, prepared, size)
            self._bytes += size
        return prepared


def _preview_saved_evidence(
    cache: _ReferencePreviewCache, project_root: Path,
    evidence: Evidence, *,
    reader: Callable[..., list[SourceFile]] = read_repository_files,
) -> dict[str, object]:
    """Read current context for an already authorized evidence record.

    Parameters
    ----------
    cache: _ReferencePreviewCache
        Source cache owned by the calling preview reader.
    project_root: pathlib.Path
        Captured workspace, never a path supplied by a citation request.
    evidence: Evidence
        Exact saved evidence selected by conversation and citation identity.
    reader: callable, optional
        Original source reader. Defaults to ``read_repository_files``.

    Returns
    -------
    dict[str, object]
        Source path, location and highlighted source lines, or the saved
        excerpt when context is unavailable.

    Notes
    -----
    This operation does not open a RAG session, modify a project, or call
    a model. Expected source/ownership failures use the saved passage.

    """

    try:
        current = open_project(project_root)
        source_root = validate_project_sources(current.root, current.source)
        _source_records(current.root, allow_mirror=True)
        suffix = evidence.path.suffix.lower()
        # HTML is the only adapter with distinct code and document readers.
        # Use the saved mode, not the current project's indexing policy.
        as_code = _html_as_code(evidence.kind) if suffix == ".html" else False
        if as_code is None:
            # A changed profile cannot determine the old reading mode.
            preview = _saved_reference_context(
                evidence.text, evidence.start_line,
                "HTML reading mode unknown; showing the saved passage.",
            )
        elif (suffix == ".ipynb" and evidence.cell is None
              and evidence.kind != _RAW_TEXT_KIND):
            preview = _saved_reference_context(
                evidence.text, evidence.start_line,
                "Notebook cell unknown; showing the saved passage.",
            )
        else:
            source = cache.read(
                current.root, source_root, evidence.path,
                as_code=as_code,
                notebook_cells=(suffix == ".ipynb"
                                and evidence.cell is not None),
                reader=reader,
            )
            # Cell lookup is independent of raw notebook JSON lines.
            # Known structural metadata must still match that cell.
            unit = (source.cells or {}).get(evidence.cell)
            cell_text = None
            if (unit is not None
                    and evidence.kind in (None, unit.kind)
                    and evidence.section in (None, unit.section)):
                cell_text = unit.text
            # Raw-document writing checks use continuous extracted lines
            # rather than the index's page-local PDF coordinates.
            extracted = evidence.kind == _EXTRACTED_TEXT_KIND
            preview = _reference_context(
                source.text, evidence.text,
                evidence.start_line, evidence.end_line,
                suffix == ".pdf" and not extracted,
                evidence.cell, page=evidence.page,
                exact_lines=(extracted or suffix in
                             (".doc", ".docx", ".html")),
                pages=source.pages, cell_text=cell_text,
            )
    except (OSError, ValueError, IndexError):
        preview = _saved_reference_context(
            evidence.text,
            evidence.start_line,
            "Source file unavailable; showing the saved passage.",
            page=evidence.page,
        )
    location = _source_location(replace(
        evidence, page=preview["page"],
        start_line=preview["start_line"], end_line=preview["end_line"],
    ))
    return {
        "path": evidence.path.as_posix(), "location": location, **preview,
    }


def _reference_context(
    text: str,
    excerpt: str,
    start_line: int,
    end_line: int,
    pdf: bool,
    cell: int | None = None,
    *,
    page: int | None = None,
    exact_lines: bool = False,
    pages: tuple[str, ...] | None = None,
    cell_text: str | None = None,
) -> dict[str, object]:
    """Find the retrieved text and return a small, numbered line window.

    PDF line numbers restart on each extracted page. When a physical
    page is saved, check only that page at the original line coordinates.

    A notebook cell (``cell`` is not None) is never searched for in raw
    ``.ipynb`` JSON. Its lines are local to the recorded cell. When the
    current cell text is supplied by the notebook extractor, verify the
    recorded range within that cell; otherwise show the saved excerpt.

    Parameters
    ----------
    text: str
        Current extracted source text, with form-feed-separated pages for a
        PDF.
    excerpt: str
        Exact excerpt saved with the original evidence record.
    start_line: int
        Inclusive one-based first evidence line in its source coordinate
        system.
    end_line: int
        Inclusive one-based last evidence line in its source coordinate system.
    pdf: bool
        Whether source text represents page-separated PDF extraction.
    cell: int | None, optional
        Optional one-based notebook cell number. Defaults to ``None``.
    page: int | None, optional
        Saved one-based physical PDF page. Defaults to ``None``.
    exact_lines: bool, optional
        Require the recorded file-wide line range to match. Used when a
        reader has transformed the source, or when HTML has two modes.
        Defaults to False; page-local previews retain their own check.
    pages: tuple[str, ...] | None, optional
        Already separated physical PDF pages, from the same extracted text.
        Avoids splitting the whole document for each citation. Defaults to
        ``None``; ignored when ``pdf`` is False.
    cell_text: str | None, optional
        Current text of the verified notebook cell, from its original unit.
        Defaults to ``None``; ignored when ``cell`` is None.

    Returns
    -------
    dict[str, object]
        Dictionary describing numbered surrounding lines, highlighted evidence,
        optional page, and an explanatory note.

    Notes
    -----
    For older PDF evidence without a page, a unique current text match
    can be shown but is not historical page provenance. Never choose the
    first of multiple matching pages. Plain text retains its line-range
    fallback. Notebook previews preserve cell-local coordinates.

    """

    needle = excerpt.strip("\r\n")
    if cell is not None:
        note = (f"Notebook cell {cell}; line numbers are local to this cell, "
                "not the file.")
        if cell_text is not None:
            lines = cell_text.splitlines()
            cell_needle = "\n".join(needle.splitlines())
            if (cell_needle and 1 <= start_line <= end_line <= len(lines)
                    and cell_needle in
                    "\n".join(lines[start_line - 1:end_line])):
                return _numbered_reference_lines(
                    lines, start_line, end_line, None, note,
                )
        return _saved_reference_context(
            excerpt, start_line,
            f"{note} Showing the saved passage; its original cell or line "
            "range could not be verified.",
        )

    if exact_lines and not pdf:
        lines = text.splitlines()
        if (needle and 1 <= start_line <= end_line <= len(lines)
                and needle in "\n".join(lines[start_line - 1:end_line])):
            return _numbered_reference_lines(
                lines, start_line, end_line, None, "",
            )
        return _saved_reference_context(
            excerpt, start_line,
            "Saved passage; its original line range could not be verified.",
        )
    if not pdf:
        pages = (text,)
    elif pages is None:
        pages = tuple(text.split("\f"))
    if pdf and page is not None:
        if 1 <= page <= len(pages):
            lines = pages[page - 1].splitlines()
            if (
                needle and 1 <= start_line <= end_line <= len(lines)
                and needle in "\n".join(lines[start_line - 1:end_line])
            ):
                return _numbered_reference_lines(
                    lines, start_line, end_line, page, "",
                )
        return _saved_reference_context(
            excerpt, start_line,
            "Saved passage; its original PDF page could not be verified.",
            page=page,
        )

    matches = []
    for page_number, page_text in enumerate(pages, start=1):
        position = page_text.find(needle) if needle else -1
        if position < 0:
            continue
        first = page_text[:position].count("\n") + 1
        last = first + needle.count("\n")
        matches.append((page_number, first, last))
        if not pdf or len(matches) > 1:
            break
    if len(matches) == 1:
        page_number, first, last = matches[0]
        return _numbered_reference_lines(
            pages[page_number - 1].splitlines(), first, last,
            page_number if pdf else None,
            ("Current text match; original PDF page was not recorded."
             if pdf else ""),
        )

    # Plain text keeps stable file-wide line numbers even if a reader has
    # normalized whitespace since the index was built.
    if not pdf and 1 <= start_line <= end_line <= len(pages[0].splitlines()):
        return _numbered_reference_lines(
            pages[0].splitlines(),
            start_line,
            end_line,
            None,
            "",
        )
    return _saved_reference_context(
        excerpt,
        start_line,
        "Showing the saved passage; surrounding file lines are unavailable.",
    )


def _numbered_reference_lines(
    lines: list[str],
    start_line: int,
    end_line: int,
    page: int | None,
    note: str,
) -> dict[str, object]:
    """Keep a little context around the cited range.

    Parameters
    ----------
    lines: list[str]
        Current source-file or PDF-page text split into lines.
    start_line: int
        Inclusive one-based first evidence line in its source coordinate
        system.
    end_line: int
        Inclusive one-based last evidence line in its source coordinate system.
    page: int | None
        Optional one-based PDF page number displayed with the preview.
    note: str
        Explanation shown with the preview when original source context is
        unavailable or uses special coordinates.

    Returns
    -------
    dict[str, object]
        Preview dictionary containing page, start_line, end_line, note, and
        numbered lines with highlighted flags.

    Notes
    -----
    Includes up to five surrounding lines on either side, clipped to the
    current text bounds.

    """

    first = max(1, start_line - 5)
    last = min(len(lines), end_line + 5)
    return {
        "page": page,
        "start_line": start_line,
        "end_line": end_line,
        "note": note,
        "lines": [
            {
                "number": number,
                "text": lines[number - 1],
                "highlighted": start_line <= number <= end_line,
            }
            for number in range(first, last + 1)
        ],
    }


def _saved_reference_context(
    excerpt: str,
    start_line: int,
    note: str,
    *,
    page: int | None = None,
) -> dict[str, object]:
    """Preserve a usable preview when the copied source cannot be read.

    Parameters
    ----------
    excerpt: str
        Exact excerpt saved with the original evidence record.
    start_line: int
        Inclusive one-based first evidence line in its source coordinate
        system.
    note: str
        Explanation shown with the preview when original source context is
        unavailable or uses special coordinates.
    page: int | None, optional
        Original saved PDF page, even if current source text is unavailable.
        Defaults to ``None``.

    Returns
    -------
    dict[str, object]
        Preview of the saved excerpt with line numbering beginning at
        start_line and the supplied explanatory note.

    """

    lines = excerpt.splitlines() or [excerpt]
    return {
        "page": page,
        "start_line": start_line,
        "end_line": start_line + len(lines) - 1,
        "note": note,
        "lines": [
            {
                "number": start_line + offset,
                "text": text,
                "highlighted": True,
            }
            for offset, text in enumerate(lines)
        ],
    }


class _PreviewTurns:
    """Authorize reference requests from committed, displayed turns only.

    The desktop thread owns the snapshots. A worker receives an immutable
    Evidence record, never the live snapshots or an arbitrary request path.
    Active answers are appended only on the committed ``answered`` event;
    viewing another chat replaces its independent read-only snapshot.

    """

    def __init__(self) -> None:
        """Initialize two empty conversation snapshots."""

        self.active_id = ""
        self.active: list[tuple[str, tuple[Evidence, ...]]] = []
        self.viewed_id = ""
        self.viewed: list[tuple[str, tuple[Evidence, ...]]] = []

    @staticmethod
    def _turn(turn: dict) -> tuple[str, tuple[Evidence, ...]]:
        """Retain only committed turn identity and original evidence.

        Parameters
        ----------
        turn: dict
            Engine-delivered or validated saved conversation turn.

        Returns
        -------
        tuple
            Turn UUID and immutable evidence records. The record's answer,
            question, parameters, and trace are not retained. Populate the
            derived GUI location for both engine and saved-file turns.

        """

        items = []
        for item in turn["evidence"]:
            record = dict(item)
            # The GUI location is derived, never persisted provenance.
            record.pop("location", None)
            _validate_evidence(record)
            record["path"] = Path(record["path"])
            evidence = Evidence(**record)
            item["location"] = _source_location(evidence)
            items.append(evidence)
        return turn["conversation_turn_uuid"], tuple(items)

    def set_active(self, conversation_id: str, turns: list[dict]) -> None:
        """Replace the active conversation and leave read-only mode.

        Parameters
        ----------
        conversation_id: str
            Registered active conversation ID supplied by the engine.
        turns: list[dict]
            Its committed turns supplied by the engine.

        """

        snapshot = [self._turn(turn) for turn in turns]
        self.active_id = conversation_id
        self.active = snapshot
        self.viewed_id = ""
        self.viewed = []

    def append_active(self, turn: dict) -> None:
        """Append an answer to the active chat, not the viewed chat.

        Parameters
        ----------
        turn: dict
            Newly committed answer received from the engine.

        """

        if self.active_id:
            self.active.append(self._turn(turn))

    def set_viewed(
        self, conversation_id: str, turns: list[dict] | None,
    ) -> None:
        """Replace the separately displayed read-only conversation.

        Parameters
        ----------
        conversation_id: str
            Registered ID of the chat read from local conversation storage.
        turns: list[dict] | None
            Validated saved turns, or None when the chat cannot be read.

        """

        snapshot = [self._turn(turn) for turn in turns or []]
        self.viewed_id = conversation_id if turns is not None else ""
        self.viewed = snapshot

    def evidence(
        self, conversation_id: str, turn_uuid: str, turn_index: int,
        citation: int,
    ) -> Evidence:
        """Resolve one exact citation without consulting the answer engine.

        Parameters
        ----------
        conversation_id: str
            Active or separately displayed conversation ID.
        turn_uuid: str
            Saved turn UUID, including for inherited branch turns.
        turn_index: int
            Zero-based position in this specific conversation.
        citation: int
            Original positive evidence number, not its display label.

        Returns
        -------
        Evidence
            Validated, immutable source record from that exact turn.

        Raises
        ------
        ValueError
            If the conversation, turn or citation does not match uniquely.

        """

        if (not conversation_id or not turn_uuid
                or type(turn_index) is not int or turn_index < 0
                or type(citation) is not int or citation < 1):
            raise ValueError("Reference not found.")
        if conversation_id == self.active_id:
            turns = self.active
        elif conversation_id == self.viewed_id:
            turns = self.viewed
        else:
            raise ValueError("Reference not found.")
        if turn_index >= len(turns) or turns[turn_index][0] != turn_uuid:
            raise ValueError("Reference not found.")
        matches = [item for item in turns[turn_index][1]
                   if item.citation == citation]
        if len(matches) != 1:
            raise ValueError("Reference not found.")
        return matches[0]
