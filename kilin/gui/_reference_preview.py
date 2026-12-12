"""Reuse verified source text for interactive reference previews.

This cache belongs to one GUI engine, not to the source index. Repeated
reference clicks avoid expensive PDF, Word and HTML text extraction and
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

Examples
--------
>>> import kilin.gui._reference_preview
>>> cache = kilin.gui._reference_preview._ReferencePreviewCache(
...     max_entries=2,
... )
>>> cache.clear()

The engine creates a cache without reading source files and clears it when
refreshing or closing a project. Reading a reference requires a validated
workspace and an authorized source path.

"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import file_digest
import os
from pathlib import Path
from sys import getsizeof
from typing import Final

from kilin._source_access import selected_source_file
from kilin.sources import SourceFile, SourceUnit, read_repository_files
from kilin.sources.extensions.sources_ipynb import extract_source_units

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
        File metadata from the open handle or its current path.

    Returns
    -------
    tuple[int, ...]
        Device, inode, size, modification and change time. These checks
        supplement content hashing; timestamps alone never authorize reuse.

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
    This is not a filesystem sandbox or a lock against another process.
    Source readers and path validation retain their existing race limits.

    """

    with target.open("rb") as stream:
        before = _file_state(os.fstat(stream.fileno()))
        digest = file_digest(stream, "sha256").hexdigest()
        after = _file_state(os.fstat(stream.fileno()))
    if before != after or after != _file_state(target.stat()):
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
    Calls are sequential, as are ChatEngine reference commands. The cache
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

    def clear(self) -> None:
        """Release all retained source text on project refresh or close."""

        self._entries.clear()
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
            Existing selected-file reader. The engine passes its own reader
            binding; tests can count calls without a model.

        Returns
        -------
        _PreviewSource
            Current file text, physical pages or notebook cell lookup.

        Raises
        ------
        OSError, ValueError
            If the source is missing, unsafe, invalid, or changes during
            extraction. The engine then displays the saved passage.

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
