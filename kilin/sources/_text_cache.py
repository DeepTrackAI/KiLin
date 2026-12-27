"""Keep the extracted text of the sources and decide when it is still valid.

Source bytes, extracted text and retrieval vectors have distinct identities.
This module owns the format of the text cache and the identity of extracted
PDF text; retrieval coordinates reuse, while GUI and tools consume accepted
metadata. No cached source read or status query initiates recognition.

Key Features
------------

- **Representation-aware reuse**

    Invalidate extracted PDF text when its policy or resources change.

- **Source-owned metadata**

    Validate page records and their association with cached text.

- **Accepted-manifest summaries**

    Report recognition and diagnostics for the actual selected sources.

Module Structure
----------------

- ``_pdf_index_metadata``: compute settings affecting PDF extraction.
- ``_read_text_cache`` and ``_write_text_cache``: persistent text cache.
- ``_cache_entry_matches``: compare bytes and extraction identity.
- ``_pdf_ocr_summary`` and ``_cached_pdf_source``: accepted-index views.
- ``_extraction_hashes``: derived source identities for source cards.

Examples
--------
>>> from kilin.sources._text_cache import _pdf_index_metadata
>>> _pdf_index_metadata((".txt",), "auto")
{}

"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Final, TYPE_CHECKING

from kilin.atomic_writes import atomic_write_text
from kilin.sources._extraction import (
    OcrMode, _classify_page_diagnostic, _page_from_data,
    _validate_page_records,
)
from kilin.sources.extensions._pdf_ocr import (
    _ocr_available, _ocr_environment_identity, _ocr_starts,
)
from kilin.sources.extensions.sources_pdf import PDF_TEXT_EXTRACTOR
from kilin.sources.sources import SourceFile

if TYPE_CHECKING:
    from kilin.chunking import Chunk

__all__ = []

_TEXT_CACHE: Final[str] = "source_text.json"
# Raise the version of a format when its reader gives another text, other
# passages or other names in the code graph for the same file: its files are
# then read again once. A format that is not here has version 1. PDFs have
# PDF_TEXT_EXTRACTOR.
_READER_VERSIONS: Final[dict[str, int]] = {
    ".doc": 2, ".docx": 2, ".html": 2, ".ipynb": 2, ".js": 2, ".m": 2,
    ".md": 2, ".py": 2, ".r": 2, ".tex": 2,
}
_PDF_SETTINGS: Final[frozenset[str]] = frozenset((
    "pdf_text_extractor", "pdf_ocr_mode", "pdf_ocr_identity",
))


def _pdf_text_cache_identity(
    mode: OcrMode, *, environment_identity: Callable[[], dict] | None = None,
) -> str:
    """Identify the PDF text representation independently of file bytes.

    Parameters
    ----------
    mode: {"off", "auto", "force"}
        Effective PDF extraction policy.
    environment_identity: callable, optional
        Resource fingerprint provider, defaulting to the local OCR adapter.

    Returns
    -------
    str
        Stable JSON identity including local OCR resources when enabled.

    Raises
    ------
    ValueError
        If the mode is unknown.

    """

    if mode not in ("off", "auto", "force"):
        raise ValueError(f"Invalid PDF OCR mode: {mode!r}")
    identity = {"native": PDF_TEXT_EXTRACTOR, "mode": mode}
    if mode != "off":
        identity["ocr"] = (environment_identity or _ocr_environment_identity)()
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def _source_text_cache_entry(
    source: SourceFile, digest: str, pdf_identity: str | None,
) -> dict[str, object]:
    """Encode extracted text and its provenance as an entry of the cache.

    Parameters
    ----------
    source: SourceFile
        Text and optional physical PDF page metadata.
    digest: str
        SHA-256 of the file, for HTML read as code with a marker.
    pdf_identity: str | None
        Extraction identity for PDFs only, otherwise None.

    Returns
    -------
    dict[str, object]
        JSON-compatible cache record.

    """

    entry = {"sha256": digest, "text": source.text}
    version = _READER_VERSIONS.get(source.path.suffix.lower())
    if version is not None:
        entry["reader"] = version
    if pdf_identity is not None:
        entry["pdf_identity"] = pdf_identity
    if source.pdf_pages:
        _validate_page_records(source.text, source.pdf_pages)
        entry["pdf_pages"] = [asdict(page) for page in source.pdf_pages]
    return entry


def _source_from_text_cache(
    path: Path, entry: dict[str, object],
) -> SourceFile:
    """Restore extracted text without rereading the physical file.

    Parameters
    ----------
    path: pathlib.Path
        Repository-relative source identity.
    entry: dict[str, object]
        Cached text, physical file digest and optional page records.

    Returns
    -------
    SourceFile
        Text and validated extraction metadata.

    Raises
    ------
    ValueError
        If the cached PDF page records disagree with their text.

    """

    text = entry["text"]
    if "pdf_pages" not in entry:
        return SourceFile(path, text)
    records = entry["pdf_pages"]
    if (path.suffix.lower() != ".pdf" or not isinstance(records, list)
            or not records or not isinstance(entry.get("pdf_identity"), str)):
        raise ValueError("Invalid cached PDF extraction metadata.")
    pages = tuple(_page_from_data(record) for record in records)
    _validate_page_records(text, pages)
    return SourceFile(path, text, pages)


def _read_text_cache(indexes: Path) -> dict[str, dict[str, object]]:
    """Read cached extracted source text, ignoring invalid cache entries.

    Parameters
    ----------
    indexes: pathlib.Path
        Folder containing the source-text cache JSON file.

    Returns
    -------
    dict[str, dict[str, object]]
        Cached entries containing ``sha256``, ``text`` and optional PDF
        provenance, keyed by source path. Invalid records are omitted, and
        those of an earlier version of their reader.

    """

    try:
        data = json.loads((indexes / _TEXT_CACHE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    entries = {}
    for name, entry in (data.items() if isinstance(data, dict) else ()):
        if not (isinstance(entry, dict)
                and isinstance(entry.get("sha256"), str)
                and isinstance(entry.get("text"), str)
                and entry.get("reader")
                == _READER_VERSIONS.get(Path(name).suffix.lower())):
            continue
        try:
            if "pdf_pages" in entry:
                _source_from_text_cache(Path(name), entry)
        except (ValueError, TypeError, OverflowError):
            continue
        entries[str(name)] = entry
    return entries


def _write_text_cache(
    indexes: Path, entries: dict[str, dict[str, object]]
) -> None:
    """Save the current source-text cache with an atomic file replacement.

    Parameters
    ----------
    indexes: pathlib.Path
        Index folder in which the cache is stored; created if necessary.
    entries: dict[str, dict[str, object]]
        Current source paths and extracted text metadata. Deleted source
        files are absent from this mapping and so drop out of the cache.

    """

    indexes.mkdir(parents=True, exist_ok=True)
    path = indexes / _TEXT_CACHE
    atomic_write_text(path, json.dumps(entries))


def _pdf_source_names(names: Iterable[str]) -> set[str]:
    """Select physical PDF paths, independently of profile suffix filters.

    Parameters
    ----------
    names: Iterable[str]
        Source-relative file names from a scan or accepted manifest.

    Returns
    -------
    set[str]
        PDF names, including uppercase suffixes and explicit imports.

    """

    return {name for name in names if Path(name).suffix.lower() == ".pdf"}


def _pdf_index_metadata(
    extensions: Iterable[str], mode: OcrMode, selected: Iterable[str] = (),
    *, identity_for: Callable[[OcrMode], str] | None = None,
) -> dict[str, object]:
    """Describe PDF extraction settings without changing saved identities.

    Parameters
    ----------
    extensions: Iterable[str]
        Configured source suffixes.
    mode: OcrMode
        Saved project extraction policy.
    selected: Iterable[str], optional
        Actual selected files, including direct imports. Defaults to empty.
    identity_for: callable, optional
        Index-preparation fingerprint provider. If supplied, include the
        current local resource identity and enforce force-mode availability.
        Otherwise only describe the policy, without inspecting resources.

    Returns
    -------
    dict[str, object]
        Format-specific index metadata; empty when PDFs are not eligible.

    Raises
    ------
    ValueError
        If all pages must be recognized, but the packages or models for it are
        missing.

    """

    if ".pdf" not in extensions and not _pdf_source_names(selected):
        return {}
    result: dict[str, object] = {"pdf_text_extractor": PDF_TEXT_EXTRACTOR}
    if mode != "off":
        result["pdf_ocr_mode"] = mode
        if identity_for is not None:
            if mode == "force" and not _ocr_available():
                raise ValueError(
                    "Forced PDF OCR requires local OCR resources."
                )
            result["pdf_ocr_identity"] = identity_for(mode)
    return result


def _extraction_settings(settings: Mapping[str, object]) -> dict[str, object]:
    """Return only settings belonging to source extraction policy.

    Parameters
    ----------
    settings: Mapping[str, object]
        Prepared index metadata or current configured settings.

    Returns
    -------
    dict[str, object]
        Recognition mode, text extractor and identity of the resources.

    """

    return {key: value for key, value in settings.items()
            if key in _PDF_SETTINGS}


def _extraction_only_change(
    previous: Mapping[str, object] | None, current: Mapping[str, object],
) -> bool:
    """Check whether only the source extraction policy changed.

    Parameters
    ----------
    previous: Mapping[str, object] | None
        Saved index settings, or None without a saved index.
    current: Mapping[str, object]
        Settings that the index would be built with now.

    Returns
    -------
    bool
        True when the vectors of unchanged files other than PDFs stay valid.

    """

    return (previous is not None and previous != current and
            {k: v for k, v in previous.items() if k not in _PDF_SETTINGS}
            == {k: v for k, v in current.items() if k not in _PDF_SETTINGS})


def _cache_entry_matches(
    entry: Mapping[str, object], digest: object, *,
    pdf_identity: str | None = None, require_pages: bool = False,
) -> bool:
    """Verify a cache record against expected bytes and extraction policy.

    Parameters
    ----------
    entry: Mapping[str, object]
        Validated cache entry or empty mapping for a missing entry.
    digest: object
        Expected file digest, with the marker of HTML read as code.
    pdf_identity: str | None, optional
        Expected PDF extraction identity, or None for ordinary byte reuse.
    require_pages: bool, optional
        Require page records for automatic or forced recognition. Defaults
        to False, also preventing native-only reuse of OCR page records.

    Returns
    -------
    bool
        Whether the cache entry belongs to the expected representation.

    """

    if not isinstance(digest, str) or entry.get("sha256") != digest:
        return False
    if pdf_identity is None:
        return True
    return (entry.get("pdf_identity") == pdf_identity
            and bool(entry.get("pdf_pages")) == require_pages)


def _manifest_files(manifest: Mapping[str, object]) -> Mapping:
    """Return the file records of the accepted repository manifest.

    Parameters
    ----------
    manifest: Mapping[str, object]
        Manifest from the repository builder, not the scanner's report.

    Returns
    -------
    Mapping
        Accepted source-relative paths and their content identities.

    Raises
    ------
    ValueError
        If the manifest has no mapping of files.

    """

    files = manifest.get("files", {})
    if not isinstance(files, Mapping):
        raise ValueError("Source manifest files must be a mapping.")
    return files


def _recognition_did_not_start(entry: Mapping[str, object]) -> bool:
    """Tell whether the recognition did not start for pages of a PDF.

    Parameters
    ----------
    entry: Mapping[str, object]
        Validated cache entry or empty mapping for a missing entry.

    Returns
    -------
    bool
        True if a package or a model was missing or did not start. Other
        failures belong to their page, and are the same the next time.

    """

    return any(
        page["diagnostic"] and _classify_page_diagnostic(
            page["diagnostic"], document_has_text=True,
        )[0] == "environment"
        for page in entry.get("pdf_pages", ())
    )


def _pdf_cache_current(
    indexes: Path, manifest: Mapping[str, object], identity: str | None,
) -> bool:
    """Check whether files whose bytes are the same can be read otherwise now.

    Parameters
    ----------
    indexes: pathlib.Path
        Project index directory.
    manifest: Mapping[str, object]
        Current repository content manifest.
    identity: str | None
        Expected OCR-aware extraction identity, or None for native only.

    Returns
    -------
    bool
        False when a PDF has no compatible text, or a file of a format in
        ``_READER_VERSIONS`` no text from the current version of its reader.
        Also False when pages can be recognized now for which the recognition
        did not start before.

    Notes
    -----
    In the last case the text of these PDFs is taken out of the cache, so
    that they are read again. As long as the recognition does not start, they
    keep their text, and are not read each time.

    """

    files = _manifest_files(manifest)
    pdfs = _pdf_source_names(files) if identity is not None else set()
    versioned = {name for name in files
                 if Path(name).suffix.lower() in _READER_VERSIONS}
    if not pdfs and not versioned:
        return True
    entries = _read_text_cache(indexes)
    failed = {name for name in pdfs
              if _recognition_did_not_start(entries.get(name, {}))}
    if failed and _ocr_starts():
        _write_text_cache(indexes, {
            name: entry for name, entry in entries.items()
            if name not in failed
        })
        return False
    return versioned <= entries.keys() and all(_cache_entry_matches(
        entries.get(name, {}), files[name].get("sha256"),
        pdf_identity=identity, require_pages=True,
    ) for name in pdfs)


def _source_extraction_report(
    sources: Iterable[SourceFile],
) -> dict[str, object]:
    """Summarize physical page records already accepted by extraction.

    Parameters
    ----------
    sources: Iterable[SourceFile]
        Extracted sources, with native and recognized page records.

    Returns
    -------
    dict[str, object]
        Recognized document and page counts, original per-page diagnostics,
        classified page outcomes and grouped shared-runtime failures.

    """

    diagnostics = []
    page_diagnostics = []
    environment: dict[str, dict[str, list[int]]] = {}
    recognized_documents = recognized_pages = 0
    for source in sources:
        count = sum(page.method == "ocr" for page in source.pdf_pages)
        recognized_documents += bool(count)
        recognized_pages += count
        path = source.path.as_posix()
        document_has_text = any(
            page.method != "empty" for page in source.pdf_pages
        )
        for page in source.pdf_pages:
            if not page.diagnostic:
                continue
            record = {"path": path, "page": page.page,
                      "message": page.diagnostic}
            diagnostics.append(record)
            scope, severity, message = _classify_page_diagnostic(
                page.diagnostic, document_has_text=document_has_text,
            )
            if scope == "environment":
                environment.setdefault(message, {}).setdefault(
                    path, []
                ).append(page.page)
            else:
                page_diagnostics.append({
                    **record, "message": message, "severity": severity,
                })
    environment_diagnostics = [
        {
            "message": message, "severity": "error",
            "page_count": sum(len(pages) for pages in paths.values()),
            "sources": [{"path": path, "pages": pages}
                        for path, pages in sorted(paths.items())],
        }
        for message, paths in sorted(environment.items())
    ]
    return {
        "recognized_documents": recognized_documents,
        "recognized_pages": recognized_pages, "diagnostics": diagnostics,
        "page_diagnostics": page_diagnostics,
        "environment_diagnostics": environment_diagnostics,
    }


def _pdf_ocr_summary(
    indexes: Path, manifest: Mapping[str, object],
    settings: Mapping[str, object],
) -> dict[str, object]:
    """Summarize only accepted PDFs and their compatible page records.

    Parameters
    ----------
    indexes: pathlib.Path
        Project index directory.
    manifest: Mapping[str, object]
        Accepted repository manifest with a ``files`` mapping.
    settings: Mapping[str, object]
        Settings belonging to the accepted index generation.

    Returns
    -------
    dict[str, object]
        Selected PDF count, recognized documents and pages, diagnostics and
        missing-cache count. No recognition or resource checks are run.

    """

    files = _manifest_files(manifest)
    selected = sorted(_pdf_source_names(files))
    identity = settings.get("pdf_ocr_identity")
    sources = []
    missing = 0
    if identity is not None and selected:
        entries = _read_text_cache(indexes)
        for name in selected:
            entry = entries.get(name, {})
            if not _cache_entry_matches(
                entry, files[name].get("sha256"), pdf_identity=identity,
                require_pages=True,
            ):
                missing += 1
                continue
            sources.append(_source_from_text_cache(Path(name), entry))
    return {
        "selected_pdf_count": len(selected),
        **_source_extraction_report(sources), "missing_cache_count": missing,
    }


def _cached_pdf_source(
    indexes: Path, settings: Mapping[str, object], path: Path, digest: str,
) -> SourceFile | None:
    """Return an accepted PDF extraction without rereading its source.

    Parameters
    ----------
    indexes: pathlib.Path
        Project index directory.
    settings: Mapping[str, object]
        Accepted extraction settings, not the current runtime resources.
    path: pathlib.Path
        Source-relative path whose physical bytes the caller authorized.
    digest: str
        SHA-256 verified by the calling source view.

    Returns
    -------
    SourceFile | None
        Compatible extracted text and metadata; None for native-only policy.

    Raises
    ------
    ValueError
        If the accepted OCR-aware cache is missing or stale.

    """

    identity = settings.get("pdf_ocr_identity")
    if identity is None:
        return None
    entry = _read_text_cache(indexes).get(path.as_posix(), {})
    if not _cache_entry_matches(
        entry, digest, pdf_identity=identity, require_pages=True,
    ):
        raise ValueError(
            "Cached PDF extraction is unavailable; refresh sources."
        )
    return _source_from_text_cache(path, entry)


def _extraction_hashes(
    paths: Iterable[Path], by_path: Mapping[Path, Sequence[Chunk]],
) -> dict[Path, str]:
    """Fingerprint representations whose text may change without new bytes.

    Parameters
    ----------
    paths: Iterable[pathlib.Path]
        Accepted physical source paths, even when no chunks are available.
    by_path: Mapping[pathlib.Path, Sequence[Chunk]]
        Indexed chunks of each file, in their order.

    Returns
    -------
    dict[pathlib.Path, str]
        Digest of the chunk identifiers of each accepted PDF. A PDF without
        chunks has one too, so that a later reading with text differs.

    """

    return {
        path: sha256(json.dumps(
            [chunk.identifier for chunk in by_path.get(path, ())],
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        for path in paths if path.suffix.lower() == ".pdf"
    }
