"""Extract selectable PDF text and expose page-scoped source units.

The specialized reader extracts page text with ``pdfminer.six`` layout
analysis, which builds words from glyph boxes and real font metrics, so word
spacing follows the printed page (``pypdf``'s plain mode splits some
letter-spaced words, such as acronyms, in two). ``pypdf`` checks encryption,
counts pages, and supplies the text when ``pdfminer.six`` cannot parse a
file. The reader cleans problematic characters and joins pages with
form-feed separators. Extraction turns nonblank pages into units labeled
``Page N``. Line numbers refer to the extracted text within a page, not to a
stable visual layout in the PDF.

``read_source_file`` takes only the text that a PDF contains.
``read_pdf_with_ocr``, which project indexing uses, also recognizes scanned
pages and can keep a PDF without text as empty pages. Encrypted files are
rejected. Equations, columns, and reading order are limited by the
underlying text extractor.

Key Features
------------

- **Specialized reading**

    Convert supported PDF page text into the shared ``SourceFile``
    representation.

- **Page provenance**

    Preserve original page numbers even when blank pages yield no unit.

- **Explicit limitations**

    Report unsupported text extraction rather than silently returning an empty
    document.

Module Structure
----------------

- ``read_source_file``

    Extract text from one PDF without executing embedded content.

- ``read_pdf_with_ocr``

    Extract pages, recognizing scanned ones on this computer.

- ``extract_source_units``

    Return one natural unit for each non-empty PDF page.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".pdf"])
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

The packages for recognition are loaded only when a page needs them.

"""

from __future__ import annotations

from collections.abc import Callable
from itertools import count
from pathlib import Path
import re
from typing import Final

from pdfminer import layout as _pdfminer_layout
from pdfminer.high_level import extract_text as _pdfminer_text
from pdfminer.layout import LAParams
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from kilin.sources.extensions import _pdf_ocr
from kilin.repository import _source_access_error
from kilin.sources._extraction import OCR_MODES, _validate_page_records
from kilin.sources.sources import (
    _SourceContentError,
    SourceFile,
    SourceUnit,
    _source_unit,
)

__all__ = [
    "read_source_file",
    "read_pdf_with_ocr",
    "extract_source_units",
]

PAGE_BREAK = "\f"
# Identifies the text extractor in index metadata; changing it re-indexes
# projects that read PDFs, because their extracted text changes.
PDF_TEXT_EXTRACTOR: Final[str] = "pdfminer.six layout v1"
# Glyphs without a Unicode mapping, such as some bullets and math symbols.
_UNMAPPED_GLYPH = re.compile(r"\(cid:\d+\)")
_BLANK_LINES = re.compile(r"\n[ \t]*(?:\n[ \t]*){2,}")
_BOX_NUMBERS = count()


def _box_number(box: object) -> int:
    """Number the text boxes of a page in the order in which they are found.

    Parameters
    ----------
    box: object
        Text box, or a group of them.

    Returns
    -------
    int
        The number of this box, always the same.

    Notes
    -----
    To find the reading order, ``pdfminer.six`` joins the closest boxes
    first. Among pairs at the same distance, as in a table, it takes the one
    with the lowest ``id()``: an address in memory, which differs each time.
    So the same page could give another text in the next reading.

    """

    if not hasattr(box, "kilin_number"):
        box.kilin_number = next(_BOX_NUMBERS)
    return box.kilin_number


# The version of pdfminer.six is fixed, and the module uses ``id()`` for
# nothing else.
_pdfminer_layout.id = _box_number


def read_source_file(target: Path, relative_path: Path) -> SourceFile:
    """Extract text from one PDF without executing embedded content.

    Parameters
    ----------
    target: pathlib.Path
        Absolute PDF path that has already passed the safety checks.
    relative_path: pathlib.Path
        File path relative to the repository root.

    Returns
    -------
    SourceFile
        Extracted pages separated by form-feed characters.

    Raises
    ------
    ValueError
        If the PDF is invalid, encrypted, or contains no extractable text.

    """

    _, pages = _read_native_pages(target, relative_path)
    return _source_file_from_pages(relative_path, pages)


def read_pdf_with_ocr(
    target: Path,
    relative_path: Path,
    *,
    mode: _pdf_ocr.OcrMode = "auto",
    allow_empty: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
    _runtime: _pdf_ocr._OcrRuntime | None = None,
) -> _pdf_ocr.PdfExtraction:
    """Extract PDF text and recognize the pages that need it.

    Parameters
    ----------
    target: pathlib.Path
        Absolute PDF path that has already passed the safety checks.
    relative_path: pathlib.Path
        File path relative to the repository root.
    mode: {"off", "auto", "force"}, optional
        Preserve native extraction, recognize candidate pages, or replace
        native text on every page, respectively. Defaults to ``"auto"``.
    allow_empty: bool, optional
        Preserve empty page records for automatic project ingestion, so
        an unreadable scan need not block other files. Defaults to False.
    progress_callback: Callable[[int, int], None] | None, optional
        Called before recognition of a candidate with its one-based page
        number and total physical pages. Defaults to None.
    _runtime: _OcrRuntime | None, optional
        Internal source-reader batch resources. None uses an independent
        runtime for the document.

    Returns
    -------
    PdfExtraction
        Source text and separate metadata for every physical page.

    Raises
    ------
    ValueError
        If the mode or PDF is invalid, no text is obtained, or force mode
        cannot perform recognition.

    Notes
    -----
    Project indexing retains the metadata for each extracted page.
    Callers must retain its page metadata when using recognized text.
    Automatic mode preserves native text on OCR failures and records the
    diagnostic. The original PDF is never modified.

    """

    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None.")
    if type(allow_empty) is not bool:
        raise ValueError("allow_empty must be a boolean.")
    if mode not in OCR_MODES:
        raise ValueError(f"Invalid PDF OCR mode: {mode!r}")
    if mode == "force":
        # Force mode uses the native parser only to validate the document
        # and count physical pages; it does not depend on glyph extraction.
        reader = _open_pdf(target, relative_path)
        raw = clean = [""] * len(reader.pages)
    else:
        raw, clean = _read_native_pages(target, relative_path)
    pages, metadata = _pdf_ocr._recognize_pages(
        target, raw, clean, mode, _clean_extracted_text, progress_callback,
        runtime=_runtime,
    )
    if mode == "off":
        return _pdf_ocr.PdfExtraction(
            _source_file_from_pages(relative_path, pages), metadata
        )
    if not any(page.strip() for page in pages) and not (
        mode == "auto" and allow_empty
    ):
        diagnostic = next(
            (record.diagnostic for record in metadata if record.diagnostic),
            None,
        )
        message = f"PDF has no extractable text: {relative_path.as_posix()}"
        if diagnostic:
            message += f"; {diagnostic}"
        raise _SourceContentError(message)
    if mode == "auto" and allow_empty:
        return _pdf_ocr.PdfExtraction(
            SourceFile(relative_path, PAGE_BREAK.join(pages)), metadata
        )
    return _pdf_ocr.PdfExtraction(
        _source_file_from_pages(relative_path, pages), metadata
    )


def _read_native_pages(
    target: Path, relative_path: Path
) -> tuple[list[str], list[str]]:
    """Read and normalize native text while retaining raw glyph evidence.

    Parameters
    ----------
    target: pathlib.Path
        Validated PDF path.
    relative_path: pathlib.Path
        Relative path used in diagnostics.

    Returns
    -------
    tuple[list[str], list[str]]
        Raw and cleaned text in physical page order.

    Raises
    ------
    ValueError
        If the PDF is invalid, encrypted, or cannot be parsed.

    """

    reader = _open_pdf(target, relative_path)
    pages = _layout_pages(target, len(reader.pages))
    try:
        if pages is None:
            pages = [page.extract_text() or "" for page in reader.pages]
        clean = [_clean_extracted_text(page) for page in pages]
    except (KeyError, PdfReadError) as error:
        raise _SourceContentError(
            f"Cannot extract PDF text: {relative_path.as_posix()}"
        ) from error
    return pages, clean


def _open_pdf(target: Path, relative_path: Path) -> PdfReader:
    """Validate the native PDF reader before accessing its physical pages.

    Parameters
    ----------
    target: pathlib.Path
        Absolute PDF path.
    relative_path: pathlib.Path
        Relative path used in diagnostics.

    Returns
    -------
    PdfReader
        Open, unencrypted PDF document.

    Raises
    ------
    ValueError
        If the PDF is invalid, unreadable or encrypted.

    """

    try:
        reader = PdfReader(target)
    except (OSError, PdfReadError) as error:
        failure = (
            ValueError if isinstance(error, OSError)
            and not _source_access_error(error) else _SourceContentError
        )
        raise failure(
            f"Cannot read PDF: {relative_path.as_posix()}"
        ) from error

    if reader.is_encrypted:
        raise _SourceContentError(
            f"Encrypted PDF is not supported: {relative_path.as_posix()}"
        )
    return reader


def _source_file_from_pages(
    relative_path: Path, pages: list[str]
) -> SourceFile:
    """Join physical pages without dropping blank page positions.

    Parameters
    ----------
    relative_path: pathlib.Path
        Repository-relative PDF path.
    pages: list[str]
        Text in physical page order.

    Returns
    -------
    SourceFile
        Text with form-feed page separators.

    Raises
    ------
    ValueError
        If the document has no extractable text.

    """

    if not any(page.strip() for page in pages):
        raise _SourceContentError(
            f"PDF has no extractable text; scanned PDFs need OCR: "
            f"{relative_path.as_posix()}"
        )

    return SourceFile(relative_path, PAGE_BREAK.join(pages))


def _layout_pages(target: Path, page_count: int) -> list[str] | None:
    """Extract each page's text with ``pdfminer.six`` layout analysis.

    Parameters
    ----------
    target: pathlib.Path
        PDF to read.
    page_count: int
        Number of pages ``pypdf`` found; the result must match it so page
        numbers stay exact.

    Returns
    -------
    list[str] | None
        One text per page, or None when ``pdfminer.six`` cannot parse the
        file or finds a different number of pages; the caller then uses
        ``pypdf``'s plain extraction.

    """

    try:
        text = _pdfminer_text(str(target), laparams=LAParams())
    except Exception:  # Any parser failure falls back to pypdf.
        return None
    pages = text.split(PAGE_BREAK)
    # pdfminer ends every page, including the last, with a form feed.
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    if len(pages) != page_count:
        return None
    return pages


def _clean_extracted_text(text: str) -> str:
    """Replace malformed PDF Unicode while preserving valid characters.

    PDF font maps can produce isolated UTF-16 surrogate characters. They are
    not valid Unicode text and cannot be passed to a model tokenizer. This
    round trip combines valid surrogate pairs and replaces only isolated ones.
    A form feed inside a page would look like the end of the page, so it
    becomes the end of a line.

    Parameters
    ----------
    text: str
        Text returned by the PDF reader, potentially containing surrogate code
        points.

    Returns
    -------
    str
        Text with surrogate handling normalized by an intermediate UTF-16
        encoding/decoding step.

    """

    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    text = text.replace(PAGE_BREAK, "\n")
    text = _UNMAPPED_GLYPH.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text)


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return one natural unit for each non-empty PDF page.

    Parameters
    ----------
    source_file: SourceFile
        PDF text with form-feed page separators.

    Returns
    -------
    list[SourceUnit]
        Non-empty page units in document order.

    """

    units: list[SourceUnit] = []
    pages = source_file.text.split(PAGE_BREAK)
    metadata = source_file.pdf_pages
    if metadata:
        _validate_page_records(source_file.text, metadata)
    for page_number, page in enumerate(pages, start=1):
        lines = page.splitlines(keepends=True)
        if page and not lines:
            lines = [page]

        unit = _source_unit(
            source_file.path,
            lines,
            1,
            len(lines),
            kind="pdf_page",
            section=f"Page {page_number}",
            pdf_extraction=metadata[page_number - 1] if metadata else None,
        )
        if unit is not None:
            units.append(unit)

    return units
