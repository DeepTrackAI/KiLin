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
rejected. Tables with a caption are written row by row; equations, all other
tables and the reading order are limited by the underlying text extractor.

Key Features
------------

- **Specialized reading**

    Convert supported PDF page text into the shared ``SourceFile``
    representation.

- **Page provenance**

    Preserve original page numbers even when blank pages yield no unit.

- **Tables with their header**

    Keep each table in a passage of its own, and repeat the header in each
    part of a long one.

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

    Return one natural unit for each non-empty PDF page, divided at its tables.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".pdf"])
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

The packages for recognition are loaded only when a page needs them.

"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import re
from typing import Final

from pypdf import PdfReader

from kilin.sources.extensions import _pdf_ocr
from kilin.sources.extensions._pdf_tables import read_texts
from kilin.sources._extraction import (
    OCR_MODES, _readable_signs, _validate_page_records,
)
from kilin.sources._tables import with_table_parts
from kilin.sources.pdf_marks import (
    FINGERPRINT as MARKS_FINGERPRINT, MARKS_KIND, Mark, marks_text,
    split_marks,
)
from kilin.sources.pdf_signs import FINGERPRINT as SIGNS_FINGERPRINT
from kilin.sources.pdf_signs.table import CHARACTERS
from kilin.sources.sources import (
    _SourceContentError,
    SourceFile,
    SourceUnit,
    _read_failure,
    _source_unit,
)

__all__ = [
    "read_source_file",
    "read_pdf_with_ocr",
    "extract_source_units",
]

PAGE_BREAK = "\f"
# Identifies the text extractor in index metadata; changing it re-indexes
# projects that read PDFs, because their extracted text changes. A new entry in
# the table of signs or in that of marks changes it by itself.
PDF_TEXT_EXTRACTOR: Final[str] = (
    f"pdfminer.six layout v6, signs {SIGNS_FINGERPRINT}, "
    f"marks {MARKS_FINGERPRINT}"
)
_BLANK_LINES = re.compile(r"\n[ \t]*(?:\n[ \t]*){2,}")
_CHARACTERS = str.maketrans(dict(CHARACTERS))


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

    _, pages, marks = _read_native_pages(target, relative_path)
    return _source_file_from_pages(relative_path, _with_marks(pages, marks))


def read_pdf_with_ocr(
    target: Path,
    relative_path: Path,
    *,
    mode: _pdf_ocr.OcrMode = "auto",
    allow_empty: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
    _runtime: _pdf_ocr._OcrRuntime | None = None,
) -> SourceFile:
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
    SourceFile
        Source text, with metadata for every physical page.

    Raises
    ------
    ValueError
        If the mode or PDF is invalid, no text is obtained, or force mode
        cannot perform recognition.

    Notes
    -----
    Callers must retain the page metadata when using recognized text.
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
        marks = []
    else:
        raw, clean, marks = _read_native_pages(target, relative_path)
    # A scanned page with nothing but a mark is recognized as well.
    pages, records = _pdf_ocr._recognize_pages(
        target, raw, clean, mode, _clean_extracted_text, progress_callback,
        runtime=_runtime,
    )
    pages = _with_marks(pages, marks)
    if mode == "off":
        return replace(
            _source_file_from_pages(relative_path, pages), pdf_pages=records,
        )
    if not any(page.strip() for page in pages) and not (
        mode == "auto" and allow_empty
    ):
        diagnostic = next(
            (record.diagnostic for record in records if record.diagnostic),
            None,
        )
        message = f"PDF has no extractable text: {relative_path.as_posix()}"
        if diagnostic:
            message += f"; {diagnostic}"
        raise _SourceContentError(message)
    return SourceFile(relative_path, PAGE_BREAK.join(pages), records)


def _read_native_pages(
    target: Path, relative_path: Path
) -> tuple[list[str], list[str], list[Mark]]:
    """Read and normalize native text while retaining raw glyph evidence.

    Parameters
    ----------
    target: pathlib.Path
        Validated PDF path.
    relative_path: pathlib.Path
        Relative path used in diagnostics.

    Returns
    -------
    tuple[list[str], list[str], list[Mark]]
        Raw and cleaned text in physical page order, and the marks that are
        printed around it.

    Raises
    ------
    ValueError
        If the PDF is invalid, encrypted, or cannot be parsed.

    """

    reader = _open_pdf(target, relative_path)
    layout = _layout_pages(target, len(reader.pages))
    try:
        pages, marks = layout or (
            [page.extract_text() or "" for page in reader.pages], [],
        )
        clean = [_clean_extracted_text(page) for page in pages]
    except Exception as error:  # Damage gives errors of many kinds.
        raise _read_failure(
            error, f"Cannot extract PDF text: {relative_path.as_posix()}",
        ) from error
    return pages, clean, marks


def _with_marks(pages: list[str], marks: list[Mark]) -> list[str]:
    """Write the marks of a PDF behind the text of one page.

    Parameters
    ----------
    pages: list[str]
        Text in physical page order.
    marks: list[Mark]
        What is printed around the text.

    Returns
    -------
    list[str]
        The text with the marks as the last paragraph of the first page that
        has text and a mark. A PDF without such a page gets no marks: with
        them alone, a scan would look as if it could be read.

    """

    number = next((
        number for number in sorted({
            number for mark in marks for number in mark.pages
        }) if pages[number - 1].strip()
    ), None)
    if number is None:
        return pages
    text = _clean_extracted_text(marks_text(marks))
    pages = list(pages)
    pages[number - 1] = f"{pages[number - 1].rstrip()}\n\n{text}"
    return pages


def _open_pdf(target: Path, relative_path: Path) -> PdfReader:
    """Open a PDF and find its pages.

    Parameters
    ----------
    target: pathlib.Path
        Absolute PDF path.
    relative_path: pathlib.Path
        Relative path used in diagnostics.

    Returns
    -------
    PdfReader
        Open, unencrypted PDF document, whose pages can be counted.

    Raises
    ------
    ValueError
        If the PDF is invalid, unreadable or encrypted.

    """

    try:
        reader = PdfReader(target)
        encrypted = reader.is_encrypted
        if not encrypted:
            len(reader.pages)
    except Exception as error:  # Damage gives errors of many kinds.
        raise _read_failure(
            error, f"Cannot read PDF: {relative_path.as_posix()}",
        ) from error

    if encrypted:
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


def _layout_pages(
    target: Path, page_count: int,
) -> tuple[list[str], list[Mark]] | None:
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
    tuple[list[str], list[Mark]] | None
        One text per page, and the marks around the text; or None when
        ``pdfminer.six`` cannot parse the file or finds a different number of
        pages. The caller then uses ``pypdf``'s plain extraction.

    """

    try:
        pages, marks = read_texts(target)
    except Exception:  # Any parser failure falls back to pypdf.
        return None
    if len(pages) != page_count:
        return None
    return [page.text for page in pages], marks


def _clean_extracted_text(text: str) -> str:
    """Replace malformed PDF Unicode while preserving valid characters.

    PDF font maps can produce isolated UTF-16 surrogate characters. They are
    not valid Unicode text and cannot be passed to a model tokenizer. This
    round trip combines valid surrogate pairs and replaces only isolated ones.
    A form feed inside a page would look like the end of the page, so it
    becomes the end of a line. Signs that mean the same in every font are
    looked up here as well: recognized text, and that of a PDF which only
    ``pypdf`` can read, comes without its fonts.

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
    text = text.replace(PAGE_BREAK, "\n").translate(_CHARACTERS)
    text = _readable_signs(text)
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
        Non-empty page units in document order. The tables of a page are its
        ``children``, with the text between them. What a publisher prints
        around the text is a unit of its own (``MARKS_KIND``), behind that of
        the first page that has it.

    """

    units: list[SourceUnit] = []
    pages = source_file.text.split(PAGE_BREAK)
    metadata = source_file.pdf_pages
    if metadata:
        _validate_page_records(source_file.text, metadata)
    for page_number, page in enumerate(pages, start=1):
        lines = page.splitlines(keepends=True)
        text, _ = split_marks(page)
        end = len(text.splitlines())
        for kind, first, last in (
            ("pdf_page", 1, end), (MARKS_KIND, end + 1, len(lines)),
        ):
            unit = _source_unit(
                source_file.path, lines, first, last, kind=kind,
                section=f"Page {page_number}",
                pdf_extraction=(
                    metadata[page_number - 1] if metadata else None
                ),
            )
            if unit is not None:
                units.append(with_table_parts(unit))

    return units
