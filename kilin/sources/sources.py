"""Read selected repository files and extract provenance-bearing text units.

The reader consumes a scan report and checks resolved file containment before
reading. Text files use UTF-8; format-specific readers may transform binary
sources such as PDFs into text. Extraction discovers a suffix-specific hook,
otherwise retaining the whole nonblank file as one source unit.

Paths identify source files relative to the scanned repository. Line ranges
are inclusive and one-based. Their coordinate system follows the extractor:
ordinary text uses file lines, notebooks use cell-local lines, and PDFs use
page-local lines with a page label in ``section``. These distinctions must be
preserved by callers presenting citations. No source code is executed.

Key Features
------------

- **Selected-file reading**

    Read the paths listed in a scan report and validate reader results.

- **Extension dispatch**

    Load hooks by file suffix, falling back only when the hook module itself is
    absent.

- **Text or code**

    Read a format such as HTML as the text a reader sees, or, with
    ``as_code=True``, as written, with an extension's
    ``extract_code_units``.

- **Structured units**

    Carry symbols, sections, cell numbers, child units, and line ranges into
    retrieval preparation.

- **Progress callbacks**

    Notify callers after each input file without suppressing their callback
    errors.

Module Structure
----------------

- ``SourceFile``

    One repository file converted to text.

- ``SourceUnit``

    One natural section of a source file.

- ``read_repository_files``

    Read files selected by kilin.repository.scan_repository.

- ``extract_source_units``

    Identify natural source units without executing source code.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository")
>>> files = kilin.read_repository_files(report)
>>> units = kilin.extract_source_units(files)

"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path, PurePosixPath
from types import ModuleType

from kilin.repository import _source_access_error
from kilin.sources._extraction import (
    OCR_MODES, OcrMode, PdfPageExtraction,
)

__all__ = [
    "SourceFile",
    "SourceUnit",
    "read_repository_files",
    "extract_source_units",
]

EXTENSION_PACKAGE = "kilin.sources.extensions"


class _SourceContentError(ValueError):
    """Signal expected invalid document content, not a broken reader."""


def _read_failure(error: Exception, message: str) -> ValueError:
    """Return the error for a file that its reader could not open.

    Parameters
    ----------
    error: Exception
        What the library for the format raised.
    message: str
        Message for the user, with the path of the file.

    Returns
    -------
    ValueError
        ``_SourceContentError`` if the file is damaged or cannot be accessed.
        Libraries also raise an ``OSError`` without a number for a damaged
        file. One with a number, such as too many open files, does not concern
        the file, so it gives a plain ``ValueError``.

    """

    if (isinstance(error, OSError) and error.errno is not None
            and not _source_access_error(error)):
        return ValueError(message)
    return _SourceContentError(message)


@dataclass(frozen=True, slots=True)
class SourceFile:
    """One repository file converted to text.

    Parameters
    ----------
    path: pathlib.Path
        File path relative to the repository root.
    text: str
        UTF-8 text or text extracted from a document.
    pdf_pages: tuple[PdfPageExtraction, ...], optional
        Metadata for every physical PDF page, including empty pages.
        Defaults to an empty tuple when extraction provenance is unknown.

    Attributes
    ----------
    path: pathlib.Path
        File path relative to the repository root.
    text: str
        UTF-8 text or text extracted from a document.
    pdf_pages: tuple[PdfPageExtraction, ...]
        Ordered PDF extraction metadata, when recorded.

    """

    path: Path
    text: str
    pdf_pages: tuple[PdfPageExtraction, ...] = ()


@dataclass(frozen=True, slots=True)
class SourceUnit:
    """One natural section of a source file.

    Parameters
    ----------
    path: pathlib.Path
        File path relative to the repository root.
    text: str
        Exact source text covered by this unit.
    start_line: int
        First one-based source line.
    end_line: int
        Last one-based source line.
    kind: str
        Unit type, such as python_function or markdown_section.
    symbol: str | None, optional
        Class, method, function, or section name when available. Defaults to
        ``None``.
    section: str | None, optional
        Document section or PDF page name when available. Defaults to ``None``.
    cell: int | None, optional
        One-based notebook cell number when available. Defaults to ``None``.
    children: tuple[SourceUnit, ...], optional
        Smaller natural units used only when this unit is too large. Defaults
        to ``()``.
    pdf_extraction: PdfPageExtraction | None, optional
        Extraction metadata for the physical PDF page, if recorded.
        Defaults to ``None``.

    Attributes
    ----------
    path: pathlib.Path
        File path relative to the repository root.
    text: str
        Exact source text covered by this unit.
    start_line: int
        First one-based source line.
    end_line: int
        Last one-based source line.
    kind: str
        Unit type, such as python_function or markdown_section.
    symbol: str | None
        Class, method, function, or section name when available.
    section: str | None
        Document section or PDF page name when available.
    cell: int | None
        One-based notebook cell number when available.
    children: tuple[SourceUnit, ...]
        Smaller natural units used only when this unit is too large.
    pdf_extraction: PdfPageExtraction | None
        Physical-page extraction metadata, independent of source text.

    Notes
    -----
    Frozen/slotted fields describe provenance; no text is executed. Line
    coordinates are file-local for ordinary text, cell-local for notebooks, and
    page-local for PDFs. Use cell and section to interpret those coordinates.
    Children can cover structural portions of a parent unit and are used when
    chunking oversized units. Extensions must preserve the source path for
    each unit and its children.

    """

    path: Path
    text: str
    start_line: int
    end_line: int
    kind: str
    symbol: str | None = None
    section: str | None = None
    cell: int | None = None
    children: tuple[SourceUnit, ...] = ()
    pdf_extraction: PdfPageExtraction | None = None


def read_repository_files(
    report: dict[str, object],
    *,
    as_code: bool = False,
    pdf_ocr_mode: OcrMode = "off",
    allow_empty_pdfs: bool = False,
    ocr_progress_callback: Callable[[Path, int, int], None] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    _on_unreadable: Callable[[Path, Exception], None] | None = None,
) -> list[SourceFile]:
    """Read files selected by kilin.repository.scan_repository.

    Paths are checked again immediately before reading. Known binary formats
    may provide their own reader; other files must be UTF-8 text.

    Parameters
    ----------
    report: dict[str, object]
        Repository scan report.
    as_code: bool, optional
        Read files as code: a format that can be read either as text or as
        code, such as HTML, is kept as written. Defaults to ``False``.
    pdf_ocr_mode: {"off", "auto", "force"}, optional
        Explicit PDF recognition policy. Defaults to ``"off"`` for direct
        readers. Auto and force retain page metadata with the source text.
    allow_empty_pdfs: bool, optional
        Keep unreadable PDFs as empty page records in automatic mode,
        instead of rejecting them. Defaults to False.
    ocr_progress_callback: Callable[[Path, int, int], None] | None, optional
        Called before candidate recognition with its repository-relative
        PDF path, one-based page number and total pages. Defaults to None.
    progress_callback: Callable[[int, int], None] | None, optional
        Called after each selected file is read with ``current`` and ``total``.
        Defaults to ``None``.
    _on_unreadable: callable | None, optional
        Internal project-index observer for expected file-local failures.
        None preserves strict reading and raises the original error.

    Returns
    -------
    list[SourceFile]
        Selected files in stable path order.

    Raises
    ------
    ValueError
        If report structure, file containment, regular-file status, UTF-8
        decoding, or the optional callback is invalid.
    RuntimeError
        If an extension reader returns an invalid SourceFile record or
        inconsistent source provenance.
    OSError
        If a selected file cannot be resolved or read.
    ImportError
        If an existing reader extension cannot import a required dependency.

    Notes
    -----
    The reader follows the selected_files list; it does not rerun selection
    rules or reject report["complete"]=False. Resolved containment is checked,
    but filesystem changes can still occur between checking and opening. PDF
    and other extension-specific errors propagate. Progress callbacks are
    invoked after each completed file.

    """

    try:
        repository_value = report["repository"]
        selected_value = report["selected_files"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "Use a report returned by scan_repository."
        ) from error

    if not isinstance(repository_value, str):
        raise ValueError("The scan report has an invalid repository path.")

    if not isinstance(selected_value, list):
        raise ValueError("The scan report has an invalid selected file list.")

    if _on_unreadable is not None and not callable(_on_unreadable):
        raise ValueError("Invalid unreadable-source observer.")
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None.")

    if ocr_progress_callback is not None and not callable(
        ocr_progress_callback
    ):
        raise ValueError("ocr_progress_callback must be callable or None.")

    if type(allow_empty_pdfs) is not bool:
        raise ValueError("allow_empty_pdfs must be a boolean.")
    if pdf_ocr_mode not in OCR_MODES:
        raise ValueError(f"Invalid PDF OCR mode: {pdf_ocr_mode!r}")

    root = Path(repository_value).resolve(strict=True)
    ocr_runtime = None
    ocr_callback_failed = False

    def read_pdf(target: Path, relative_path: Path) -> SourceFile:
        """Read a PDF and recognize the pages that need it.

        Parameters
        ----------
        target: pathlib.Path
            Resolved path of the PDF.
        relative_path: pathlib.Path
            Its path in the repository.

        Returns
        -------
        SourceFile
            Text with the records of the pages.

        """

        nonlocal ocr_runtime
        from kilin.sources.extensions import _pdf_ocr, sources_pdf

        def report_page(page: int, pages: int) -> None:
            """Remember a failure of the callback, which is not the file's.

            Parameters
            ----------
            page: int
                One-based page that is recognized next.
            pages: int
                Number of pages of the PDF.

            """

            nonlocal ocr_callback_failed
            try:
                ocr_progress_callback(relative_path, page, pages)
            except BaseException:
                ocr_callback_failed = True
                raise

        # All PDFs of one call share the packages and models.
        ocr_runtime = ocr_runtime or _pdf_ocr._OcrRuntime()
        return sources_pdf.read_pdf_with_ocr(
            target, relative_path, mode=pdf_ocr_mode,
            allow_empty=allow_empty_pdfs, _runtime=ocr_runtime,
            progress_callback=(
                None if ocr_progress_callback is None else report_page
            ),
        )

    files: list[SourceFile] = []
    total = len(selected_value)
    for current, relative_value in enumerate(selected_value, start=1):
        if not isinstance(relative_value, str):
            raise ValueError("The scan report contains an invalid file path.")

        relative = PurePosixPath(relative_value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Selected files must stay inside the repository.")

        relative_path = Path(relative.as_posix())
        try:
            files.append(_read_selected_file(
                root, relative_path, as_code=as_code,
                read_pdf=None if pdf_ocr_mode == "off" else read_pdf,
            ))
        except (_SourceContentError, OSError) as error:
            if ocr_callback_failed or _on_unreadable is None or (
                isinstance(error, OSError) and not _source_access_error(error)
            ):
                raise
            _on_unreadable(relative_path, error)
        if progress_callback is not None:
            progress_callback(current, total)

    return files


def _read_selected_file(
    root: Path,
    relative_path: Path,
    *,
    as_code: bool,
    read_pdf: Callable[[Path, Path], SourceFile] | None,
) -> SourceFile:
    """Read one selected file with the reader for its format.

    Parameters
    ----------
    root: pathlib.Path
        Resolved folder of the repository.
    relative_path: pathlib.Path
        Path of the file in the repository.
    as_code: bool
        Keep the text as written if the format can be read as code.
    read_pdf: Callable[[Path, Path], SourceFile] | None
        Reader for PDFs that recognizes pages, or None for the plain one.

    Returns
    -------
    SourceFile
        The file as text.

    Raises
    ------
    ValueError
        If this is no regular file of the repository, or its content is
        invalid.
    RuntimeError
        If the reader returns an invalid record.
    OSError
        If the file cannot be resolved or read.

    """

    candidate = root / relative_path
    if candidate.is_symlink():
        raise ValueError("Selected files must be regular repository files.")
    target = candidate.resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError("Selected files must be regular repository files.")

    extension = _extension_module(relative_path)
    if read_pdf is not None and relative_path.suffix.lower() == ".pdf":
        reader = read_pdf
    elif as_code and hasattr(extension, "extract_code_units"):
        reader = _read_text_file
    else:
        reader = getattr(extension, "read_source_file", _read_text_file)
    source_file = reader(target, relative_path)
    if (
        not isinstance(source_file, SourceFile)
        or not isinstance(source_file.path, Path)
        or source_file.path != relative_path
        or not isinstance(source_file.text, str)
    ):
        raise RuntimeError(
            f"Invalid source reader for {relative_path.suffix or 'file'}."
        )
    return source_file


def extract_source_units(
    files: list[SourceFile],
    *,
    as_code: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
    _on_unreadable: Callable[[Path, Exception], None] | None = None,
) -> list[SourceUnit]:
    """Identify natural source units without executing source code.

    Parameters
    ----------
    files: list[SourceFile]
        Repository files converted to text.
    as_code: bool, optional
        Split files read with ``as_code=True`` as code, with an extension's
        ``extract_code_units`` where it has one. Defaults to ``False``.
    progress_callback: Callable[[int, int], None] | None, optional
        Called after each file is structurally extracted with ``current`` and
        ``total``. Defaults to ``None``.
    _on_unreadable: callable | None, optional
        Internal project-index observer for invalid source content. None
        preserves strict structural extraction.

    Returns
    -------
    list[SourceUnit]
        Natural units in the same order as the input files.

    Raises
    ------
    ValueError
        If a progress callback is not callable or an extension rejects its
        source content.
    RuntimeError
        If an extractor returns invalid SourceUnit records or inconsistent
        source provenance.
    ImportError
        If an existing extension cannot import a required dependency.

    Notes
    -----
    Missing extension modules trigger a whole-nonblank-file fallback.
    ModuleNotFoundError for a dependency inside an existing extension is not
    treated as a missing hook. Source order is preserved and callback
    exceptions propagate.

    """

    if _on_unreadable is not None and not callable(_on_unreadable):
        raise ValueError("Invalid unreadable-source observer.")
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None.")

    units: list[SourceUnit] = []
    total = len(files)
    for current, source_file in enumerate(files, start=1):
        extension = _extension_module(source_file.path)
        extractor = getattr(extension, "extract_source_units", _file_units)
        if as_code:
            extractor = getattr(extension, "extract_code_units", extractor)
        try:
            extracted = extractor(source_file)
        except _SourceContentError as error:
            if _on_unreadable is None:
                raise
            _on_unreadable(source_file.path, error)
        else:
            if (
                not isinstance(extracted, list)
                or not _units_match_source(extracted, source_file.path)
            ):
                raise RuntimeError(
                    f"Invalid source extractor for "
                    f"{source_file.path.suffix}."
                )
            units.extend(extracted)
        if progress_callback is not None:
            progress_callback(current, total)

    return units


def _file_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return a file whose format has no extension as one unit.

    Parameters
    ----------
    source_file: SourceFile
        Repository file converted to text.

    Returns
    -------
    list[SourceUnit]
        The whole file, or nothing if it is blank.

    """

    lines = source_file.text.splitlines(keepends=True)
    unit = _source_unit(source_file.path, lines, 1, len(lines), kind="file")
    return [] if unit is None else [unit]


def _units_match_source(units: list[SourceUnit], path: Path) -> bool:
    """Check the provenance of every unit, including nested children.

    Parameters
    ----------
    units: list[SourceUnit]
        Units returned by a source extension.
    path: pathlib.Path
        Expected repository-relative source path.

    Returns
    -------
    bool
        True if every unit has the expected path and valid child structure.

    """

    pending = list(units)
    seen: set[int] = set()
    while pending:
        unit = pending.pop()
        if (
            not isinstance(unit, SourceUnit)
            or unit.path != path
            or not isinstance(unit.children, tuple)
        ):
            return False
        if id(unit) in seen:
            continue
        seen.add(id(unit))
        pending.extend(unit.children)
    return True


def _extension_module(path: Path) -> ModuleType | None:
    """Find an extension module using the source file suffix.

    Parameters
    ----------
    path: pathlib.Path
        Repository-relative source path used for provenance or suffix
        selection.

    Returns
    -------
    ModuleType | None
        Imported suffix-specific module, or None when the file has no supported
        hook module.

    Notes
    -----
    Only ModuleNotFoundError naming the requested hook itself is suppressed;
    errors from its imports propagate.

    """

    suffix = path.suffix.lower().lstrip(".")
    if not suffix:
        return None

    module_name = f"{EXTENSION_PACKAGE}.sources_{suffix}"
    try:
        return import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name == module_name:
            return None
        raise


def _has_source_adapter(path: Path) -> bool:
    """Whether the suffix has an installed source extension module.

    Parameters
    ----------
    path: pathlib.Path
        File whose suffix selects the extension.

    Returns
    -------
    bool
        True if the module exists, without importing its reader.

    """

    suffix = path.suffix.lower().lstrip(".")
    return bool(suffix and find_spec(f"{EXTENSION_PACKAGE}.sources_{suffix}"))


def _unsupported_format_reason(path: Path) -> str | None:
    """Check whether an unrecognized source can use the text fallback.

    Parameters
    ----------
    path: pathlib.Path
        Existing regular file whose containment and size have been checked.

    Returns
    -------
    str | None
        Reason to exclude an unsupported binary source, or None when an
        extension module exists or the fallback can read plain UTF-8 text.

    Notes
    -----
    Discover installed extension modules without importing their optional
    dependencies or extracting their contents. An existing adapter is not
    a guarantee that a document is valid: extraction errors still propagate.
    For other suffixes, inspect the entire text stream in bounded blocks.
    NUL characters also exclude a file (some binary data decodes as UTF-8).
    Filesystem errors propagate; an unreadable file is not an unsupported
    format. This is a conservative text check, not a general file detector.

    """

    if _has_source_adapter(path):
        return None
    reason = (
        "unsupported source format: no extraction adapter and not plain "
        "UTF-8 text"
    )
    try:
        with path.open(encoding="utf-8") as stream:
            for block in iter(lambda: stream.read(64 * 1024), ""):
                if "\x00" in block:
                    return reason
    except UnicodeDecodeError:
        return reason
    return None


def _read_text_file(target: Path, relative_path: Path) -> SourceFile:
    """Read one UTF-8 text file.

    Parameters
    ----------
    target: pathlib.Path
        Resolved on-disk file path to read.
    relative_path: pathlib.Path
        Repository-relative path stored in the returned source record.

    Returns
    -------
    SourceFile
        SourceFile containing unchanged decoded UTF-8 text and the supplied
        relative path.

    Raises
    ------
    ValueError
        If bytes are not valid UTF-8 text.
    OSError
        If the file cannot be read.

    """

    try:
        text = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise _SourceContentError(
            f"Selected file is not UTF-8 text: {relative_path.as_posix()}"
        ) from error

    return SourceFile(relative_path, text)


def _source_unit(
    path: Path,
    lines: list[str],
    start_line: int,
    end_line: int,
    *,
    kind: str,
    symbol: str | None = None,
    section: str | None = None,
    cell: int | None = None,
    children: tuple[SourceUnit, ...] = (),
    pdf_extraction: PdfPageExtraction | None = None,
) -> SourceUnit | None:
    """Build a non-empty unit from inclusive one-based source lines.

    Parameters
    ----------
    path: pathlib.Path
        Repository-relative source path used for provenance or suffix
        selection.
    lines: list[str]
        Source text split into ordered lines, retaining line endings where
        supplied.
    start_line: int
        Inclusive one-based first line in the supplied source coordinate
        system.
    end_line: int
        Inclusive one-based last line in the supplied source coordinate system.
    kind: str
        Structural label assigned by the format-specific extractor.
    symbol: str | None, optional
        Optional code-symbol name associated with this unit. Defaults to
        ``None``.
    section: str | None, optional
        Optional section heading or PDF page label. Defaults to ``None``.
    cell: int | None, optional
        Optional one-based notebook cell position; line ranges are then
        cell-local. Defaults to ``None``.
    children: tuple[SourceUnit, ...], optional
        Ordered nested source units used for structural subdivision. Defaults
        to ``()``.
    pdf_extraction: PdfPageExtraction | None, optional
        Extraction provenance for this physical PDF page. Defaults to None.

    Returns
    -------
    SourceUnit | None
        Unit containing the requested inclusive line slice, or None when the
        slice is empty or whitespace-only.

    Notes
    -----
    The helper preserves supplied provenance and child objects. Bounds and
    structural labels are trusted rather than comprehensively validated.

    """

    if start_line > end_line:
        return None

    text = "".join(lines[start_line - 1 : end_line])
    if not text.strip():
        return None

    return SourceUnit(
        path=path,
        text=text,
        start_line=start_line,
        end_line=end_line,
        kind=kind,
        symbol=symbol,
        section=section,
        cell=cell,
        children=children,
        pdf_extraction=pdf_extraction,
    )


def _marked_units(
    path: Path,
    lines: list[str],
    marks: list[tuple[int, dict[str, str | None]]],
    before: dict[str, str | None],
    *,
    first: int = 1,
    last: int | None = None,
) -> list[SourceUnit]:
    """Build one unit from each marked line to the line before the next mark.

    Parameters
    ----------
    path: pathlib.Path
        Repository-relative source path.
    lines: list[str]
        Source lines with their endings.
    marks: list[tuple[int, dict[str, str | None]]]
        For each line that begins a part, such as a heading: its one-based
        number, and the ``kind``, ``symbol`` or ``section`` of the unit.
    before: dict[str, str | None]
        The same for the text before the first mark.
    first: int, optional
        First line to divide. Defaults to ``1``.
    last: int | None, optional
        Last line to divide. Defaults to ``None``, the last line of all.

    Returns
    -------
    list[SourceUnit]
        The units in source order, without blank ones.

    """

    ends = [line - 1 for line, _ in marks]
    ends.append(len(lines) if last is None else last)
    units = [
        _source_unit(path, lines, start, end, **labels)
        for (start, labels), end in zip(
            [(first, before), *marks], ends, strict=True,
        )
    ]
    return [unit for unit in units if unit is not None]
