"""Own the source extraction metadata and its serialization contract.

The extraction record describes a physical page, independently of any OCR
backend, project, retrieval index, tool or interface. Source consumers can
validate and transport the record without importing recognition engines.

Key Features
------------

- **Immutable extraction metadata**

    Preserve the original page and the method that supplied its text.

- **Strict source-owned codec**

    Check extraction fields and their agreement with source coordinates.
    Serialize only recognized metadata types, never arbitrary dataclasses.

Module Structure
----------------

- ``OcrMode`` and ``OCR_MODES``: accepted PDF extraction policies.
- ``PdfPageExtraction``: immutable record of a physical PDF page.
- ``_page_from_data`` and ``_validate_page_records``: page record checks.
- ``_classify_page_diagnostic``: presentation-independent diagnostic policy.
- ``_passage_extraction``: validate the metadata of an indexed or cited
  passage against its source coordinates.
- ``_encode_passage_metadata`` and ``_decode_passage_metadata``: the
  tool-result transport boundary.
- ``_readable_signs``: the signs that a PDF does not name, in readable text.

Examples
--------
>>> from kilin.sources._extraction import PdfPageExtraction
>>> PdfPageExtraction(1, "native").method
'native'

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import math
import re
from pathlib import Path
from typing import Literal
import unicodedata

from kilin.sources.pdf_marks import MARKS_KIND

__all__ = []

# Passages of a PDF: the text of a page, and what is printed around it.
_PDF_KINDS = ("pdf_page", MARKS_KIND)
OcrMode = Literal["off", "auto", "force"]
OCR_MODES = ("off", "auto", "force")
_OCR_UNAVAILABLE_PREFIX = "OCR unavailable: "
_PAGE_FAILURE_PREFIX = re.compile(r"^OCR failed on page [1-9][0-9]*: ")
# A character of a PDF for which KíLín has no sign: "(cid:31)", or one that
# Unicode leaves to private use.
_UNMAPPED_GLYPH = re.compile("\\(cid:\\d+\\)|[\ue000-\uf8ff]")
# In front of a number it can be a minus or "<".
_LOST_SIGN = re.compile(
    rf"(?:{_UNMAPPED_GLYPH.pattern})+(?=[^\S\n]*[.,]?\d)"
)
# TeX prints "≠" as a stroke and then "=" in the same place.
_CROSSED_OUT = re.compile("\u0338([^\\w\\s()\\[\\]{}.,;:])")


@dataclass(frozen=True, slots=True)
class PdfPageExtraction:
    """Describe how one physical PDF page was extracted.

    Parameters
    ----------
    page: int
        One-based physical page number, including blank pages.
    method: {"native", "ocr", "empty"}
        Origin of the retained text; empty pages provide no evidence.
    diagnostic: str | None, optional
        Reason an attempted extraction was incomplete, if applicable.
    engine_version: str | None, optional
        RapidOCR version when recognition supplied the retained text.
    model_id: str | None, optional
        Identity of the pinned detector, classifier and recognizer.
    render_dpi: float | None, optional
        Effective rendering resolution, capped for large pages.
    confidence: float | None, optional
        Mean confidence of retained recognition lines, not factual accuracy.

    """

    page: int
    method: Literal["native", "ocr", "empty"]
    diagnostic: str | None = None
    engine_version: str | None = None
    model_id: str | None = None
    render_dpi: float | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        """Reject contradictory or malformed extraction metadata.

        Raises
        ------
        ValueError
            If page coordinates, method or recognition details are invalid.

        """

        if type(self.page) is not int or self.page <= 0:
            raise ValueError("Invalid PDF extraction page.")
        if self.method not in ("native", "ocr", "empty"):
            raise ValueError("Invalid PDF extraction method.")
        if self.diagnostic is not None and not isinstance(
            self.diagnostic, str
        ):
            raise ValueError("Invalid PDF extraction diagnostic.")
        details = (self.engine_version, self.model_id, self.render_dpi,
                   self.confidence)
        if self.method != "ocr":
            if any(value is not None for value in details):
                raise ValueError("Unexpected OCR details on a non-OCR page.")
            return
        if not all(isinstance(value, str) and value.strip()
                   for value in (self.engine_version, self.model_id)):
            raise ValueError("OCR engine and model identity are required.")
        if (type(self.render_dpi) not in (int, float)
                or not 0 < self.render_dpi < math.inf):
            raise ValueError("Invalid OCR rendering resolution.")
        if self.confidence is not None and (
            type(self.confidence) not in (int, float)
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("Invalid OCR recognition confidence.")


def _readable_signs(text: str) -> str:
    """Write the signs that a PDF does not name so that they can be read.

    Parameters
    ----------
    text: str
        Text of a PDF, as ``pdfminer.six`` returns it.

    Returns
    -------
    str
        The text without characters that nobody knows. In front of a number,
        "□" tells that a sign is missing: "r = □0.39". A sign that is crossed
        out is one character, such as "≠".

    """

    text = _CROSSED_OUT.sub(
        lambda match: unicodedata.normalize("NFC", f"{match[1]}\u0338"), text,
    )
    return _UNMAPPED_GLYPH.sub("", _LOST_SIGN.sub("□", text))


def _page_from_data(data: object) -> PdfPageExtraction:
    """Restore strictly validated page provenance from a JSON record.

    Parameters
    ----------
    data: object
        Complete serialized PDF page extraction metadata.

    Returns
    -------
    PdfPageExtraction
        Validated, immutable metadata.

    Raises
    ------
    ValueError
        If metadata is malformed or has missing or unknown fields.

    """

    if not isinstance(data, dict) or set(data) != {
        field.name for field in fields(PdfPageExtraction)
    }:
        raise ValueError("Invalid PDF extraction record.")
    return PdfPageExtraction(**data)


def _validate_page_records(
    text: str, pages: tuple[PdfPageExtraction, ...],
) -> None:
    """Verify page metadata against the actual extracted representation.

    Parameters
    ----------
    text: str
        Text joined by one form feed per physical page boundary.
    pages: tuple[PdfPageExtraction, ...]
        Page records in exact physical order, including empty pages.

    Raises
    ------
    ValueError
        If counts, positions or empty-page metadata disagree with the text.

    """

    parts = text.split("\f")
    if not isinstance(pages, tuple) or len(parts) != len(pages):
        raise ValueError("PDF extraction page count differs from text.")
    for number, (part, page) in enumerate(zip(parts, pages), start=1):
        if (not isinstance(page, PdfPageExtraction) or page.page != number
                or (page.method == "empty") != (not part.strip())):
            raise ValueError("PDF extraction page metadata differs from text.")


def _classify_page_diagnostic(
    message: str, *, document_has_text: bool,
) -> tuple[str, str, str]:
    """Classify a recorded diagnostic without rewriting extraction metadata.

    Parameters
    ----------
    message: str
        Diagnostic retained in a physical page record.
    document_has_text: bool
        Whether the extracted PDF retains any nonblank text.

    Returns
    -------
    tuple[str, str, str]
        Scope (environment or page), severity (info, warning or error),
        and display message. Environment messages omit the page prefix
        so the same failure can be grouped across sources.

    Notes
    -----
    A no-text result does not prove that the visual page contains no text.
    An entirely unreadable PDF and known native glyph corruption warrant
    a warning, even when recognition itself completed successfully.

    """

    cause = _PAGE_FAILURE_PREFIX.sub("", message, count=1)
    if cause.startswith(_OCR_UNAVAILABLE_PREFIX):
        return ("environment", "error",
                cause.removeprefix(_OCR_UNAVAILABLE_PREFIX))
    if message == "OCR recognized no text.":
        return "page", "info" if document_has_text else "warning", message
    if cause != message:
        return "page", "error", cause
    return "page", "warning", message


def _passage_extraction(
    data: Mapping[str, object], *, require_page: bool = True,
    allow_typed: bool = False,
) -> PdfPageExtraction | None:
    """Check a passage's extraction record against its actual coordinates.

    Parameters
    ----------
    data: Mapping[str, object]
        Source-relative passage fields, with a Path or serialized path.
    require_page: bool, optional
        Require the explicit physical page number used by evidence. Chunks
        carry the same coordinate in their section instead. Defaults to True.
    allow_typed: bool, optional
        Accept the known internal metadata type in addition to the complete
        JSON dictionary. Persistence readers default to strict JSON only.

    Returns
    -------
    PdfPageExtraction | None
        Validated typed record, or None for unknown extraction provenance.

    Raises
    ------
    ValueError
        If metadata is malformed or disagrees with the source coordinates.

    """

    record = data.get("pdf_extraction")
    if record is None:
        return None
    if allow_typed and type(record) is PdfPageExtraction:
        # Revalidate the actual values even for trusted in-memory records.
        record = asdict(record)
    extraction = _page_from_data(record)
    path = data.get("path")
    page = data.get("page")
    if (not isinstance(path, (Path, str))
            or not str(path).lower().endswith(".pdf")
            or data.get("cell") is not None
            or data.get("kind") not in _PDF_KINDS
            or data.get("section") != f"Page {extraction.page}"
            or extraction.method == "empty"
            or ((require_page or "page" in data) and (
                type(page) is not int or page != extraction.page
            ))):
        raise ValueError("PDF passage extraction provenance disagrees.")
    return extraction


def _encode_passage_metadata(
    data: Mapping[str, object],
) -> dict[str, object]:
    """Produce a JSON-compatible projection of known source metadata.

    Parameters
    ----------
    data: Mapping[str, object]
        Original evidence, with typed or serialized extraction metadata.

    Returns
    -------
    dict[str, object]
        New evidence dictionary with validated extraction metadata encoded
        as primitives. Other fields, including the Path, are unchanged.

    Notes
    -----
    The caller owns validation of its non-source fields. In particular,
    arbitrary dataclasses and objects elsewhere are not coerced to JSON.

    """

    extraction = _passage_extraction(data, allow_typed=True)
    result = dict(data)
    if extraction is not None:
        result["pdf_extraction"] = asdict(extraction)
    return result


def _decode_passage_metadata(
    data: Mapping[str, object],
) -> dict[str, object]:
    """Restore source metadata before constructing an internal passage.

    Parameters
    ----------
    data: Mapping[str, object]
        Evidence dictionary at the validated tool or persistence boundary.

    Returns
    -------
    dict[str, object]
        New evidence fields with immutable extraction metadata restored.

    """

    result = dict(data)
    if "pdf_extraction" in result:
        result["pdf_extraction"] = _passage_extraction(data)
    return result
