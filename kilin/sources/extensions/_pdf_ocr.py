"""Provide bounded, local OCR for explicitly selected PDF pages.

This private adapter keeps PDFium and RapidOCR out of the ordinary PDF reader
and the model backends. PDFium operations are serialized; one page is rendered
at a time. A recognition engine is constructed lazily and reused within an
extraction. Only the pinned, locally installed model files are accepted.

Key Features
------------

- **Selective recognition**

    Preserve usable native text and assess sparse or corrupted pages.

- **Offline CPU inference**

    Validate model checksums and provide explicit paths to RapidOCR.

- **Page metadata**

    Record recognition parameters and diagnostics separately from text.

Module Structure
----------------

- ``PdfPageExtraction``: extraction metadata for a physical page.
- ``PdfExtraction``: extracted source and ordered page metadata.
- ``_recognize_pages``: apply the explicit OCR policy to native pages.

The adapter is not used by repository indexing until its provenance and
cache contracts are integrated. It does not interpret equations or figures.

Examples
--------
>>> from pathlib import Path
>>> from kilin.sources.extensions import sources_pdf
>>> result = sources_pdf.read_pdf_with_ocr(
...     Path("/path/to/document.pdf"), Path("document.pdf"), mode="auto"
... )
>>> for page in result.pages:
...     print(page.page, page.method)

"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, fields
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, distribution
import math
from pathlib import Path
import re
from threading import Lock
from typing import Literal, TYPE_CHECKING

from kilin.sources.sources import SourceFile

if TYPE_CHECKING:
    from PIL.Image import Image
    from pypdfium2 import PdfPage
    from rapidocr import RapidOCR

__all__ = []

OcrMode = Literal["off", "auto", "force"]
OCR_MODES = ("off", "auto", "force")
OCR_POLICY_VERSION = "pdf-ocr-v1"
RAPIDOCR_VERSION = "3.10.0"
RENDER_DPI = 300
_MAX_PIXELS = 16_000_000
_MAX_SIDE = 4096
_MIN_NATIVE_ALNUM = 32
_IMAGE_COVERAGE = 0.6
_UNMAPPED = re.compile(r"\(cid:\d+\)")
_PDFIUM_LOCK = Lock()

# Upstream v3.10.0 model registry: the three bundled ONNX artifacts.
_MODEL_FILES = (
    ("Det", "PP-OCRv6_det_small.onnx",
     "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"),
    ("Cls", "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
     "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"),
    ("Rec", "PP-OCRv6_rec_small.onnx",
     "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"),
)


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


@dataclass(frozen=True, slots=True)
class PdfExtraction:
    """Hold extracted text and its physical-page metadata together.

    Parameters
    ----------
    source_file: SourceFile
        Text with the normal form-feed page separators.
    pages: tuple[PdfPageExtraction, ...]
        One metadata record per physical page in original order.

    """

    source_file: SourceFile
    pages: tuple[PdfPageExtraction, ...]


def _severely_corrupted(raw: str, clean: str) -> bool:
    """Detect a substantial proportion of missing or broken glyphs.

    Parameters
    ----------
    raw: str
        Text before the native reader's normalization.
    clean: str
        Text after the native reader's normalization.

    Returns
    -------
    bool
        Whether the page has predominantly unusable glyphs.

    """

    bad = len(_UNMAPPED.findall(raw)) + clean.count("\ufffd")
    good = sum(char.isalnum() for char in clean)
    return bad >= 3 and bad >= good / 2


def _needs_assessment(raw: str, clean: str) -> bool:
    """Return whether the page needs visual assessment in auto mode.

    Parameters
    ----------
    raw: str
        Text before native normalization.
    clean: str
        Text after native normalization.

    Returns
    -------
    bool
        Whether sparse or corrupted text warrants inspecting page objects.

    """

    return (
        sum(char.isalnum() for char in clean) < _MIN_NATIVE_ALNUM
        or _severely_corrupted(raw, clean)
    )


def _needs_ocr(
    page: PdfPage, raw: str, clean: str, image_type: int
) -> bool:
    """Assess sparse native text against visible top-level page objects.

    Parameters
    ----------
    page: pypdfium2.PdfPage
        Open physical PDF page under the PDFium lock.
    raw: str
        Text before normalization.
    clean: str
        Text after normalization.
    image_type: int
        PDFium's raster-image page-object type.

    Returns
    -------
    bool
        Whether OCR should be attempted.

    Notes
    -----
    For sparse nonempty text, use a coarse union of clipped raster bounds,
    avoiding double-counting overlapping images. Nested form transforms and
    inline raster objects may not be represented by these top-level bounds.
    Force mode is available for pages the heuristic misses.

    """

    if _severely_corrupted(raw, clean):
        return True
    if not clean.strip():
        # Includes vector outlines of text, not just embedded scan images.
        return next(page.get_objects(max_depth=1), None) is not None

    left, bottom, right, top = page.get_bbox()
    width, height = right - left, top - bottom
    if width <= 0 or height <= 0:
        return False

    # A bounded grid approximates union area without quadratic rectangle
    # comparisons. Count cells by their centers, not just intersections.
    grid = 20
    covered: set[tuple[int, int]] = set()
    for obj in page.get_objects(filter=[image_type], max_depth=1):
        x0, y0, x1, y1 = obj.get_bounds()
        for i in range(grid):
            x = left + (i + 0.5) * width / grid
            if not x0 <= x <= x1:
                continue
            for j in range(grid):
                y = bottom + (j + 0.5) * height / grid
                if y0 <= y <= y1:
                    covered.add((i, j))
        if len(covered) / grid**2 >= _IMAGE_COVERAGE:
            return True
    return False


def _render_scale(width: float, height: float) -> float:
    """Bound the page bitmap before allocating any native image memory.

    Parameters
    ----------
    width: float
        Page width in PDF canvas units.
    height: float
        Page height in PDF canvas units.

    Returns
    -------
    float
        Pixel scale, no larger than the requested 300 DPI.

    Raises
    ------
    ValueError
        If the page dimensions cannot safely be rendered.

    """

    if not all(math.isfinite(x) and x > 0 for x in (width, height)):
        raise ValueError("Invalid PDF page dimensions.")
    # Leave room for PDFium's rounding up of each pixel dimension.
    scale = min(
        RENDER_DPI / 72,
        (_MAX_SIDE - 1) / max(width, height),
        math.sqrt((_MAX_PIXELS - 2 * _MAX_SIDE) / width / height),
    )
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("PDF page dimensions exceed rendering limits.")
    pixels = math.ceil(width * scale) * math.ceil(height * scale)
    if pixels > _MAX_PIXELS:
        raise ValueError("PDF page exceeds the OCR pixel limit.")
    return scale


def _render_page(page: PdfPage) -> tuple[Image, float]:
    """Render one page and copy its image before closing native resources.

    Parameters
    ----------
    page: pypdfium2.PdfPage
        Open page under the PDFium lock.

    Returns
    -------
    tuple[PIL.Image.Image, float]
        Independent RGB image and effective rendering DPI.

    """

    scale = _render_scale(*page.get_size())
    with closing(page.render(scale=scale, draw_annots=False)) as bitmap:
        with bitmap.to_pil() as image:
            return image.convert("RGB"), scale * 72


def _local_model_paths() -> dict[str, Path]:
    """Resolve and checksum the explicitly supported installed models.

    Returns
    -------
    dict[str, pathlib.Path]
        Local model files indexed by recognition stage.

    Raises
    ------
    ValueError
        If the package version or model contents are unsupported.

    Notes
    -----
    Inspect distribution files without importing RapidOCR. An absent or
    corrupt model must never cause a network download during extraction.

    """

    dist = distribution("rapidocr")
    if dist.version != RAPIDOCR_VERSION:
        raise ValueError(f"RapidOCR {RAPIDOCR_VERSION} is required.")
    paths = {}
    for stage, name, checksum in _MODEL_FILES:
        path = Path(dist.locate_file(f"rapidocr/models/{name}"))
        if not path.is_file():
            raise ValueError(f"Local OCR model missing: {name}")
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != checksum:
            raise ValueError(f"Local OCR model checksum mismatch: {name}")
        paths[stage] = path
    return paths


def _ocr_environment_identity() -> dict[str, object]:
    """Describe local recognition resources without importing the engine.

    Returns
    -------
    dict[str, object]
        Stable cache inputs describing the policy, package versions and
        whether the pinned local weights pass validation.

    Notes
    -----
    Only extraction preparation needs to inspect the installed weights.
    No inference sessions, rendering objects or network requests are made.
    Invalid or absent weights cannot share a cache identity with valid ones.

    """

    packages = {}
    for name in ("rapidocr", "onnxruntime", "pypdfium2",
                 "opencv-python-headless", "numpy", "pillow", "shapely",
                 "pyclipper", "omegaconf"):
        try:
            packages[name] = distribution(name).version
        except PackageNotFoundError:
            packages[name] = None
    try:
        _local_model_paths()
    except (OSError, ValueError, PackageNotFoundError):
        models_valid = False
    else:
        models_valid = True
    return {
        "policy": OCR_POLICY_VERSION,
        "dpi": RENDER_DPI,
        "models": [checksum for _, _, checksum in _MODEL_FILES],
        "models_valid": models_valid,
        "packages": packages,
    }


def _ocr_available() -> bool:
    """Check whether the optional packages and pinned weights are present.

    Returns
    -------
    bool
        True when local resources appear complete. This is not a binary
        compatibility or inference test and does not import the runtime.

    """

    identity = _ocr_environment_identity()
    return bool(identity["models_valid"] and all(
        identity["packages"].values()
    ))


def _make_engine() -> RapidOCR:
    """Construct the pinned CPU engine without automatic model downloads.

    Returns
    -------
    rapidocr.RapidOCR
        Engine initialized with explicit, verified model paths.

    Notes
    -----
    RapidOCR 3.10.0 bypasses its model downloader for explicit model paths.
    It can still download a character dictionary if the recognition model
    lacks one. Check the embedded ONNX dictionary before constructing the
    engine. This temporary CPU session is released before normal inference.

    """

    paths = _local_model_paths()
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(paths["Rec"]), sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    characters = session.get_modelmeta().custom_metadata_map.get("character")
    del session
    if not characters or not any(characters.splitlines()):
        raise ValueError("Local OCR recognition dictionary is missing.")

    from rapidocr import EngineType, RapidOCR

    params = {
        f"{stage}.model_path": str(path)
        for stage, path in paths.items()
    }
    for stage in paths:
        params[f"{stage}.engine_type"] = EngineType.ONNXRUNTIME
    for backend in ("cuda", "dml", "cann", "coreml"):
        params[f"EngineConfig.onnxruntime.use_{backend}"] = False
    params.update({
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Global.max_side_len": _MAX_SIDE,
        "Global.return_word_box": False,
        "Global.return_single_char_box": False,
    })
    return RapidOCR(params=params)


def _recognize_image(
    engine: RapidOCR, image: Image
) -> tuple[str, float | None]:
    """Convert recognition output to line text and mean confidence.

    Parameters
    ----------
    engine: rapidocr.RapidOCR
        Initialized local OCR engine.
    image: PIL.Image.Image
        Independent rendered image of one page.

    Returns
    -------
    tuple[str, float | None]
        Recognized lines in engine order and mean line confidence, if valid.

    """

    result = engine(image)
    texts = result.txts
    if texts is None:
        return "", None
    lines = []
    scores = []
    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise ValueError("Invalid OCR recognition output.")
        # Form feeds are reserved exclusively for physical page boundaries.
        text = text.replace("\f", "\n").strip()
        if not text:
            continue
        lines.append(text)
        if result.scores is not None and index < len(result.scores):
            score = float(result.scores[index])
            if math.isfinite(score) and 0 <= score <= 1:
                scores.append(score)
    confidence = (
        sum(scores) / len(scores) if scores and len(scores) == len(lines)
        else None
    )
    return "\n".join(lines), confidence


def _recognize_pages(
    target: Path,
    raw_pages: list[str],
    clean_pages: list[str],
    mode: OcrMode,
    clean_text: Callable[[str], str],
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[str], tuple[PdfPageExtraction, ...]]:
    """Apply recognition to candidate pages, preserving original positions.

    Parameters
    ----------
    target: pathlib.Path
        Validated PDF path.
    raw_pages: list[str]
        Native text in physical page order before normalization.
    clean_pages: list[str]
        Native text in physical page order after normalization.
    mode: {"off", "auto", "force"}
        Explicit extraction policy.
    clean_text: Callable[[str], str]
        Existing native text normalizer, also used for OCR output.
    progress_callback: Callable[[int, int], None] | None, optional
        Report the physical page number and total immediately before an
        OCR attempt. Defaults to None. Callback errors propagate.

    Returns
    -------
    tuple[list[str], tuple[PdfPageExtraction, ...]]
        Retained pages and corresponding extraction metadata.

    Raises
    ------
    ValueError
        If force mode cannot perform recognition.

    Notes
    -----
    Automatic mode reports recognition failures and keeps native text.
    An entirely unreadable PDF is rejected by standalone callers but may
    be retained by automatic project ingestion. Force mode
    retains only OCR text and never falls back to native text.

    """

    pages = list(clean_pages)
    records = [
        PdfPageExtraction(i + 1, "native" if text.strip() else "empty")
        for i, text in enumerate(pages)
    ]
    if mode == "off":
        return pages, tuple(records)
    candidates = [
        i for i, (raw, clean) in enumerate(
            zip(raw_pages, clean_pages, strict=True)
        )
        if mode == "force" or _needs_assessment(raw, clean)
    ]
    if not candidates:
        return pages, tuple(records)

    def report_failure(index: int, error: Exception) -> None:
        """Retain native evidence or fail explicitly in force mode.

        Parameters
        ----------
        index: int
            Zero-based physical page index.
        error: Exception
            Failure encountered during assessment or recognition.

        Raises
        ------
        ValueError
            If recognition fails in force mode.

        """

        message = f"OCR failed on page {index + 1}: {error}"
        if mode == "force":
            raise ValueError(message) from error
        records[index] = PdfPageExtraction(
            index + 1, records[index].method, diagnostic=message
        )

    # No ordinary PDF read imports optional OCR dependencies. Hold the lock
    # across document and page lifetimes, including cleanup on failure.
    with _PDFIUM_LOCK:
        try:
            import pypdfium2 as pdfium
            import pypdfium2.raw as pdfium_raw

            document = pdfium.PdfDocument(str(target))
        except Exception as error:
            for i in candidates:
                report_failure(i, error)
            return pages, tuple(records)
        with document:
            if len(document) != len(pages):
                error = ValueError(
                    "PDFium and native PDF page counts differ."
                )
                for i in candidates:
                    report_failure(i, error)
                return pages, tuple(records)
            engine: RapidOCR | None = None
            engine_error: str | None = None
            for i in candidates:
                # Assess before reporting recognition progress. The callback
                # is outside the OCR exception handler: cancellation or
                # reporting failures are not page recognition failures.
                if mode == "auto":
                    try:
                        with closing(document[i]) as page:
                            needed = _needs_ocr(
                                page, raw_pages[i], pages[i],
                                pdfium_raw.FPDF_PAGEOBJ_IMAGE,
                            )
                    except Exception as error:
                        report_failure(i, error)
                        continue
                    if not needed:
                        continue
                if progress_callback is not None:
                    progress_callback(i + 1, len(pages))
                try:
                    with closing(document[i]) as page:
                        if engine_error is not None:
                            raise ValueError(engine_error)
                        if engine is None:
                            try:
                                engine = _make_engine()
                            except Exception as error:
                                engine_error = str(error)
                                raise
                        image, dpi = _render_page(page)
                    with image:
                        text, confidence = _recognize_image(engine, image)
                    text = clean_text(text)
                    if text.strip():
                        pages[i] = text
                        records[i] = PdfPageExtraction(
                            i + 1, "ocr", engine_version=RAPIDOCR_VERSION,
                            model_id="PP-OCRv6-small+PP-OCRv4-mobile-cls",
                            render_dpi=dpi, confidence=confidence,
                        )
                    elif mode == "force":
                        pages[i] = ""
                        records[i] = PdfPageExtraction(
                            i + 1, "empty",
                            diagnostic="OCR recognized no text.",
                        )
                    else:
                        records[i] = PdfPageExtraction(
                            i + 1, records[i].method,
                            diagnostic="OCR recognized no text.",
                        )
                except Exception as error:
                    report_failure(i, error)
    return pages, tuple(records)
