"""Provide bounded, local OCR for explicitly selected PDF pages.

This private adapter keeps PDFium and RapidOCR out of the ordinary PDF reader
and the model backends. PDFium operations are serialized; one page is rendered
at a time. A recognition engine is constructed lazily and reused within a
source-reading batch. Failed runtime initialization is not retried per page
or document. Only the pinned, locally installed model files are accepted.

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

- ``_OcrRuntime``: lazy, batch-scoped renderer and recognition resources.
- ``_recognize_pages``: apply the explicit OCR policy to native pages.

The adapter is used by PDF source ingestion, never by answering or evidence
serialization. It does not interpret equations or figures.

Examples
--------
>>> from pathlib import Path
>>> from kilin.sources.extensions import sources_pdf
>>> source = sources_pdf.read_pdf_with_ocr(
...     Path("/path/to/document.pdf"), Path("document.pdf"), mode="auto"
... )
>>> for page in source.pdf_pages:
...     print(page.page, page.method)

"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, distribution
import math
from pathlib import Path
from threading import Lock
from types import ModuleType
from typing import TYPE_CHECKING

from kilin.sources._extraction import (
    OcrMode, PdfPageExtraction, _OCR_UNAVAILABLE_PREFIX, _UNMAPPED_GLYPH,
)

if TYPE_CHECKING:
    from PIL.Image import Image
    from pypdfium2 import PdfPage
    from rapidocr import RapidOCR

__all__ = []

OCR_POLICY_VERSION = "pdf-ocr-v1"
RAPIDOCR_VERSION = "3.10.0"
RENDER_DPI = 300
_MAX_PIXELS = 16_000_000
_MAX_SIDE = 4096
_MIN_NATIVE_ALNUM = 32
_IMAGE_COVERAGE = 0.6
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


class _OcrUnavailable(ValueError):
    """Signal failure to initialize shared local recognition resources."""


class _OcrRuntime:
    """Own lazy OCR resources for one source-reading batch.

    Both initialization failures and successful resources are retained for
    this batch only. The next batch may try again. All methods are called
    under the PDFium lock; no runtime is shared between batches.

    """

    def __init__(self) -> None:
        """Create a runtime without importing or validating OCR packages."""

        self._renderer: tuple[ModuleType, int] | None = None
        self._renderer_error: str | None = None
        self._engine: RapidOCR | None = None
        self.engine_error: str | None = None

    def renderer(self) -> tuple[ModuleType, int]:
        """Load PDFium once before inspecting candidate pages.

        Returns
        -------
        tuple[ModuleType, int]
            Renderer module and its raster page-object type.

        Raises
        ------
        _OcrUnavailable
            If the shared renderer cannot be imported or initialized.

        """

        if self._renderer_error is not None:
            raise _OcrUnavailable(self._renderer_error)
        if self._renderer is None:
            try:
                import pypdfium2 as pdfium
                import pypdfium2.raw as pdfium_raw

                self._renderer = (pdfium, pdfium_raw.FPDF_PAGEOBJ_IMAGE)
            except Exception as error:
                self._renderer_error = (
                    f"{_OCR_UNAVAILABLE_PREFIX}PDF renderer: {error}"
                )
                raise _OcrUnavailable(self._renderer_error) from error
        return self._renderer

    def recognizer(self) -> RapidOCR:
        """Validate and initialize the recognizer once, when needed.

        Returns
        -------
        rapidocr.RapidOCR
            The shared CPU recognizer for this batch.

        Raises
        ------
        _OcrUnavailable
            If local model or inference resources cannot be initialized.

        """

        if self.engine_error is not None:
            raise _OcrUnavailable(self.engine_error)
        if self._engine is None:
            try:
                self._engine = _make_engine()
            except Exception as error:
                self.engine_error = (
                    f"{_OCR_UNAVAILABLE_PREFIX}Recognition engine: {error}"
                )
                raise _OcrUnavailable(self.engine_error) from error
        return self._engine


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

    bad = len(_UNMAPPED_GLYPH.findall(raw)) + clean.count("\ufffd")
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
    """Check whether the local OCR packages and pinned weights are present.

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


def _ocr_starts() -> bool:
    """Try whether pages can be recognized now.

    ``_ocr_available`` looks at the versions and the models only. They are
    the same after the repair of anything else that a package needs, such as
    a library of the system.

    Returns
    -------
    bool
        True if the renderer and the recognition engine start. Both are
        released again.

    """

    runtime = _OcrRuntime()
    with _PDFIUM_LOCK:
        try:
            runtime.renderer()
            runtime.recognizer()
        except _OcrUnavailable:
            return False
    return True


def _make_engine() -> RapidOCR:
    """Construct the pinned CPU engine without automatic model downloads.

    Returns
    -------
    rapidocr.RapidOCR
        Engine initialized with explicit, verified model paths.

    Raises
    ------
    ValueError
        If the package, a model or the character dictionary is missing or not
        the expected one.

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

    Raises
    ------
    ValueError
        If the engine returns anything but text.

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
    *, runtime: _OcrRuntime | None = None,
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
        Cleaner of native text, also used for recognized text.
    progress_callback: Callable[[int, int], None] | None, optional
        Report the physical page number and total immediately before an
        OCR attempt. Defaults to None. Callback errors propagate.
    runtime: _OcrRuntime | None, optional
        Batch-scoped local resources. None creates a standalone runtime.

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

    # Import the renderer only if assessment is needed, and keep shared
    # initialization separate from failures opening individual documents.
    runtime = runtime if runtime is not None else _OcrRuntime()
    with _PDFIUM_LOCK:
        try:
            pdfium, image_type = runtime.renderer()
        except _OcrUnavailable as error:
            for i in candidates:
                report_failure(i, error)
            return pages, tuple(records)
        try:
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
            for i in candidates:
                # Assess before reporting recognition progress. The callback
                # is outside the OCR exception handler: cancellation or
                # reporting failures are not page recognition failures.
                if mode == "auto":
                    try:
                        with closing(document[i]) as page:
                            needed = _needs_ocr(
                                page, raw_pages[i], pages[i],
                                image_type,
                            )
                    except Exception as error:
                        report_failure(i, error)
                        continue
                    if not needed:
                        continue
                if (runtime.engine_error is None
                        and progress_callback is not None):
                    progress_callback(i + 1, len(pages))
                try:
                    engine = runtime.recognizer()
                    with closing(document[i]) as page:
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
                            diagnostic=(
                                "OCR recognized no text; native text may "
                                "be corrupted."
                                if _severely_corrupted(raw_pages[i], pages[i])
                                else "OCR recognized no text."
                            ),
                        )
                except Exception as error:
                    report_failure(i, error)
    return pages, tuple(records)
