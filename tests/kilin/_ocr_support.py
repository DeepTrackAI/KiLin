"""Provide shared fixtures for PDF extraction and OCR integration tests.

Use the existing mixed PDF and deterministic physical page metadata so the
provenance, project and progress tests exercise the same representation
without importing discoverable test modules.

"""

from pathlib import Path

import kilin
from kilin.sources._extraction import PdfPageExtraction


FIXTURE = (Path(__file__).parent / "sources/extensions/fixtures/ocr_mixed.pdf")
OCR = PdfPageExtraction(
    3, "ocr", engine_version="3.10.0", model_id="test-model",
    render_dpi=300.0, confidence=0.91,
)


def _sample_source() -> kilin.SourceFile:
    """Return a mixed extracted representation, including an empty page."""
    return kilin.SourceFile(
        Path("paper.pdf"), "Native passage.\f\fRecognized words.\n",
        (PdfPageExtraction(1, "native"), PdfPageExtraction(2, "empty"), OCR),
    )
