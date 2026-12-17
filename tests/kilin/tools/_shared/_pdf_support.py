"""Construct indexed PDF fragments with page-local provenance for tests."""

from pathlib import Path

from kilin.chunking import Chunk

__all__ = ["pdf_chunk"]


def pdf_chunk(
    identifier: str, text: str, *, page: int, line: int = 1,
    path: str = "paper.pdf",
) -> Chunk:
    """Construct a PDF fragment with the extractor's page coordinates.

    Parameters
    ----------
    identifier: str
        Distinct test passage identifier.
    text: str
        Original extracted text.
    page: int
        One-based physical page number.
    line: int, optional
        First line on that page. Defaults to 1.
    path: str, optional
        Source path. Defaults to ``paper.pdf``.

    Returns
    -------
    Chunk
        Fragment with inclusive line ranges, matching the chunker.

    """

    return Chunk(
        identifier=identifier,
        path=Path(path),
        text=text,
        start_line=line,
        end_line=line + len(text.splitlines()) - 1,
        kind="pdf_page",
        symbol=None,
        section=f"Page {page}",
    )
