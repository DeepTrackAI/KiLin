"""Provide a reference list, a page, and the thresholds that read them.

The tests of printed lists, of lists without a heading and of PDF files
share them.

"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from kilin.chunking import Chunk
from kilin.tools._shared.references import ReferenceLayout
from tests.kilin.tools._shared._support import chunk


LAYOUT = ReferenceLayout(
    max_characters=40000,
    numbered_entries_min=5,
    running_line_repeats=3,
    running_line_words=12,
    entry_min_words=5,
)


PAPER_FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "pdfs"


NUMBERED = """Introduction
Some text cites earlier work [1].

References
1. Smith, J. A study of cells in culture. Nature 1, 2-3 (2019).
2. Lee, K. & Kim, H. Another study of tissue. Science 4, 5-6 (2020).
3. Wu, X. A third study about imaging methods. Cell 7, 8-9 (2021).
[4] Rossi, M. A fourth study about microscopy. PNAS 10, 11-12 (2022).
5) Garcia, L. A fifth study about dynamics. eLife 13, 14 (2023).
Acknowledgements We thank the facility.
6. Not a reference, this follows the list.
"""


def pdf_page(text: str) -> Chunk:
    """Return the page of a PDF with this text.

    Parameters
    ----------
    text: str
        Its lines.

    Returns
    -------
    Chunk
        The passage. ``chunk`` gives the one of a Markdown file.

    """

    return replace(chunk("a", text), kind="pdf_page")
