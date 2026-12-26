"""Split plain-text sources into nonblank paragraph units.

Blank lines delimit paragraphs and are not included in the resulting units.
Each unit retains its inclusive one-based location in the original file.
The extractor does not infer headings, sentence boundaries, encoding, or
semantic structure; decoding has already occurred in the source reader.

Key Features
------------

- **Paragraph boundaries**

    Group consecutive nonblank lines without rewriting their text.

- **File provenance**

    Keep source paths and original line ranges for each paragraph.

Module Structure
----------------

- ``extract_source_units``

    Return natural units from one plain-text source file.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".txt"])
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

"""

from __future__ import annotations

from itertools import groupby

from kilin.sources.sources import (
    SourceFile,
    SourceUnit,
    _source_unit,
)

__all__ = [
    "extract_source_units",
]


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return natural units from one plain-text source file.

    Parameters
    ----------
    source_file: SourceFile
        Source file converted to text.

    Returns
    -------
    list[SourceUnit]
        One unit for each run of lines that are not blank, in source order.
        The blank lines between them belong to no unit.

    """

    lines = source_file.text.splitlines(keepends=True)
    units = []
    for has_text, run in groupby(
        enumerate(lines, start=1), key=lambda item: bool(item[1].strip()),
    ):
        if has_text:
            numbers = [number for number, _ in run]
            units.append(_source_unit(
                source_file.path, lines, numbers[0], numbers[-1],
                kind="text_paragraph",
            ))
    return units
