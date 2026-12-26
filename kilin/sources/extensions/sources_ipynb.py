"""Extract code and Markdown cell text from notebook JSON.

This hook reads notebook cells from the already-loaded JSON text. Only code
and Markdown cells become source units; outputs, execution state, attachments,
and raw cells are not indexed here. Cell numbers are one-based positions in
the original cell sequence, including cells skipped by the extractor.
Line ranges are local to each cell, not to the notebook JSON document.

Key Features
------------

- **Cell provenance**

    Preserve the original notebook path and cell position.

- **Text-only extraction**

    Use cell source text without executing cells or indexing output payloads.

Module Structure
----------------

- ``extract_source_units``

    Return non-empty code and Markdown cells from one notebook.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository(
...     "/path/to/repository", extensions=[".ipynb"],
... )
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

"""

from __future__ import annotations

import json

from kilin.sources.extensions.sources_md import _markdown_headings
from kilin.sources.sources import (
    _SourceContentError,
    SourceFile,
    SourceUnit,
    _source_unit,
)

__all__ = [
    "extract_source_units",
]


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Extract code and Markdown cells without stored outputs or metadata.

    Parameters
    ----------
    source_file: SourceFile
        Notebook JSON converted to text.

    Returns
    -------
    list[SourceUnit]
        Non-empty code and Markdown cells with one-based cell provenance, in
        notebook order.

    Raises
    ------
    ValueError
        If the notebook is malformed.

    """

    invalid = _SourceContentError(
        f"Invalid Jupyter notebook: {source_file.path.as_posix()}"
    )
    try:
        cells = json.loads(source_file.text)["cells"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise invalid from error
    if not isinstance(cells, list):
        raise invalid

    units: list[SourceUnit] = []
    for cell_number, cell in enumerate(cells, start=1):
        if not (isinstance(cell, dict)
                and isinstance(cell.get("cell_type"), str)):
            raise invalid
        cell_type = cell["cell_type"]
        if cell_type not in {"code", "markdown"}:
            continue
        # The text of a cell is one string or a list of lines.
        source = cell.get("source", "")
        parts = source if isinstance(source, list) else [source]
        if not all(isinstance(part, str) for part in parts):
            raise invalid
        lines = "".join(parts).splitlines(keepends=True)
        headings = (
            _markdown_headings(lines) if cell_type == "markdown" else []
        )
        unit = _source_unit(
            source_file.path,
            lines,
            1,
            len(lines),
            kind=f"notebook_{cell_type}",
            section=headings[0][1] if headings else None,
            cell=cell_number,
        )
        if unit is not None:
            units.append(unit)
    return units
