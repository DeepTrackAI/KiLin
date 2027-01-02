"""Extract code with its printed output, and Markdown, from notebook JSON.

This hook reads notebook cells from the already-loaded JSON text. Only code
and Markdown cells become source units; execution state, attachments, and raw
cells are not indexed here. Cell numbers are one-based positions in the
original cell sequence, including cells skipped by the extractor. Line ranges
are local to each cell, not to the notebook JSON document.

Key Features
------------

- **Cell provenance**

    Preserve the original notebook path and cell position.

- **Printed output with its code**

    Put what a cell has printed below its code, after a line "Output:", so
    that a value is found together with the code that gave it. At most
    ``_MAX_OUTPUT_CHARACTERS`` are kept for each cell.

- **Text-only extraction**

    Use the saved text without executing cells. Leave out warnings (stderr),
    progress widgets, tracebacks and pictures.

Module Structure
----------------

- ``extract_source_units``

    Return non-empty code and Markdown cells from one notebook.

- ``_output_text``

    Return what one code cell has printed, shortened if it is long.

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
import re
from typing import Final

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

# Of a longer output, half of this is kept from its beginning and half from
# its end. Most tables of results fit, also that of a regression with a dozen
# variables. A whole log would hide the code, and fill the context of the
# model. See "Notebooks" in docs/source_pipeline.md.
_MAX_OUTPUT_CHARACTERS: Final[int] = 3000
# The text of a widget is its state when it was made, such as "0%".
_WIDGET: Final[str] = "application/vnd.jupyter.widget-view+json"
_TERMINAL_CODES: Final[re.Pattern[str]] = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"
)


def _joined(value: object) -> str:
    """Return a text that a notebook keeps as one string or list of lines.

    Parameters
    ----------
    value: object
        Value from the JSON of the notebook.

    Returns
    -------
    str
        The text, empty for a value of another form.

    """

    parts = value if isinstance(value, list) else [value]
    return "".join(part for part in parts if isinstance(part, str))


def _output_text(outputs: object) -> str:
    """Return what one code cell has printed, shortened if it is long.

    Printed text (stdout), the plain text of a result, and the name and
    message of an error are read, in their order. Of a picture this is only
    a line such as ``<Figure size 640x480 with 1 Axes>``. Warnings and other
    text on stderr, progress widgets and tracebacks are left out, and so is
    what has another form than Jupyter gives it.

    Parameters
    ----------
    outputs: object
        ``outputs`` of the cell in the JSON of the notebook.

    Returns
    -------
    str
        At most ``_MAX_OUTPUT_CHARACTERS`` of the text, cut at the ends of
        lines, and a line that says how many characters are left out. Empty
        if the cell has printed nothing.

    """

    text = ""
    for output in outputs if isinstance(outputs, list) else []:
        if not isinstance(output, dict):
            continue
        if output.get("name") == "stdout":
            # One line can come in several pieces that follow each other.
            text += _joined(output.get("text"))
            continue
        shown, data = "", output.get("data")
        if output.get("output_type") == "error":
            shown = ": ".join(filter(None, (
                _joined(output.get("ename")), _joined(output.get("evalue")),
            )))
        elif isinstance(data, dict) and _WIDGET not in data:
            shown = _joined(data.get("text/plain"))
        # Any other output begins a new line, also if it is not read.
        text = (text.rstrip("\n") + "\n" + shown).rstrip("\n") + "\n"

    text = _TERMINAL_CODES.sub("", text)
    # Half of an emoji could not be saved.
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    # A progress bar writes over its line: only the last state was left.
    text = "\n".join(
        line.rstrip().rsplit("\r", 1)[-1] for line in text.split("\n")
    ).strip("\n")
    if len(text) <= _MAX_OUTPUT_CHARACTERS:
        return text
    half = _MAX_OUTPUT_CHARACTERS // 2
    beginning = text[:half].rsplit("\n", 1)[0]
    end = text[-half:].split("\n", 1)[-1]
    left_out = len(text) - len(beginning) - len(end)
    return f"{beginning}\n[… {left_out:,} characters left out …]\n{end}"


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Extract code cells with their printed output, and Markdown cells.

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
        text = "".join(parts)
        output = (
            _output_text(cell.get("outputs")) if cell_type == "code" else ""
        )
        if output:
            line_end = "" if text.endswith("\n") else "\n"
            text = f"{text}{line_end}Output:\n{output}"
        lines = text.splitlines(keepends=True)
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
