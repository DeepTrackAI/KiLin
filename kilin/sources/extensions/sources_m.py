"""Partition MATLAB text using recognizable declaration boundaries.

The extractor recognizes class and function declarations and selected class
blocks using line-oriented patterns, and skips comments. It preserves
intervening source context and marks class children such as methods or
constructors where recognized. It is not a full MATLAB parser: nested
constructs can require interpretation beyond these heuristics.

Key Features
------------

- **Structural hints**

    Label recognizable MATLAB classes, functions, and class sections.

- **Context retention**

    Preserve text between declarations for later chunking.

Module Structure
----------------

- ``extract_source_units``

    Return natural units from one MATLAB source file.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".m"])
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

"""

from __future__ import annotations

from collections.abc import Iterator
import re

from kilin.sources import source_kinds as kinds
from kilin.sources.sources import (
    SourceFile,
    SourceUnit,
    _marked_units,
    _source_unit,
)

__all__ = [
    "extract_source_units",
]

# A line that begins a block of a class, such as "methods (Static)".
MATLAB_BLOCK = re.compile(
    r"^\s*(properties|methods|events|enumeration)\s*(?:\([^;]*|%.*)?$",
    re.IGNORECASE,
)
MATLAB_CLASS = re.compile(
    r"^\s*classdef(?:\s*\([^)]*\))?\s+([A-Za-z]\w*)",
    re.IGNORECASE,
)
MATLAB_FUNCTION = re.compile(r"^\s*function\b", re.IGNORECASE)
# Spaces, or the end of a line that goes on after "...".
_GAP = r"(?:[ \t]|\.\.\.[^\n]*\n)*"
# The name in a declaration, after the outputs. A method that reads or sets a
# property is named "get.Power" or "set.Power".
MATLAB_DECLARATION = re.compile(
    rf"^[ \t]*function\b{_GAP}"
    rf"(?:(?:\[(?:{_GAP}[^]. \t\n])*{_GAP}\]|[A-Za-z]\w*){_GAP}={_GAP})?"
    rf"((?:[gs]et\.)?[A-Za-z]\w*)\b(?!{_GAP}=)",
    re.IGNORECASE | re.MULTILINE,
)


def _code_lines(lines: list[str]) -> Iterator[tuple[int, str]]:
    """Yield the lines outside comments, with their numbers.

    Parameters
    ----------
    lines: list[str]
        Source lines with their endings.

    Yields
    ------
    tuple[int, str]
        One-based line number, and the line. A block between ``%{`` and
        ``%}``, each alone on a line, is a comment and can hold others.

    """

    depth = 0
    for line_number, line in enumerate(lines, start=1):
        text = line.strip()
        if text == "%{":
            depth += 1
        elif text == "%}":
            depth = max(depth - 1, 0)
        elif not depth and not text.startswith("%"):
            yield line_number, line


def _matlab_marks(
    lines: list[str], class_name: str | None, first_line: int = 1,
) -> list[tuple[int, dict[str, str | None]]]:
    """Find the lines that begin a function, a method or a block of a class.

    Parameters
    ----------
    lines: list[str]
        Source lines with their endings.
    class_name: str | None
        Enclosing class name, when the file defines a class.
    first_line: int, optional
        First one-based line to inspect. Defaults to ``1``.

    Returns
    -------
    list[tuple[int, dict[str, str | None]]]
        Line, and the kind and symbol of the unit that begins there.

    """

    marks = []
    for line_number, line in _code_lines(lines):
        if line_number < first_line:
            continue

        if MATLAB_FUNCTION.match(line) is not None:
            end = line_number
            while "..." in lines[end - 1] and end < len(lines):
                end += 1
            declaration = MATLAB_DECLARATION.match(
                "".join(lines[line_number - 1:end])
            )
            symbol = None if declaration is None else declaration.group(1)
            kind = kinds.MATLAB_FUNCTION
            if class_name is not None:
                kind = (
                    kinds.MATLAB_CONSTRUCTOR
                    if symbol == class_name
                    else kinds.MATLAB_METHOD
                )
                symbol = (
                    class_name if symbol is None else f"{class_name}.{symbol}"
                )
            marks.append((line_number, {"kind": kind, "symbol": symbol}))
            continue

        # Outside a class, such a word is a variable or a function.
        block = MATLAB_BLOCK.match(line) if class_name else None
        if block is not None:
            kind = f"matlab_{block.group(1).lower()}_block"
            marks.append((line_number, {"kind": kind, "symbol": class_name}))

    return marks


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return natural units from one MATLAB source file.

    Parameters
    ----------
    source_file: SourceFile
        Source file converted to text.

    Returns
    -------
    list[SourceUnit]
        Natural units in source order: the class with its blocks and methods
        as children, or the functions, and the code before them. The source
        is inspected as text and never executed.

    """

    path = source_file.path
    lines = source_file.text.splitlines(keepends=True)
    class_line, class_name = next((
        (number, match.group(1)) for number, line in _code_lines(lines)
        if (match := MATLAB_CLASS.match(line)) is not None
    ), (1, None))
    if class_name is None:
        return _marked_units(
            path, lines, _matlab_marks(lines, None),
            {"kind": kinds.MATLAB_SCRIPT, "symbol": path.stem},
        )

    children = _marked_units(
        path, lines, _matlab_marks(lines, class_name, class_line + 1),
        {"kind": kinds.MATLAB_CLASS_CONTEXT, "symbol": class_name},
        first=class_line,
    )
    units = [
        _source_unit(
            path, lines, 1, class_line - 1,
            kind=kinds.MATLAB_FILE_CONTEXT, symbol=path.stem,
        ),
        _source_unit(
            path, lines, class_line, len(lines),
            kind=kinds.MATLAB_CLASS, symbol=class_name,
            children=tuple(children),
        ),
    ]
    return [unit for unit in units if unit is not None]
