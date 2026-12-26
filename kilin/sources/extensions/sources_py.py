"""Partition Python source using syntax-tree declaration boundaries.

The extractor parses text without importing or executing the analyzed file.
Top-level functions, asynchronous functions, and classes retain decorator and
line-range provenance. Class units contain recognized method and intervening
context units so the chunker can split oversized classes structurally.

A syntax error falls back to a whole-file Python unit. The extractor describes
source structure, not runtime objects, imports, or executed control flow.

Key Features
------------

- **AST-based boundaries**

    Use declaration locations, including decorators, to preserve source ranges.

- **Hierarchical classes**

    Expose child methods and context while retaining the complete class text.

- **Text fallback**

    Keep syntactically invalid Python available for retrieval as source text.

Module Structure
----------------

- ``extract_source_units``

    Return natural units from one Python source file.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> report = kilin.scan_repository("/path/to/repository", extensions=[".py"])
>>> units = kilin.extract_source_units(kilin.read_repository_files(report))

"""

from __future__ import annotations

import ast
from pathlib import Path

from kilin.sources import source_kinds as kinds
from kilin.sources.sources import (
    SourceFile,
    SourceUnit,
    _source_unit,
)

__all__ = [
    "extract_source_units",
]


def _renumber_lines(tree: ast.Module, lines: list[str]) -> None:
    """Give the parsed definitions the line numbers of the source units.

    Parameters
    ----------
    tree: ast.Module
        Parsed file; its line numbers are changed.
    lines: list[str]
        Source lines with their endings, as ``str.splitlines`` gives them.

    Notes
    -----
    For Python, only a line feed or a carriage return ends a line. The lines
    of a source unit also end at a form feed, which some files have between
    their parts, and at a few rare characters, as in all other formats.

    """

    # The first source line of each line of Python.
    starts = [1] + [
        number for number, line in enumerate(lines[:-1], start=2)
        if line.endswith(("\n", "\r"))
    ]
    if len(starts) == len(lines):
        return
    starts.append(len(lines) + 1)
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            node.lineno = starts[node.lineno - 1]
            node.end_lineno = starts[node.end_lineno] - 1


def _node_start(node: ast.AST) -> int:
    """Return the first line of a Python definition and its decorators.

    Parameters
    ----------
    node: ast.AST
        Function or class definition.

    Returns
    -------
    int
        First one-based source line.

    """

    decorators = getattr(node, "decorator_list", ())
    lines = [node.lineno]
    lines.extend(decorator.lineno for decorator in decorators)
    return min(lines)


def _divide(
    path: Path,
    lines: list[str],
    nodes: list[ast.stmt],
    first: int,
    last: int,
    class_name: str | None = None,
) -> list[SourceUnit]:
    """Build a unit for each definition, and for the code between them.

    Parameters
    ----------
    path: pathlib.Path
        Relative source path.
    lines: list[str]
        Source lines with their endings.
    nodes: list[ast.stmt]
        Statements of a module or a class, in source order. Only classes and
        functions get units of their own; in a class, only functions.
    first: int
        First line of the module or the class.
    last: int
        Its last line.
    class_name: str | None, optional
        Name of the class. Defaults to ``None`` for a module.

    Returns
    -------
    list[SourceUnit]
        The units in source order. They do not overlap and hold every line
        that is not blank. A class has the units of its methods as children.

    """

    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    if class_name is None:
        context = {"kind": kinds.PYTHON_MODULE_CONTEXT, "symbol": path.stem}
    else:
        context = {"kind": kinds.PYTHON_CLASS_CONTEXT, "symbol": class_name}
    units = []
    for node in nodes:
        is_class = class_name is None and isinstance(node, ast.ClassDef)
        if not is_class and not isinstance(node, functions):
            continue
        start, end = _node_start(node), node.end_lineno
        units.append(_source_unit(path, lines, first, start - 1, **context))
        first = end + 1
        if is_class:
            units.append(_source_unit(
                path, lines, start, end,
                kind=kinds.PYTHON_CLASS, symbol=node.name,
                children=tuple(
                    _divide(path, lines, node.body, start, end, node.name)
                ),
            ))
        elif class_name is None:
            units.append(_source_unit(
                path, lines, start, end,
                kind=kinds.PYTHON_FUNCTION, symbol=node.name,
            ))
        else:
            units.append(_source_unit(
                path, lines, start, end,
                kind=kinds.PYTHON_METHOD, symbol=f"{class_name}.{node.name}",
            ))
    units.append(_source_unit(path, lines, first, last, **context))
    return [unit for unit in units if unit is not None]


def extract_source_units(source_file: SourceFile) -> list[SourceUnit]:
    """Return natural units from one Python source file.

    Parameters
    ----------
    source_file: SourceFile
        Source file converted to text.

    Returns
    -------
    list[SourceUnit]
        Natural units in source order. Invalid Python is one unit.

    """

    path = source_file.path
    lines = source_file.text.splitlines(keepends=True)
    try:
        tree = ast.parse(source_file.text)
    except SyntaxError:
        unit = _source_unit(
            path, lines, 1, len(lines), kind=kinds.PYTHON_FILE,
        )
        return [] if unit is None else [unit]

    _renumber_lines(tree, lines)
    return _divide(path, lines, tree.body, 1, len(lines))
