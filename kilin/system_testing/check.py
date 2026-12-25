"""Check the recipes and input files of a suite before a run.

A run can take hours. A recipe with a syntax error, or an input file that was
changed by accident, should be found before the first model is loaded, not in
the middle. The check reads files only and takes a moment. A run starts with
it, and it can be made by hand::

    python -m kilin.system_testing.check

Key Features
------------
- Every recipe is a readable notebook, and its code compiles.
- Every input file is the one that is listed in
  ``workspaces/GENERATOR_FIXTURES.md``, if the suite has this list.
- A recipe reads only its own input files, so that a change for one
  experiment does not reach another one.
- The rules in ``suite.py`` belong to experiments that exist.

Module Structure
----------------
- ``check_suite``

    Check a suite, or some of its experiments.

- ``SuiteCheck``

    What was found.

- ``main``

    The command.

Notes
-----
The list is a table with the columns file, origin and SHA-256. An origin
``Copy of `other/file` `` promises that both files are the same.

Examples
--------
>>> from kilin.system_testing.check import check_suite
>>> from kilin.system_testing.suite import load_suite
>>> # check_suite(load_suite()).errors

"""

from __future__ import annotations

import argparse
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Final

from .suite import Suite, load_suite

__all__ = ["SuiteCheck", "check_suite", "main"]

_LIST: Final[str] = "GENERATOR_FIXTURES.md"
_ROW: Final[re.Pattern[str]] = re.compile(
    r"\| `([^`]+)` \| (.*) \| `([0-9a-f]{64})` \|")
_COPY: Final[re.Pattern[str]] = re.compile(r"Copy of `([^`]+)`")
_FIXTURES: Final[re.Pattern[str]] = re.compile(r"\w+_fixtures\b")
_SKIPPED: Final[frozenset[str]] = frozenset((
    "__pycache__", "__MACOSX", ".DS_Store"))


@dataclass(frozen=True, slots=True)
class SuiteCheck:
    """What was found in a suite.

    Attributes
    ----------
    errors: tuple[str, ...]
        What has to be corrected before a run.
    notes: tuple[str, ...]
        What does not stop a run.

    """

    errors: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def _check_recipe(path: Path, stem: str) -> tuple[list[str], list[str]]:
    """Check one recipe.

    Parameters
    ----------
    path: pathlib.Path
        Generator notebook.
    stem: str
        Name of its experiment.

    Returns
    -------
    tuple[list[str], list[str]]
        Errors and notes.

    """

    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = [(cell["cell_type"], "".join(cell["source"]), cell)
                 for cell in notebook["cells"]]
        version = notebook["nbformat"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [f"{path.name} is no readable notebook: {error}"], []
    errors, notes = [], []
    if version != 4:
        errors.append(f"{path.name} has the notebook format {version}, "
                      "not 4.")
    names = [cell.get("id") for _, _, cell in cells]
    if len(set(names)) != len(names):
        errors.append(f"{path.name} has two cells with the same id.")
    saved = False
    for number, (kind, source, cell) in enumerate(cells, 1):
        if kind != "code":
            continue
        saved |= bool(cell.get("outputs")) or (
            cell.get("execution_count") is not None)
        try:
            compile(source, f"{path.name}, cell {number}", "exec")
        except SyntaxError as error:
            errors.append(f"{error.filename}, line {error.lineno}: "
                          f"{error.msg}")
    others = {folder for _, source, _ in cells
              for folder in _FIXTURES.findall(source)} - {f"{stem}_fixtures"}
    if others:
        errors.append(f"{path.name} names the input files of another "
                      f"experiment: {', '.join(sorted(others))}")
    if saved:
        notes.append(f"{path.name} was saved with outputs.")
    return errors, notes


def _input_files(workspaces: Path) -> dict[str, str]:
    """Fingerprint all input files.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the folders ``<name>_fixtures``.

    Returns
    -------
    dict[str, str]
        SHA-256 of each file by its path in the folder.

    """

    files = {}
    for folder in sorted(workspaces.glob("*_fixtures")):
        for path in sorted(folder.rglob("*")):
            parts = path.relative_to(workspaces).parts
            if (path.is_file() and path.suffix not in (".pyc", ".pyo")
                    and not any(part in _SKIPPED or part.startswith("._")
                                for part in parts)):
                files["/".join(parts)] = sha256(
                    path.read_bytes()).hexdigest()
    return files


def _check_input_files(
    workspaces: Path, stems: Collection[str],
) -> list[str]:
    """Compare the input files with their list.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the input files and the list.
    stems: Collection[str]
        Experiments that are checked.

    Returns
    -------
    list[str]
        Errors. None if the suite has no list.

    """

    path = workspaces / _LIST
    if not path.is_file():
        return []
    listed, origins, errors = {}, {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _ROW.match(line)
        if match:
            name, origin, digest = match.groups()
            if name in listed:
                errors.append(f"{_LIST} lists {name} twice.")
            listed[name], origins[name] = digest, origin
    files = _input_files(workspaces)

    def belongs(name: str) -> bool:
        """Tell whether a file belongs to a checked experiment.

        Parameters
        ----------
        name: str
            Path in the folder.

        Returns
        -------
        bool
            Whether its folder has the name of one of them.

        """

        return name.split("/")[0].removesuffix("_fixtures") in stems

    for name in sorted(filter(belongs, listed.keys() | files.keys())):
        if name not in files:
            errors.append(f"Missing input file: {name}")
        elif name not in listed:
            errors.append(f"Not in {_LIST}: | `{name}` | … | "
                          f"`{files[name]}` |")
        elif files[name] != listed[name]:
            errors.append(f"Changed input file: {name}")
        copy = _COPY.fullmatch(origins.get(name, ""))
        if copy and listed.get(copy[1]) != listed[name]:
            errors.append(f"{name} is no copy of {copy[1]}.")
    return errors


def check_suite(
    suite: Suite, experiments: Iterable[str] | None = None,
) -> SuiteCheck:
    """Check the recipes and input files of a suite.

    Parameters
    ----------
    suite: Suite
        The suite.
    experiments: Iterable[str] | None, optional
        Names of the experiments. Defaults to None, for all.

    Returns
    -------
    SuiteCheck
        Errors and notes. Nothing is changed and no model is loaded.

    """

    recipes = suite.recipes()
    known = set(recipes) | {
        path.name.removesuffix("_original")
        for path in suite.workspaces.glob("*_original")}
    stems = sorted(known if experiments is None else set(experiments))
    errors, notes = [], []
    if experiments is None:
        named = {"the baseline": suite.baseline.experiments
                 if suite.baseline is not None else (),
                 "a rule": (*suite.sources, *suite.answers)}
        for origin, names in named.items():
            errors += [f"There is no experiment {name}, but {origin} in "
                       "suite.py names it." for name in
                       sorted(set(names) - known)]
        errors += [f"Missing plugin: {path}" for path in suite.plugins
                   if not Path(path).exists()]
    for stem in stems:
        if stem in recipes:
            wrong, remarks = _check_recipe(recipes[stem], stem)
            errors += wrong
            notes += remarks
    errors += _check_input_files(suite.workspaces, stems)
    return SuiteCheck(tuple(errors), tuple(notes))


def main(arguments: Sequence[str] | None = None) -> int:
    """Check the suite in the working directory from the command line.

    Parameters
    ----------
    arguments: Sequence[str] | None, optional
        Arguments without the name of the program. Defaults to None, for
        those of the process.

    Returns
    -------
    int
        0 if a run can start, otherwise 1.

    """

    parser = argparse.ArgumentParser(
        prog="python -m kilin.system_testing.check",
        description="Check the recipes and input files of a test suite.")
    parser.add_argument("experiments", nargs="*",
                        help="names of experiments; all if none is given")
    parser.add_argument("--suite", default=".",
                        help="folder of the suite (default: this folder)")
    options = parser.parse_args(arguments)
    suite = load_suite(options.suite)
    unknown = set(options.experiments) - set(suite.recipes())
    if unknown:
        parser.error(f"unknown experiments: {', '.join(sorted(unknown))}")
    found = check_suite(suite, options.experiments or None)
    for text in found.notes:
        print(f"Note: {text}")
    for text in found.errors:
        print(f"Error: {text}")
    if not found.errors:
        count = len(set(options.experiments) or suite.recipes())
        print("1 recipe and its input files are in order." if count == 1
              else f"{count} recipes and their input files are in order.")
    return 1 if found.errors else 0


if __name__ == "__main__":
    sys.exit(main())
