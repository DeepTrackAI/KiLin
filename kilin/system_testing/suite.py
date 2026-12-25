"""Describe what is special to one test suite.

KíLín records, replays and compares experiments. Which experiments there are,
which files their answers may use, and which KíLín is the baseline, only the
suite knows. It says so in one file, ``suite.py``, beside its folder
``workspaces``::

    from pathlib import Path
    from kilin.system_testing.suite import Suite

    SUITE = Suite(Path(__file__).parent)

Every rule is optional. A suite without the file can be run as well.

Key Features
------------
- One object for the run notebook, the recipes and the commands.
- Rules for the sources and the answers of single experiments.
- External plugins and a baseline, if the suite has them.

Module Structure
----------------
- ``Suite``

    The folder of a suite with its rules.

- ``load_suite``

    Read the ``suite.py`` of a folder.

Examples
--------
>>> from kilin.system_testing.suite import Suite
>>> Suite("tests").workspaces.name
'workspaces'

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from typing import Final, TYPE_CHECKING

from .baseline import Baseline
from .recorded_contracts import AnswerRules, check_recorded_contracts
from .source_contracts import SourceRules, check_source_recording

if TYPE_CHECKING:
    from .validation import ValidationReport

__all__ = ["Suite", "load_suite"]

_FILE: Final[str] = "suite.py"
_RECIPE: Final[str] = "_generator.ipynb"


@dataclass(frozen=True)
class Suite:
    """The folder of a suite, and what holds for its experiments.

    Attributes
    ----------
    root: pathlib.Path
        Folder of the suite. It has the folder ``workspaces``.
    sources: Mapping[str, SourceRules]
        Files that the answers of an experiment may use, by its name.
    answers: Mapping[str, AnswerRules]
        What must hold for the answers of an experiment, by its name.
    baseline: Baseline | None
        KíLín that records the references. None if the suite only compares
        versions with each other.
    plugins: tuple[pathlib.Path, ...]
        External plugins that the experiments need: folders of tools and
        JSON files of project types.

    """

    root: Path
    sources: Mapping[str, SourceRules] = field(default_factory=dict)
    answers: Mapping[str, AnswerRules] = field(default_factory=dict)
    baseline: Baseline | None = None
    plugins: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        """Make the folder absolute.

        A recipe may change its working directory later.

        """

        object.__setattr__(self, "root", Path(self.root).resolve())

    @property
    def workspaces(self) -> Path:
        """Return the folder with recipes, workspaces and reports.

        Returns
        -------
        pathlib.Path
            It need not exist.

        """

        return self.root / "workspaces"

    def recipes(self) -> dict[str, Path]:
        """Find the recipes.

        Returns
        -------
        dict[str, pathlib.Path]
            Generator notebooks by the names of their experiments, in
            alphabetical order.

        """

        return {path.name.removesuffix(_RECIPE): path
                for path in sorted(self.workspaces.glob(f"*{_RECIPE}"))}

    def check_source_recording(
        self, stem: str, report: ValidationReport,
    ) -> list[str]:
        """Check which files the answers of an experiment used.

        Parameters
        ----------
        stem: str
            Name of the experiment.
        report: ValidationReport
            Validation of its recording.

        Returns
        -------
        list[str]
            Notes, or an empty list if there are no rules for it.

        Raises
        ------
        RuntimeError
            If an answer used a file that it was not allowed to use.

        """

        rules = self.sources.get(stem)
        return [] if rules is None else check_source_recording(rules, report)

    def check_recorded_contracts(
        self, stem: str, report: ValidationReport, workspace: Path, *,
        strict: bool = True,
    ) -> dict:
        """Check what must hold for the answers of an experiment.

        Parameters
        ----------
        stem: str
            Name of the experiment.
        report: ValidationReport
            Validation of its recording.
        workspace: pathlib.Path
            The recorded workspace.
        strict: bool, optional
            Whether an error counts as failed. Defaults to True.

        Returns
        -------
        dict
            See ``recorded_contracts.check_recorded_contracts``.

        """

        return check_recorded_contracts(
            stem, self.answers.get(stem), report, workspace, strict=strict)


def load_suite(directory: str | Path = ".") -> Suite:
    """Read the ``suite.py`` of a folder.

    Parameters
    ----------
    directory: str | pathlib.Path, optional
        Folder of the suite, or its folder ``workspaces``. Defaults to the
        working directory.

    Returns
    -------
    Suite
        Its ``SUITE``. A suite without rules if the file does not exist.

    Raises
    ------
    ValueError
        If this is no folder of a suite, or if the file has no ``SUITE``.

    """

    root = Path(directory).resolve()
    if root.name == "workspaces":
        root = root.parent
    if not (root / "workspaces").is_dir():
        raise ValueError(f"No folder of a test suite: {root}")
    path = root / _FILE
    if not path.is_file():
        return Suite(root)
    # Not under its usual name: another suite may be loaded already.
    name = f"_suite_{abs(hash(path))}"
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    suite = getattr(module, "SUITE", None)
    if not isinstance(suite, Suite):
        raise ValueError(f"No SUITE in {path}")
    return suite
