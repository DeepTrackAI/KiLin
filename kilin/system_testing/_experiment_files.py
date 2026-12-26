"""Name the files of an experiment, which stand beside each other.

Each name begins with that of the experiment. In ``workspaces``,
``010_hello_world`` has::

    010_hello_world_generator.ipynb    recipe, which records the reference
    010_hello_world_fixtures/          documents of the recipe
    010_hello_world_original/          reference
    010_hello_world_reference.json     receipt of the reference
    010_hello_world_baseline.json      certificate of the reference
    010_hello_world_replay/            replay
    010_hello_world_comparison.json    comparison of both, as data
    010_hello_world_comparison.md      the same to read
    010_hello_world_analysis.md        visual summary of the comparison
    010_hello_world.ipynb              notebook about the comparison
    010_hello_world_answers.ipynb      notebook about the answers

Key Features
------------
- One place for all names, so that no module puts them together itself.
- Nothing is read or written, and none of the files need exist.

Module Structure
----------------
- ``ExperimentFiles`` has the paths of one experiment.
- ``experiment_name`` finds its name in that of its reference.
- ``references`` finds the references of a folder.

Examples
--------
>>> from pathlib import Path
>>> from kilin.system_testing._experiment_files import ExperimentFiles
>>> files = ExperimentFiles(Path("workspaces"), "010_hello_world")
>>> files.receipt.name
'010_hello_world_reference.json'
>>> ExperimentFiles.beside(files.original).name
'010_hello_world'

"""

from __future__ import annotations

from pathlib import Path
from typing import Final

__all__ = []

RECIPE: Final[str] = "_generator.ipynb"
FIXTURES: Final[str] = "_fixtures"
ORIGINAL: Final[str] = "_original"
REPLAY: Final[str] = "_replay"
COMPARISON: Final[str] = "_comparison.json"

# In ``workspaces``, for the last run, and beside it, for earlier replays.
BATCH_SUMMARY: Final[tuple[str, str]] = (
    "_batch_summary.json", "_batch_summary.md")
SUITE_SUMMARY: Final[tuple[str, str]] = (
    "_suite_summary.json", "_suite_summary.md")
REPLAY_ARCHIVE: Final[str] = "_replay_archive"


class ExperimentFiles:
    """Paths of everything that belongs to one experiment.

    Attributes
    ----------
    name: str
        Name of the experiment.
    recipe: pathlib.Path
        Notebook that records the reference.
    fixtures: pathlib.Path
        Folder with the documents of the recipe.
    original: pathlib.Path
        Workspace of the reference.
    receipt: pathlib.Path
        What the reference was when it was published.
    certificate: pathlib.Path
        KíLín that recorded the reference, in a suite with a baseline.
    replay: pathlib.Path
        Workspace of the replay.
    comparison: pathlib.Path
        Comparison of both workspaces, as data.
    report: pathlib.Path
        The same comparison to read.
    analysis: pathlib.Path
        Visual summary of the comparison.
    notebooks: dict[str, pathlib.Path]
        Notebooks about the comparison, ``comparison`` and ``answers``.

    """

    def __init__(self, workspaces: Path, name: str) -> None:
        """Name the files. They are not looked for.

        Parameters
        ----------
        workspaces: pathlib.Path
            Folder of the files.
        name: str
            Name of the experiment.

        """
        self.name = name
        self.recipe = workspaces / f"{name}{RECIPE}"
        self.fixtures = workspaces / f"{name}{FIXTURES}"
        self.original = workspaces / f"{name}{ORIGINAL}"
        self.receipt = workspaces / f"{name}_reference.json"
        self.certificate = workspaces / f"{name}_baseline.json"
        self.replay = workspaces / f"{name}{REPLAY}"
        self.comparison = workspaces / f"{name}{COMPARISON}"
        self.report = workspaces / f"{name}_comparison.md"
        self.analysis = workspaces / f"{name}_analysis.md"
        self.notebooks = {"comparison": workspaces / f"{name}.ipynb",
                          "answers": workspaces / f"{name}_answers.ipynb"}

    @classmethod
    def beside(cls, original: Path) -> ExperimentFiles:
        """Find the files beside a reference.

        Parameters
        ----------
        original: pathlib.Path
            Workspace of the reference. If its name does not end in
            ``_original``, the whole name counts as that of the experiment.

        Returns
        -------
        ExperimentFiles
            Paths of its experiment.

        """
        return cls(original.parent, experiment_name(original.name))


def experiment_name(original: str) -> str:
    """Return the name of an experiment.

    Parameters
    ----------
    original: str
        Name of the folder of its reference.

    Returns
    -------
    str
        The name without ``_original``.

    """
    return original.removesuffix(ORIGINAL)


def references(workspaces: Path) -> dict[str, Path]:
    """Find what is named like a reference in a folder.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the experiments. It need not exist.

    Returns
    -------
    dict[str, pathlib.Path]
        Paths by the names of the experiments, in alphabetical order. Whether
        they are folders, and not links, is for the caller to check.

    """
    return {experiment_name(path.name): path
            for path in sorted(workspaces.glob(f"*{ORIGINAL}"))}
