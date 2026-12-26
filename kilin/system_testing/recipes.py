"""Record the references of a suite with its recipes.

A recipe is a notebook, ``workspaces/<name>_generator.ipynb``. Executed, it
records ``<name>_original`` with real models. A run executes each recipe
whose reference is missing in a kernel of its own, and checks new and
existing references before anything is replayed. An existing reference is
never replaced.

Key Features
------------
- The notebook itself is not changed; its outputs are not kept.
- A recording that failed stays where the recipe left it.
- References that belong to a baseline get a certificate.

Module Structure
----------------
- ``run_recipes``

    Record what is missing, and check all selected references.

- ``execute_recipe``

    Execute one notebook.

- ``reference_coverage``

    What a recipe has noted about its recording.

Examples
--------
>>> from kilin.system_testing.recipes import run_recipes
>>> from kilin.system_testing.suite import load_suite
>>> # run_recipes(load_suite(), None, enabled=True, existing="skip")

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Final, TYPE_CHECKING

from kilin._paths import is_linked

from .baseline import recipe_identity, verify_reference, verify_runtime
from .experiment import Experiment
from .reference import inspect_receipt

if TYPE_CHECKING:
    from .suite import Suite
    from .validation import ValidationReport

__all__ = ["execute_recipe", "reference_coverage", "run_recipes"]

# Recipes read here which backend the run uses.
_BACKEND: Final[str] = "KILIN_SYSTEM_TEST_BACKEND"
# The process that records certifies its own KíLín, before and after.
_BEFORE: Final[str] = """
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd().parent))
from kilin.system_testing.baseline import publish_baseline, verify_runtime
from kilin.system_testing.suite import load_suite
_suite = load_suite(Path.cwd().parent)
verify_runtime(_suite.baseline, {runtime!r})
"""
_AFTER: Final[str] = """
publish_baseline(_suite.baseline, _suite.workspaces, {stem!r}, {runtime!r},
                 {backend!r}, {inputs!r})
"""


def execute_recipe(
    path: Path, timeout: int = -1, *, backend: str | None = None,
    runtime: Mapping | None = None, inputs: Mapping[str, str] | None = None,
) -> None:
    """Execute a recipe in a new kernel with this Python.

    Parameters
    ----------
    path: pathlib.Path
        Generator notebook.
    timeout: int, optional
        Seconds for each cell. Defaults to -1, for no limit.
    backend: str | None, optional
        Backend that the recipe should use. Defaults to None, for its own.
    runtime: Mapping | None, optional
        For a reference of the baseline, the result of
        ``baseline.identify_runtime``. Defaults to None.
    inputs: Mapping[str, str] | None, optional
        For a reference of the baseline, the result of
        ``baseline.recipe_identity`` before the start. Defaults to None.

    Raises
    ------
    nbclient.exceptions.CellExecutionError
        If a cell fails.

    """

    import nbformat
    from jupyter_client import AsyncKernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    notebook = nbformat.read(path, as_version=4)
    if runtime is not None:
        stem = path.name.removesuffix("_generator.ipynb")
        notebook.cells.insert(0, nbformat.v4.new_code_cell(
            _BEFORE.format(runtime=dict(runtime)).strip()))
        notebook.cells.append(nbformat.v4.new_code_cell(_AFTER.format(
            stem=stem, runtime=dict(runtime), backend=backend,
            inputs=inputs).strip()))
    with TemporaryDirectory(prefix="kilin-generator-") as folder:
        kernel = Path(folder) / "kilin-local"
        kernel.mkdir()
        spec = {"argv": [sys.executable, "-m", "ipykernel_launcher",
                         "-f", "{connection_file}"],
                "display_name": "KíLín generator", "language": "python"}
        if backend is not None:
            spec["env"] = {_BACKEND: backend}
        (kernel / "kernel.json").write_text(json.dumps(spec),
                                            encoding="utf-8")
        manager = AsyncKernelManager(
            kernel_name="kilin-local",
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[folder]),
        )
        NotebookClient(notebook, km=manager, timeout=timeout,
                       allow_errors=False).execute(
                           cwd=str(path.parent), cleanup_kc=True)


def reference_coverage(
    workspaces: Path, stem: str, *, report: ValidationReport | None = None,
) -> tuple[str, list[str]]:
    """Read what a recipe has noted about its recording.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the reference and its receipt.
    stem: str
        Name of the experiment.
    report: ValidationReport | None, optional
        Validation of the reference, if it is known. Defaults to None.

    Returns
    -------
    tuple[str, list[str]]
        ``available``, ``changed``, ``missing`` or ``invalid``, and the notes
        to review. Only ``available`` describes the reference as it is now.

    """

    original = workspaces / f"{stem}_original"
    path = workspaces / f"{stem}_reference.json"
    if is_linked(path):
        return "invalid", []
    if not path.exists():
        return "missing", []
    if report is None:
        report = Experiment(original).validate()
    receipt = inspect_receipt(original, report)
    status = receipt["status"]
    status = {
        "unchanged": "available", "inspection_only": "available",
        "error": "invalid", "not_validated": "invalid",
        "unavailable": "missing",
    }.get(status, status)
    return status, [note for note in receipt.get("coverage", [])
                    if note.startswith("REVIEW:")]


def _reference_settings(report: ValidationReport) -> dict:
    """Read the settings with which a reference was created.

    Parameters
    ----------
    report: ValidationReport
        Validation of the reference.

    Returns
    -------
    dict
        The ``requested`` and the ``effective`` settings.

    """

    creation = next(op for op in report.operations
                    if op.kind == "create_project")
    settings = creation.request["settings"]
    config, = creation.matching("gui.project.configuration.effective")
    return {"requested": settings["requested_settings"],
            "effective": config.details}


def _record(
    suite: Suite, stem: str, row: dict, *, enabled: bool, existing: str,
    timeout: int, backend: str | None, runtime: Mapping | None,
) -> None:
    """Record a reference if it is missing.

    Parameters
    ----------
    suite: Suite
        The suite.
    stem: str
        Name of the experiment.
    row: dict
        Its result, which gets ``status`` and ``reason``.
    enabled: bool
        See ``run_recipes``.
    existing: str
        See ``run_recipes``.
    timeout: int
        See ``run_recipes``.
    backend: str | None
        See ``run_recipes``.
    runtime: Mapping | None
        See ``run_recipes``.

    Raises
    ------
    FileExistsError
        If something is there that must not be replaced.
    RuntimeError
        If there is no recipe, or if it published nothing.
    ValueError
        If the reference is no ordinary folder.

    """

    workspaces = suite.workspaces
    original = workspaces / f"{stem}_original"
    if is_linked(original):
        raise ValueError(f"Linked original: {original}")
    if original.exists():
        if not original.is_dir():
            raise ValueError(f"Invalid original: {original}")
        if enabled and existing == "error":
            raise FileExistsError(original)
        row["reason"] = "Existing original preserved"
        return
    if not enabled:
        row["reason"] = "RUN_GENERATORS is False; no original"
        return
    recipe = workspaces / f"{stem}_generator.ipynb"
    if not recipe.is_file():
        raise RuntimeError("Required generator notebook missing.")
    if runtime is None:
        execute_recipe(recipe, timeout, backend=backend)
    else:
        certificate = workspaces / f"{stem}_baseline.json"
        if certificate.exists() or is_linked(certificate):
            raise FileExistsError(certificate)
        execute_recipe(recipe, timeout, backend=backend, runtime=runtime,
                       inputs=recipe_identity(workspaces, stem))
    receipt = workspaces / f"{stem}_reference.json"
    if (not original.is_dir() or is_linked(original)
            or not receipt.is_file() or is_linked(receipt)):
        raise RuntimeError("Generator did not publish a reference.")
    row["status"] = "completed"


def _check(
    suite: Suite, stem: str, row: dict, *, backend: str | None,
    runtime: Mapping | None,
) -> None:
    """Check a reference, new or not.

    Parameters
    ----------
    suite: Suite
        The suite.
    stem: str
        Name of the experiment.
    row: dict
        Its result, which gets what was found.
    backend: str | None
        See ``run_recipes``.
    runtime: Mapping | None
        See ``run_recipes``.

    Raises
    ------
    InvalidRecordingError
        If the recording is not valid.
    RuntimeError
        If the reference does not follow the rules of the suite or, in a run
        with the baseline, is not certified.
    ValueError
        If it was recorded with another backend.

    """

    workspaces = suite.workspaces
    original = workspaces / f"{stem}_original"
    row["reference_validation"] = "invalid"
    report = Experiment(original).validate()
    status, findings = reference_coverage(workspaces, stem, report=report)
    row.update(coverage_status=status, coverage_review=findings)
    report.raise_for_errors()
    row["reference_validation"] = "valid"
    settings = _reference_settings(report)
    row["reference_settings"] = settings
    recorded = settings["effective"]["profile"]["backend"]
    if backend is not None and recorded != backend:
        raise ValueError(
            f"Original uses {recorded}, not {backend}. "
            "Preserve it separately before generating again."
        )
    if runtime is not None:
        if status != "available":
            raise RuntimeError("Baseline receipt is not available.")
        verify_reference(workspaces, stem, runtime, backend)
    if row["status"] == "completed" and status != "available":
        raise RuntimeError("New reference receipt is not valid.")
    if stem in suite.sources:
        check = row["source_contracts"]
        try:
            notes = suite.check_source_recording(stem, report)
            check.update(status="review" if any(
                note.startswith("REVIEW:") for note in notes)
                else "verified", notes=notes)
        except Exception as error:
            check.update(status="failed", error=str(error))
            raise
    row["recorded_contracts"] = suite.check_recorded_contracts(
        stem, report, original, strict=runtime is not None)
    if row["recorded_contracts"]["status"] == "failed":
        raise RuntimeError(row["recorded_contracts"]["error"])


def run_recipes(
    suite: Suite, experiments: Iterable[str] | None, *, enabled: bool,
    existing: str, timeout: int = -1, backend: str | None = None,
    runtime: Mapping | None = None,
) -> tuple[list[str], list[dict], list[Path]]:
    """Record missing references, and check all selected ones.

    Parameters
    ----------
    suite: Suite
        The suite.
    experiments: Iterable[str] | None
        Names of the experiments. None selects all with a recipe or a
        reference, or, with ``runtime``, all of the baseline. An empty
        selection only checks the other arguments.
    enabled: bool
        Whether to record. Otherwise only existing references are checked.
    existing: str
        ``skip`` keeps an existing reference and goes on with it, ``error``
        reports it.
    timeout: int, optional
        Seconds for each cell of a recipe. Defaults to -1, for no limit.
    backend: str | None, optional
        ``mlx`` or ``torch``. A reference by the other one is an error.
        Defaults to None, for the backend that a recipe names itself.
    runtime: Mapping | None, optional
        Result of ``baseline.identify_runtime``. All references then have to
        belong to the baseline. Defaults to None, for a comparison of any two
        versions.

    Returns
    -------
    tuple[list[str], list[dict], list[pathlib.Path]]
        Selected names, one result for each, and the references that can be
        replayed. An error of one experiment stands in its result and does
        not stop the others.

    Raises
    ------
    ValueError
        If an argument or the name of an experiment is wrong.
    RuntimeError
        If KíLín is not the one of the baseline.

    """

    if backend not in (None, "mlx", "torch"):
        raise ValueError("Expected mlx or torch backend.")
    if existing not in ("skip", "error"):
        raise ValueError("EXISTING_ORIGINAL must be skip or error.")
    available = set(suite.recipes()) | {
        path.name.removesuffix("_original")
        for path in suite.workspaces.glob("*_original")}
    if runtime is not None:
        verify_runtime(suite.baseline, runtime)
        available = set(suite.baseline.experiments)
    selected = sorted(available if experiments is None else set(experiments))
    unknown = set(selected) - available
    if unknown:
        raise ValueError(f"Unknown experiments: {sorted(unknown)}")
    results, eligible = [], []
    for stem in selected:
        original = suite.workspaces / f"{stem}_original"
        row = {"experiment": stem, "status": "skipped", "error": None,
               "reason": None, "coverage_status": "not_run",
               "coverage_review": [], "reference_validation": "not_run",
               "reference_settings": None,
               "source_contracts": {"status": "not_run", "notes": [],
                                    "error": None}}
        try:
            _record(suite, stem, row, enabled=enabled, existing=existing,
                    timeout=timeout, backend=backend, runtime=runtime)
            if original.is_dir() and not is_linked(original):
                _check(suite, stem, row, backend=backend, runtime=runtime)
                eligible.append(original)
        except Exception as error:
            row.update(status="failed", error=str(error))
        results.append(row)
        print(stem, row["status"], row["error"] or row["reason"] or "")
    return selected, results, eligible
