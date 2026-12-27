"""Certify that references were recorded by one particular KíLín.

A suite can fix a baseline: one version and commit of KíLín that records all
its references. Such a reference gets a certificate beside it,
``<stem>_baseline.json``. It says which KíLín recorded the reference, with
which models, and from which recipe and input files. If one of them changes
later, the certificate no longer fits. A recording from before is never
certified afterwards.

Key Features
------------
- The KíLín that runs has to be exactly the one of the baseline: a checkout
  without changes, or an installed package with its original files.
- A certificate is written only by the process that recorded the reference,
  and never replaced.
- Without a baseline, a suite compares any two versions of KíLín.

Module Structure
----------------
- ``Baseline``

    Version and commit, and the experiments that they have to record.

- ``identify_runtime``, ``verify_runtime``

    The KíLín that runs, if it is the one of the baseline.

- ``recipe_identity``, ``reference_models``

    The parts of a certificate.

- ``publish_baseline``, ``verify_reference``, ``certified_sources``

    Write, check and read certificates.

- ``verify_replay_rows``

    Which replays of a run were not made by the baseline.

Examples
--------
>>> from kilin.system_testing.baseline import Baseline
>>> Baseline("0.1.0", "0" * 40, ("010_hello_world",)).experiments
('010_hello_world',)

"""

from __future__ import annotations

from base64 import urlsafe_b64encode
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import new as hash_new, sha256
from importlib.metadata import distribution
import json
from pathlib import Path

import kilin
from kilin._paths import is_linked
from kilin.atomic_writes import atomic_create_text
from kilin.tools import PLUGIN_API_VERSION

from ._experiment_files import ExperimentFiles

from .replay_management import _environment

__all__ = [
    "Baseline", "certified_sources", "identify_runtime", "publish_baseline",
    "recipe_identity", "reference_models", "verify_reference",
    "verify_replay_rows", "verify_runtime",
]


@dataclass(frozen=True, slots=True)
class Baseline:
    """The KíLín that records the references of a suite.

    Attributes
    ----------
    version: str
        Its version.
    commit: str
        Its complete Git commit.
    experiments: tuple[str, ...]
        All experiments that belong to the baseline.
    project_type_schema: int | None
        Generation of the project-type format, if the suite has external
        project types. None does not check it.
    tool_api: int | None
        Generation of the interface for tools, if the suite has external
        tools. None does not check it.

    """

    version: str
    commit: str
    experiments: tuple[str, ...]
    project_type_schema: int | None = None
    tool_api: int | None = None


def _check_installed_files(version: str) -> None:
    """Check that an installed KíLín has the files that were published.

    Parameters
    ----------
    version: str
        Expected version.

    Raises
    ------
    RuntimeError
        If the package that runs is not this distribution, or if one of its
        files was changed.

    """

    package = distribution("kilin")
    if (package.version != version or
            Path(package.locate_file("kilin/__init__.py")).resolve()
            != Path(kilin.__file__).resolve()):
        raise RuntimeError("Cannot identify the installed distribution.")
    checked = 0
    for entry in package.files or ():
        if (not entry.parts or entry.parts[0] != "kilin"
                or entry.hash is None):
            continue
        actual = hash_new(entry.hash.mode,
                          entry.locate().read_bytes()).digest()
        if urlsafe_b64encode(actual).decode().rstrip("=") != entry.hash.value:
            raise RuntimeError(f"Modified installed file: {entry}")
        checked += 1
    if not checked:
        raise RuntimeError("Installed package lacks recorded file hashes.")


def identify_runtime(baseline: Baseline, version: str | None = None) -> dict:
    """Identify the KíLín that runs, if it is the one of the baseline.

    Parameters
    ----------
    baseline: Baseline
        Baseline of the suite.
    version: str | None, optional
        Version that the user asked for. Defaults to None, for that of the
        baseline.

    Returns
    -------
    dict
        Version, digest of the package, commit, Python and platform.

    Raises
    ------
    RuntimeError
        If another KíLín runs, or one with changes. An installed package is
        accepted if its files are the published ones.

    """

    if (version not in (None, baseline.version)
            or kilin.__version__ != baseline.version):
        raise RuntimeError(f"Expected KíLín {baseline.version}; got "
                           f"{kilin.__version__}.")
    if any(expected not in (None, actual) for expected, actual in (
            (baseline.project_type_schema,
             kilin.PROJECT_TYPE_SCHEMA_VERSION),
            (baseline.tool_api, PLUGIN_API_VERSION))):
        raise RuntimeError("Unexpected extension contracts.")
    runtime = _environment()
    if runtime["git_revision"] is None:
        _check_installed_files(baseline.version)
    elif (runtime["git_revision"] != baseline.commit
            or runtime["git_dirty"] is not False):
        raise RuntimeError("Expected the unmodified checkout of the "
                           "baseline.")
    return runtime


def verify_runtime(baseline: Baseline, expected: Mapping) -> None:
    """Check that another process runs the same KíLín.

    Parameters
    ----------
    baseline: Baseline
        Baseline of the suite.
    expected: Mapping
        Result of ``identify_runtime`` in the process that started this one.

    Raises
    ------
    RuntimeError
        If they differ.

    """

    if identify_runtime(baseline) != expected:
        raise RuntimeError("KíLín differs from the one that started the run.")


def _digest(path: Path) -> str:
    """Fingerprint a file.

    Parameters
    ----------
    path: pathlib.Path
        Regular file.

    Returns
    -------
    str
        SHA-256.

    Raises
    ------
    ValueError
        If this is a link or no file.

    """

    if is_linked(path) or not path.is_file():
        raise ValueError(f"Expected regular file: {path}")
    return sha256(path.read_bytes()).hexdigest()


def recipe_identity(workspaces: Path, stem: str) -> dict[str, str]:
    """Fingerprint what a reference is recorded from.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the recipes.
    stem: str
        Name of the experiment.

    Returns
    -------
    dict[str, str]
        SHA-256 of the recipe, of its input files and of the ``suite.py``
        beside the folder, by their path in the suite.

    Raises
    ------
    ValueError
        If one of them is a link, or if the recipe is missing.

    """

    root = workspaces.parent
    files = ExperimentFiles(workspaces, stem)
    inputs = [files.recipe]
    if is_linked(files.fixtures):
        raise ValueError(f"Linked fixtures: {files.fixtures}")
    for path in files.fixtures.rglob("*"):
        if is_linked(path):
            raise ValueError(f"Linked fixture: {path}")
        if (path.is_file() and "__pycache__" not in path.parts
                and path.suffix not in (".pyc", ".pyo")
                and path.name != ".DS_Store"):
            inputs.append(path)
    if (root / "suite.py").exists():
        inputs.append(root / "suite.py")
    return {path.relative_to(root).as_posix(): _digest(path)
            for path in sorted(inputs)}


def reference_models(
    workspaces: Path, stem: str, runtime: Mapping, backend: str,
) -> dict:
    """Read from a recording which models it used.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the reference.
    stem: str
        Name of the experiment.
    runtime: Mapping
        KíLín that should have recorded it.
    backend: str
        Backend that it should have used.

    Returns
    -------
    dict
        Backend, chat, embedding and routing models.

    Raises
    ------
    InvalidRecordingError
        If the recording is not valid.
    RuntimeError
        If it was made with another version or backend.

    """

    from .experiment import Experiment

    report = Experiment(ExperimentFiles(workspaces, stem).original).validate()
    report.raise_for_errors()
    versions = {
        event.details.get("environment", {}).get("packages", {}).get("kilin")
        for event in report.events if event.event_type == "trace.started"
    }
    if versions != {runtime["kilin_version"]}:
        raise RuntimeError(f"Unexpected recorded package versions: {versions}")
    create = next(op for op in report.operations
                  if op.kind == "create_project")
    config, = create.matching("gui.project.configuration.effective")
    profile = config.details["profile"]
    if profile["backend"] != backend:
        raise RuntimeError("Recorded backend differs from suite backend.")
    return {
        "backend": backend,
        "chat": profile[f"chat_{backend}"],
        "embedding": profile[f"embedding_{backend}"],
        "router_models": config.details["router_models"],
    }


def _certificate(
    workspaces: Path, stem: str, runtime: Mapping, backend: str,
    inputs: Mapping[str, str],
) -> dict:
    """Write down what a certificate says.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the reference.
    stem: str
        Name of the experiment.
    runtime: Mapping
        KíLín that recorded it.
    backend: str
        Its backend.
    inputs: Mapping[str, str]
        Fingerprints of recipe and input files.

    Returns
    -------
    dict
        Content of the file.

    """

    return {"format": 1, "runtime": runtime, "backend": backend,
            "models": reference_models(workspaces, stem, runtime, backend),
            "inputs": inputs,
            "reference_sha256": _digest(
                ExperimentFiles(workspaces, stem).receipt)}


def publish_baseline(
    baseline: Baseline, workspaces: Path, stem: str, runtime: Mapping,
    backend: str, inputs: Mapping[str, str],
) -> None:
    """Certify a reference that this process has just recorded.

    Parameters
    ----------
    baseline: Baseline
        Baseline of the suite.
    workspaces: pathlib.Path
        Folder with the reference.
    stem: str
        Name of the experiment.
    runtime: Mapping
        Result of ``identify_runtime`` in the process that started this one.
    backend: str
        Backend of the run.
    inputs: Mapping[str, str]
        Result of ``recipe_identity`` before the recording.

    Raises
    ------
    RuntimeError
        If KíLín, the recipe or an input file has changed meanwhile.
    FileExistsError
        If there is a certificate already.

    """

    verify_runtime(baseline, runtime)
    if recipe_identity(workspaces, stem) != inputs:
        raise RuntimeError("Recipe or fixture changed during generation.")
    data = _certificate(workspaces, stem, runtime, backend, inputs)
    atomic_create_text(
        ExperimentFiles(workspaces, stem).certificate,
        json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def verify_reference(
    workspaces: Path, stem: str, runtime: Mapping, backend: str,
) -> None:
    """Check that a reference belongs to the baseline.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the reference and its certificate.
    stem: str
        Name of the experiment.
    runtime: Mapping
        Result of ``identify_runtime``.
    backend: str
        Backend of the run.

    Raises
    ------
    RuntimeError
        If there is no certificate, or if it does not fit any more. Nothing
        is changed.

    """

    path = ExperimentFiles(workspaces, stem).certificate
    if is_linked(path) or not path.is_file():
        raise RuntimeError("Historical/unproven reference; preserve it "
                           "separately before generating a new baseline.")
    expected = _certificate(workspaces, stem, runtime, backend,
                            recipe_identity(workspaces, stem))
    if json.loads(path.read_text(encoding="utf-8")) != expected:
        raise RuntimeError("Reference baseline identity does not match.")


def verify_replay_rows(
    rows: Iterable[Mapping], runtime: Mapping,
) -> list[str]:
    """Find replays that were not made by the baseline.

    Parameters
    ----------
    rows: Iterable[Mapping]
        Result rows of ``batch.run_batch``.
    runtime: Mapping
        Result of ``identify_runtime``.

    Returns
    -------
    list[str]
        Experiments whose new replay has another KíLín in its own record,
        or none.

    """

    failures = []
    for row in rows:
        if row["replay_status"] != "completed":
            continue
        execution = row.get("replay_execution") or {}
        environment = (execution.get("recorded") or {}).get(
            "environment", {})
        if (execution.get("status") != "recorded"
                or {key: environment.get(key) for key in runtime}
                != runtime):
            failures.append(row["experiment"])
    return failures


def certified_sources(
    workspaces: Path, stems: Iterable[str],
) -> dict[str, dict]:
    """Read from the certificates which KíLín recorded the references.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the certificates.
    stems: Iterable[str]
        Experiments.

    Returns
    -------
    dict[str, dict]
        Version, commit and whether it had changes, for each experiment with
        a readable certificate, as ``run_bundle.save_run_bundle`` needs it.

    """

    sources = {}
    for stem in stems:
        try:
            path = ExperimentFiles(workspaces, stem).certificate
            runtime = json.loads(path.read_text(encoding="utf-8"))["runtime"]
            sources[stem] = {"version": runtime["kilin_version"],
                             "git_revision": runtime.get("git_revision"),
                             "git_dirty": runtime.get("git_dirty")}
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sources
