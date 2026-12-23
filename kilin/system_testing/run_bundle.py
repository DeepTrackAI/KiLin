"""Collect the files needed to assess a system-test run in one zip.

A run leaves its results in many places: the workspaces, the reports beside
them and the transcripts. The bundle holds what somebody else, or a later
comparison, needs to understand the run without the test repository. Its name
says which KíLín recorded the references and which one replayed them, for
example ``KiLin 0.1.0b3 main 401b778 vs KiLin 0.1.0b4 develop 617e704.zip``.

Key Features
------------
- Paths in the zip are relative to the test repository, so a bundle can be
  unpacked over a checkout or inspected on its own.
- ``MANIFEST.json`` names both KíLín sources, the suite, the experiments and
  every file.
- A suite adds its own files, such as certificates or annotations.
- An existing bundle is never replaced.

Module Structure
----------------
- ``save_run_bundle``

    Write the zip.

- ``reference_source``

    The KíLín that recorded the references.

- ``run_name``

    The name of a bundle.

Notes
-----
The repository has the usual layout: ``workspaces/`` with the original and
replay workspaces and their reports, and ``transcripts/`` beside it.

Examples
--------
>>> from kilin.system_testing.run_bundle import save_run_bundle
>>> from kilin.system_testing.source_identity import kilin_source
>>> # save_run_bundle(".", ["010_hello_world"], kilin_source())

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from .source_identity import _git

__all__ = ["reference_source", "run_name", "save_run_bundle"]

_DIRECTORY = "_run_bundles"
_SUMMARIES = ("_batch_summary.json", "_batch_summary.md")
# Per experiment, beside its original workspace.
_REPORTS = ("_comparison.json", "_comparison.md", "_analysis.md",
            "_reference.json")
# Inside the original and replay workspaces, when traces are included.
_WORKSPACE_PARTS = ("logs", "outputs", "llm_settings.json",
                    "source_manifest.json", "sources.json")
_SOURCE = ("version", "git_revision", "git_dirty")


def _recorded_version(workspaces: Path, stem: str) -> str | None:
    """Read which KíLín recorded a reference from its comparison report.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the report.
    stem: str
        Experiment stem.

    Returns
    -------
    str | None
        KíLín version, or None if the report is missing, unreadable or names
        several versions. A recording does not contain the commit.

    """

    try:
        data = json.loads((workspaces / f"{stem}_comparison.json").read_text(
            encoding="utf-8"))
        versions = {
            (environment.get("packages") or {}).get("kilin")
            for environment in data["original"].get("environments") or ()
        } - {None}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return versions.pop() if len(versions) == 1 else None


def reference_source(
    workspaces: str | Path, stems: Iterable[str], *,
    recorded: Mapping[str, Mapping] | None = None,
    checkout: str | Path | None = None,
) -> dict:
    """Identify the KíLín that recorded the selected references.

    Parameters
    ----------
    workspaces: str | pathlib.Path
        Folder with the workspaces and their reports.
    stems: Iterable[str]
        Selected experiments.
    recorded: Mapping[str, Mapping] | None, optional
        What the suite itself knows about the source of single references,
        for example from its certificates: ``version``, ``git_revision`` and
        ``git_dirty`` by stem. Defaults to None. For every other reference,
        the comparison report tells the version only.
    checkout: str | pathlib.Path | None, optional
        KíLín checkout in which the name of the reference commit is looked
        up. Defaults to None.

    Returns
    -------
    dict
        ``version``, ``git_revision``, ``git_dirty`` and ``git_branch``, if
        all references agree. Otherwise these are None, and ``mixed`` lists
        every source that was found.

    """

    found = []
    for stem in stems:
        known = (recorded or {}).get(stem)
        if known is None:
            version = _recorded_version(Path(workspaces), stem)
            known = None if version is None else {"version": version}
        if known is not None:
            source = {key: known.get(key) for key in _SOURCE}
            if source not in found:
                found.append(source)
    if len(found) != 1:
        return {**dict.fromkeys(_SOURCE), "git_branch": None, "mixed": found}
    source = {**found[0], "git_branch": None, "mixed": []}
    if source["git_revision"] and checkout is not None:
        name = _git(Path(checkout), "name-rev", "--name-only",
                    "--no-undefined", "--refs=refs/heads/*",
                    "--refs=refs/remotes/*", "--refs=refs/tags/*",
                    source["git_revision"])
        if name:
            name = re.sub(r"^(remotes/[^/]+/|tags/)", "", name)
            source["git_branch"] = re.sub(r"\^0$", "", name)
    return source


def _label(source: Mapping) -> str:
    """Name one KíLín source for a file name.

    Parameters
    ----------
    source: Mapping
        ``version``, ``git_branch``, ``git_revision`` and ``git_dirty``.

    Returns
    -------
    str
        For example ``KiLin 0.1.0b4 develop 617e704-dirty``.

    """

    version, branch = source.get("version"), source.get("git_branch")
    parts = ["KiLin", version or "unknown"]
    # A release tag repeats the version.
    if branch and branch.removeprefix("v") != version:
        parts.append(branch)
    if source.get("git_revision"):
        parts.append(source["git_revision"][:7]
                     + ("-dirty" if source.get("git_dirty") else ""))
    return " ".join(parts)


def run_name(reference: Mapping, replay: Mapping) -> str:
    """Name a bundle ``<reference> vs <replay>``.

    Parameters
    ----------
    reference: Mapping
        Result of ``reference_source``.
    replay: Mapping
        Source of the replay, from ``source_identity.kilin_source``.

    Returns
    -------
    str
        File stem with letters, digits, spaces, dots, dashes and underscores
        only.

    """

    base = ("KiLin mixed references" if reference.get("mixed")
            else _label(reference))
    name = re.sub(r"[/\\:]+", "-", f"{base} vs {_label(replay)}")
    return re.sub(r"[^\w .-]+", "", name).strip()


def _files(root: Path, stems: Iterable[str], traces: bool,
           extra: Iterable[str | Path]) -> list[Path]:
    """List the files of a bundle.

    Parameters
    ----------
    root: pathlib.Path
        Test repository.
    stems: Iterable[str]
        Selected experiments.
    traces: bool
        Whether to include the content of the workspaces.
    extra: Iterable[str | pathlib.Path]
        The suite's own files and folders.

    Returns
    -------
    list[pathlib.Path]
        Existing regular files, each once. Hidden files, such as locks, are
        left out.

    Raises
    ------
    ValueError
        If one of the suite's own paths is outside the repository.

    """

    workspaces = root / "workspaces"
    candidates = [workspaces / name for name in _SUMMARIES]
    for stem in stems:
        candidates += [workspaces / f"{stem}{suffix}" for suffix in _REPORTS]
        candidates.append(root / "transcripts" / f"{stem}.md")
        if traces:
            candidates += [workspaces / f"{stem}_{side}" / part
                           for side in ("original", "replay")
                           for part in _WORKSPACE_PARTS]
    for path in extra:
        path = root / path
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Not in the test repository: {path}")
        candidates.append(path)
    files = {}
    for path in candidates:
        for file in sorted(path.rglob("*")) if path.is_dir() else (path,):
            if file.is_file() and not file.name.startswith("."):
                files[file] = None
    return list(files)


def save_run_bundle(
    root: str | Path, stems: Iterable[str], source: Mapping, *,
    recorded: Mapping[str, Mapping] | None = None,
    suite: Mapping | None = None, extra: Iterable[str | Path] = (),
    traces: bool = True,
) -> Path:
    """Write ``_run_bundles/<reference> vs <replay>.zip``.

    Parameters
    ----------
    root: str | pathlib.Path
        Test repository, with ``workspaces/`` and ``transcripts/``.
    stems: Iterable[str]
        Experiments of this run.
    source: Mapping
        KíLín source of this run, from ``source_identity.kilin_source``.
    recorded: Mapping[str, Mapping] | None, optional
        See ``reference_source``. Defaults to None.
    suite: Mapping | None, optional
        State of the test repository, from ``source_identity.git_source``.
        Defaults to None.
    extra: Iterable[str | pathlib.Path], optional
        Further files or folders of the suite, absolute or relative to
        ``root``. Those that do not exist are left out. Defaults to none.
    traces: bool, optional
        Also include the traces, outputs and settings of the original and
        replay workspaces. They are larger, and needed to inspect single
        turns. Defaults to True.

    Returns
    -------
    pathlib.Path
        The new zip. If there is one with the same name, it is kept and the
        new one gets a UTC time stamp.

    Raises
    ------
    ValueError
        If one of the suite's own paths is outside the repository.

    """

    root, stems = Path(root).resolve(), list(stems)
    files = _files(root, stems, traces, extra)
    reference = reference_source(
        root / "workspaces", stems, recorded=recorded,
        checkout=(Path(source["path"]).parent
                  if source.get("git_revision") else None),
    )
    name, now = run_name(reference, source), datetime.now(timezone.utc)
    directory = root / _DIRECTORY
    directory.mkdir(exist_ok=True)
    target, copies = directory / f"{name}.zip", 0
    while target.exists():
        stamp = f"{now:%Y%m%dT%H%M%SZ}" + (f"-{copies}" if copies else "")
        target, copies = directory / f"{name} {stamp}.zip", copies + 1
    manifest = {
        "name": name,
        "created_at_utc": now.isoformat(),
        "reference": reference,
        "replay": dict(source),
        "suite": None if suite is None else dict(suite),
        "experiments": stems,
        "traces": traces,
        "files": [path.relative_to(root).as_posix() for path in files],
    }
    partial = target.with_name(target.name + ".partial")
    try:
        with ZipFile(partial, "w", ZIP_DEFLATED) as bundle:
            bundle.writestr("MANIFEST.json", json.dumps(
                manifest, ensure_ascii=False, indent=2) + "\n")
            for path in files:
                bundle.write(path, path.relative_to(root).as_posix())
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target
