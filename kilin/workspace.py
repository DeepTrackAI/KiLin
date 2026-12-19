"""Copy selected local sources into a managed multi-source workspace.

``prepare_sources_workspace`` exclusively creates a new project, copies
selected local inputs into ``sources``, and records origins in
``sources.json``, with each copy's size and modification time at import.
The current ownership format requires explicit source kinds and inventory
containers. Missing copy stamps remain unknown after partial failures;
unsupported record generations are rejected without conversion.
An explicit destination must be nonexistent or empty. Default names are
allocated without reusing occupied folders, even for identical sources.
``add_project_sources`` deliberately imports into a saved project, preserving
existing snapshots unless replacement is explicitly requested. It never
creates or reconfigures the project. Source names are disambiguated as needed.
Directory inputs use conservative repository scanning. Individual-file
inputs bypass scan extension and protected-name filters, while retaining
size and filesystem checks.

The explicit import API is cumulative: reselecting sources copies their current
selected files but does not remove old copies merely because the originals
were deleted or deselected. It differs from the single-source mirroring API
in ``kilin.project``. A workspace organizes local files; it is not an
execution sandbox or a complete defense against hostile filesystem changes.
First-time initialization commits profile.ini last and rolls back newly
created entries on failure. Later cumulative imports can leave earlier
successful copies in place if a subsequent source fails. Source lifecycle
reconciliation records their accepted semantic organization once per batch.
Optional observers receive that outcome independently of physical results.

Key Features
------------

- **Multiple origins**

    Keep source-origin records and allocate noncolliding names within one
    sources directory.

- **Copy stamps**

    Record each copy's size and modification time when it is imported, for
    fast comparison with its original and for detecting edited copies.
    Matching metadata is treated as unchanged, not as proof of equal bytes.

- **Change detection and per-file synchronization**

    Recursively detect eligible new files, changed originals, and deletions.
    A caller may import, replace, keep, delete, or preserve both versions for
    individual files. Metadata-only changes avoid rewriting file contents.
    Restored originals of detached copies require explicit reconciliation.

- **Separately retrievable versions**

    Record earlier snapshots under ``sources/.kilin_versions`` with distinct
    paths, so accepted versions are independently represented in retrieval
    indexes and cited without ambiguity.

- **Selected copying**

    Use profile selection rules and optional per-source selections for
    directory inputs. Preserve existing snapshot files by default; require
    ``replace_existing=True`` to overwrite them. New and updated copies
    obey the saved project file-size limit.

- **Profile integration**

    Apply validated settings only during new-project creation. Existing
    settings change only through the separate configure_project API.

- **Trace integration**

    Emit workspace preparation and source-copy events through the supplied
    sink.

Module Structure
----------------

- ``prepare_sources_workspace``

    Create an independent managed project without changing original sources.

- ``add_project_sources``

    Deliberately add sources to an existing managed project.

- ``preview_project_sources``

    Plan eligible source imports and destinations without copying files.

- ``default_workspace_path``

    Suggest a base name without reserving or establishing ownership.

- ``remove_workspace_sources``

    Delete managed source copies and update provenance, never originals.

- ``find_source_changes``

    List eligible added files and copies whose originals changed or vanished.

- ``sync_project_sources``

    Apply individual changes, optionally retaining both source versions.

- ``list_source_versions``

    List the separate indexed-source identities of retained versions.

- ``include_explicit_imports``

    Preserve explicitly imported files and tracked historical versions during
    RAG source scanning.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin
>>> project = kilin.prepare_sources_workspace(
...     ["/path/to/source_repository"], kilin.project_type_ids()[0],
...     "/path/to/new_workspace",
... )

This writes a workspace copy; it does not alter the source repository.

"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
import re
from pathlib import Path, PurePosixPath
import shutil
import stat
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import (
    Callable, Final, Iterator, Literal, Mapping, NotRequired, Sequence,
    TypeAlias,
    TypedDict, cast,
)
import unicodedata

from kilin._paths import (
    portable_path_identity, relative_posix_path, workspace_child_path,
)
from kilin._project_creation import check_available, destination_path
from kilin._source_ownership import read_mirror_manifest, source_ownership
from kilin._source_manifest import canonical_path, check_aliases
from kilin.project import (
    _require_project_type, _read_project,
    ProjectTypeId,
    QAProject,
    _preparing_project,
    open_project,
)
from kilin.project_layout import validate_project_sources
from kilin.repository import _source_access_error, scan_repository
from kilin.source_manifest import (
    SourceLifecycleResult, _reconcile_source_operation,
)
from kilin.repository_reason_codes import (
    SELECTION_REASON_EMPTY_FILE,
    SELECTION_REASON_FILE_TOO_LARGE,
    SELECTION_REASON_FILE_TYPE_NOT_SELECTED,
    SELECTION_REASON_INSPECTION_FAILED,
    SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT,
)
from kilin.sources.sources import (
    _has_source_adapter,
    _unsupported_format_reason,
)
from kilin._trace_project import ProjectTraceSequence
from kilin.conversation_ownership import ConversationFileLock
from kilin.trace_logging import (
    NullTraceLogger, TraceConfig, TraceLogger, TraceSink,
    _project_trace_logger,
)
from kilin.workspace_resources import PROJECT_SOURCES_DIRECTORY

__all__ = [
    "prepare_sources_workspace",
    "add_project_sources",
    "preview_project_sources",
    "default_workspace_path",
    "remove_workspace_sources",
    "find_source_changes",
    "sync_project_sources",
    "SourceChanges",
    "SourceAction",
    "SourceVersion",
    "list_source_versions",
    "include_explicit_imports",
    "SOURCE_MANIFEST_VERSION",
]

SOURCE_MANIFEST_VERSION: Final[int] = 2

# Workspace folders whose files may be copied into the sources: what KíLín
# wrote (kilin.tools._shared.outputs) and the report templates.
_COPYABLE_WORKSPACE_FOLDERS: Final[tuple[str, ...]] = ("outputs", "templates")
_VERSION_DIRECTORY: Final[str] = ".kilin_versions"
SourceAction: TypeAlias = Literal[
    "import", "replace", "keep", "keep_both", "delete"
]


class _CopyStamp(TypedDict):
    """Size and modification time of one source copy when imported.

    Attributes
    ----------
    size: int
        File size in bytes when the managed copy was imported.
    mtime_ns: int
        Modification time in nanoseconds at that import.

    """

    size: int
    mtime_ns: int


class SourceVersion(TypedDict):
    """One retained and separately indexable source version.

    Attributes
    ----------
    source: str
        Original workspace-relative path, for example ``sources/a/main.py``.
    version: str
        Unique workspace-relative path of the preserved source version.
    sha256: str
        Content hash recorded when the version was preserved.

    """

    source: str
    version: str
    sha256: str


class _StoredVersion(TypedDict):
    """Persisted path and digest for one retained source version.

    Attributes
    ----------
    file: str
        Relative filename within the corresponding imported source.
    path: str
        Saved version path relative to the managed ``sources/`` directory.
    sha256: str
        Lowercase SHA-256 digest of the retained source snapshot.

    """

    file: str
    path: str
    sha256: str


class SourceChanges(TypedDict):
    """Classify differences between imported copies and their original sources.

    The four lists contain workspace-relative paths. ``edited`` copies are
    retained even when their originals changed or disappeared.

    Attributes
    ----------
    added: list[str]
        Newly discovered files that can be imported from tracked folders.
    changed: list[str]
        Existing copies whose original files have changed.
    deleted: list[str]
        Tracked copies whose originals no longer exist.
    edited: list[str]
        Managed copies edited locally and therefore protected from replacement.

    """

    added: list[str]
    changed: list[str]
    deleted: list[str]
    edited: list[str]


class _SourceRecord(TypedDict):
    """Persist ownership and the imported-file inventory for one source.

    Attributes
    ----------
    original: str
        Recorded path of the external source selected for import.
    name: str
        Unique name allocated inside the managed ``sources/`` directory.
    files: list[str]
        Explicit inventory of imported files relative to the original source.
    stamps: dict[str, _CopyStamp]
        Known copy-time metadata; may be empty or partial after a failure.
    kind: "file" | "folder"
        Recorded source type, independent of the current original or copy.
    versions: list[_StoredVersion], optional
        Versions retained from earlier imports, with paths and digests.

    """

    original: str
    name: str
    files: list[str]
    stamps: dict[str, _CopyStamp]
    kind: Literal["file", "folder"]
    versions: NotRequired[list[_StoredVersion]]


def default_workspace_path(
    source_paths: Sequence[str | Path], workspace_root: str | Path
) -> Path:
    """Suggest a deterministic base name without reserving or reusing it.

    Parameters
    ----------
    source_paths: Sequence[str | pathlib.Path]
        Sources whose first entry supplies the name. An empty collection
        uses ``new-project`` as the preferred name.
    workspace_root: str | pathlib.Path
        Parent directory for automatically allocated workspaces.

    Returns
    -------
    pathlib.Path
        Preferred source-name/path-hash destination. Creation may choose a
        numbered sibling when this path is occupied.

    Raises
    ------
    ValueError
        If the parent directory is missing.

    Notes
    -----
    This helper has no filesystem side effects and confers no ownership.
    prepare_sources_workspace reserves the final location exclusively.

    """

    if not isinstance(source_paths, (list, tuple)):
        raise ValueError("Sources must be a list or tuple.")
    if not str(workspace_root).strip():
        raise ValueError("Choose a workspace parent folder.")
    parent = Path(workspace_root).expanduser().resolve()
    if not source_paths:
        return parent / "new-project"
    source = Path(source_paths[0]).expanduser().resolve()
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", source.stem).strip("-._")
    name = name or "project"
    digest = sha256(str(source).encode("utf-8")).hexdigest()[:8]
    return parent / f"{name}-{digest}"


def prepare_sources_workspace(
    source_paths: Sequence[str | Path],
    type_id: ProjectTypeId,
    workspace_directory: str | Path | None = None,
    *,
    workspace_root: str | Path | None = None,
    selected_files: Mapping[str, Sequence[str]] | None = None,
    settings: dict[str, object] | None = None,
    trace: TraceConfig | TraceSink | None = None,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> QAProject:
    """Create a new managed workspace without reusing an existing project.

    Parameters
    ----------
    source_paths: Sequence[str | pathlib.Path]
        List or tuple of files or folders to copy. An empty collection creates
        a source-free project, named ``new-project`` when allocated.
    type_id: ProjectTypeId
        Registered project type.
    workspace_directory: str | pathlib.Path | None, optional
        Explicit nonexistent or empty destination. Defaults to None, requiring
        workspace_root for automatic name allocation.
    workspace_root: str | pathlib.Path | None, optional
        Parent for a default destination: the first source determines its
        name, or ``new-project`` when no sources are supplied. On collision,
        append -2, -3, and so on, even for existing empty folders. Cannot
        be combined with workspace_directory. Defaults to None.
    selected_files: Mapping[str, Sequence[str]] | None, optional
        Exact per-source selections. Defaults to None, using scan selections.
    settings: dict[str, object] | None, optional
        Validated profile overrides for this new project. Defaults to None.
    trace: TraceConfig | TraceSink | None, optional
        Caller-owned diagnostic sink, or a configuration that creates an
        owned project trace after exclusive reservation. Defaults to None.
        No event is emitted before the destination is claimed and inputs
        are validated. A configuration must not specify an output path.

    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Returns
    -------
    QAProject
        New project with managed sources/ and normal resource directories.

    Raises
    ------
    ProjectAlreadyExistsError
        If an explicit destination already contains a profile entry.
    WorkspaceOccupiedError
        If an explicit destination contains other content or is reserved.
    ValueError
        If paths, settings, project type, or selections are invalid.
    OSError
        If exclusive creation, copying, or profile publication fails.
    RuntimeError
        If an owned trace fails under the strict diagnostic policy.

    Notes
    -----
    Creation never resumes a project, applies settings to an existing profile,
    or permits overwriting a destination. Use open_project for read-only
    opening and add_project_sources for intentional cumulative imports.
    profile.ini is published last; failures roll back this attempt's entries.
    Owned completion diagnostics and trace closure precede publication so
    strict diagnostic failures also roll back. Caller-owned diagnostics
    complete after publication, and this function never closes their sink.
    Copying provides organization, not an execution sandbox.

    """

    allocate = workspace_directory is None
    if allocate:
        if workspace_root is None:
            raise ValueError("Choose a workspace folder or parent folder.")
        destination = default_workspace_path(source_paths, workspace_root)
    else:
        if workspace_root is not None:
            raise ValueError("Choose a workspace or its parent, not both.")
        destination = destination_path(workspace_directory)
        check_available(destination)
    return _prepare_sources_workspace(
        source_paths, type_id, destination, selected_files=selected_files,
        settings=settings, trace=trace, allocate=allocate,
        on_organization=on_organization,
    )


def add_project_sources(
    project_directory: str | Path,
    source_paths: Sequence[str | Path],
    *,
    selected_files: Mapping[str, Sequence[str]] | None = None,
    replace_existing: bool = False,
    trace: TraceSink | None = None,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> QAProject:
    """Deliberately import sources into an existing managed workspace.

    Parameters
    ----------
    project_directory: str | pathlib.Path
        Existing project with a managed sources/ directory. Its saved profile
        is authoritative; this operation never creates or reconfigures it.
    source_paths: Sequence[str | pathlib.Path]
        List or tuple of files or directories. Empty collections are allowed.
    selected_files: Mapping[str, Sequence[str]] | None, optional
        Exact selections for each source. Defaults to None, using scan rules.
    replace_existing: bool, optional
        Replace reselected snapshot files only when explicitly requested.
        Defaults to False, preserving existing project-owned copies.
    trace: TraceSink | None, optional
        Caller-owned diagnostic sink. Defaults to None.

    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Returns
    -------
    QAProject
        Existing project after cumulative import and provenance updates.

    Raises
    ------
    FileNotFoundError
        If the destination has no existing project profile.
    ValueError
        If the profile, sources, or selection rules are invalid.
    OSError
        If reading, copying, or updating provenance fails.

    Notes
    -----
    This explicit update is not a multi-file transaction. Successful earlier
    copies may remain if a later source fails. Deleted or deselected originals
    never remove existing snapshots. configure_project remains the separate
    operation for changing saved profile settings.

    """

    project = open_project(project_directory)
    return _prepare_sources_workspace(
        source_paths, project.profile.type_id, project.root,
        selected_files=selected_files, replace_existing=replace_existing,
        trace=trace, existing=project, on_organization=on_organization,
    )



def preview_project_sources(
    project: QAProject, source_paths: Sequence[str | Path], *,
    _skip_unreadable: bool = False,
) -> dict[str, list]:
    """Preview cumulative source imports without modifying the workspace.

    Parameters
    ----------
    project: QAProject
        Opened project with a managed ``sources/`` directory.
    source_paths: Sequence[str | pathlib.Path]
        Candidate direct files and folders, in user-selected order.
    _skip_unreadable: bool, optional
        Internal GUI policy: leave inaccessible selections out of a mixed
        batch, while retaining strict ownership and destination checks.
        Defaults to False.

    Returns
    -------
    dict[str, list]
        ``add`` describes eligible sources and their allocated destination
        names; ``sources`` retains corresponding input values. ``files``
        lists excluded files and selection reasons; ``skipped`` lists folders
        without eligible files. Existing sources use state ``existing``.

    Raises
    ------
    ValueError
        If a source or destination violates import rules, or a directory
        cannot be scanned completely.
    OSError
        If a selected path cannot be inspected.

    Notes
    -----
    The plan shares destination allocation and profile limits with the core
    importer, but does not reserve paths. Copying revalidates these rules.
    Explicit files bypass directory extension and protected-name filters,
    but must have an installed adapter or contain plain UTF-8 text.

    """

    root = _managed_root(project)
    if not isinstance(source_paths, (list, tuple)):
        raise ValueError("Choose source files or folders.")
    records = _source_records(root)
    imported = {item["original"]: item for item in records}
    used = {item["name"] for item in records}
    shown = {
        SELECTION_REASON_FILE_TYPE_NOT_SELECTED,
        SELECTION_REASON_FILE_TOO_LARGE,
        SELECTION_REASON_EMPTY_FILE,
        SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT,
    }
    plan: dict[str, list] = {
        "add": [], "sources": [], "files": [], "skipped": []
    }
    seen: set[Path] = set()
    paths = []
    unavailable = []
    for value in source_paths:
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("Choose source files or folders.")
        try:
            requested = Path(value).expanduser()
            if requested.is_symlink() or requested.is_junction():
                raise ValueError(f"Do not add a symbolic link: {requested}")
            source = requested.resolve(strict=True)
            if not source.is_file() and not source.is_dir():
                raise ValueError(f"Choose a regular file or folder: {source}")
            if source in seen:
                continue
            seen.add(source)
            if (source == root or source.is_relative_to(root)) and not any(
                source.is_relative_to(root / folder)
                and source != root / folder
                for folder in _COPYABLE_WORKSPACE_FOLDERS
            ):
                raise ValueError("Do not add the workspace as its own source.")
            kind = "file" if source.is_file() else "folder"
            record = imported.get(str(source))
            if record is not None and record["kind"] != kind:
                raise ValueError(f"Original source kind changed: {source}")
            if source.is_file():
                size = source.stat().st_size
                if not _eligible_file_size(
                    source, project.profile.max_file_bytes,
                ):
                    plan["files"].append({
                        "path": source.name,
                        "reason_code": (
                            SELECTION_REASON_EMPTY_FILE if size == 0
                            else SELECTION_REASON_FILE_TOO_LARGE
                        ),
                    })
                    continue
                if _skip_unreadable:
                    with source.open("rb") as stream:
                        stream.read(1)
                reason = _unsupported_format_reason(source)
                if reason is not None:
                    plan["files"].append({
                        "path": source.name,
                        "reason_code": (
                            SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT
                        ),
                    })
                    continue
                files = [source.name]
                selected = 1
            else:
                excluded = (
                    (root.relative_to(source).as_posix(),)
                    if root.is_relative_to(source) else ()
                )
                report = scan_repository(
                    source,
                    extensions=project.profile.extensions,
                    max_file_bytes=project.profile.max_file_bytes,
                    exclude_paths=excluded,
                )
                if not report["complete"]:
                    raise ValueError(
                        f"Could not completely scan source folder: {source}"
                    )
                report = _filter_source_formats(report)
                plan["files"].extend({
                    "path": f"{source.name}/{row['path']}",
                    "reason_code": row["reason_code"],
                } for row in report["entries"] if (
                    row["kind"] == "file" and row["reason_code"] in shown
                ))
                files = report["selected_files"]
                selected = len(files)
                if not selected:
                    plan["skipped"].append(str(value))
                    continue
        except OSError as error:
            if not _skip_unreadable or not _source_access_error(error):
                raise
            unavailable.append((str(value), error))
            plan["files"].append({
                "path": str(value),
                "reason_code": SELECTION_REASON_INSPECTION_FAILED,
                "reason": str(error),
            })
            continue
        if record is None:
            name = _unique_name(
                source, used, root / PROJECT_SOURCES_DIRECTORY
            )
            state = "renamed" if name != source.name else "new"
            used.add(name)
        else:
            name = record["name"]
            state = "existing"
        for relative in files:
            canonical_path(relative)
        paths.extend(name if kind == "file" else f"{name}/{relative}"
                     for relative in files)
        plan["add"].append({
            "name": name, "kind": kind, "files": selected,
            "state": state,
        })
        plan["sources"].append(str(value))
    if unavailable and not plan["sources"]:
        raise unavailable[0][1]
    if unavailable:
        plan["unreadable"] = [value for value, _ in unavailable]
    _validate_import_paths(
        root / PROJECT_SOURCES_DIRECTORY, records, paths, reserved=used,
    )
    return plan


def _prepare_sources_workspace(
    source_paths: Sequence[str | Path],
    type_id: ProjectTypeId,
    workspace_directory: str | Path,
    *,
    selected_files: Mapping[str, Sequence[str]] | None = None,
    replace_existing: bool = False,
    settings: dict[str, object] | None = None,
    trace: TraceConfig | TraceSink | None = None,
    existing: QAProject | None = None,
    allocate: bool = False,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> QAProject:
    """Share validated source copying between explicit create and import.

    Parameters
    ----------
    source_paths: Sequence[str | pathlib.Path]
        Original source inputs.
    type_id: ProjectTypeId
        Registered project type, derived from the saved profile for imports.
    workspace_directory: str | pathlib.Path
        Explicit project destination or preferred allocation path.
    selected_files: Mapping[str, Sequence[str]] | None, optional
        Per-source selections. Defaults to None.
    replace_existing: bool, optional
        Explicit snapshot replacement for imports. Defaults to False.
    settings: dict[str, object] | None, optional
        New-profile overrides only. Defaults to None.
    trace: TraceConfig | TraceSink | None, optional
        Caller-owned diagnostic sink, or a configuration that creates an
        owned project trace after exclusive reservation. Defaults to None.
    existing: QAProject | None, optional
        Explicitly opened destination for an import. Defaults to None.
    allocate: bool, optional
        Reserve a fresh default sibling for creation. Defaults to False.

    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Returns
    -------
    QAProject
        Created or deliberately updated project.

    """

    started_at = perf_counter()
    active_trace = (
        trace if trace is not None and not isinstance(trace, TraceConfig)
        else NullTraceLogger()
    )
    owned_trace = None
    owned_creation = False
    if isinstance(trace, TraceConfig) and trace.output_path is not None:
        raise ValueError("Workspace creation allocates its own trace path.")
    _require_project_type(type_id, "type_id")
    if not isinstance(source_paths, (list, tuple)):
        raise ValueError("Choose source files or folders.")
    if type(replace_existing) is not bool:
        raise ValueError("replace_existing must be true or false.")
    if not str(workspace_directory).strip():
        raise ValueError("Choose a workspace folder.")

    workspace = (
        Path(workspace_directory).expanduser().resolve()
        if existing is not None
        else destination_path(
            workspace_directory, allow_occupied_link=allocate
        )
    )
    if workspace in {Path.home().resolve(), Path(workspace.anchor)}:
        raise ValueError(
            "Choose a project workspace, not a home or drive root."
        )
    if not allocate and workspace.exists() and not workspace.is_dir():
        raise NotADirectoryError(f"Choose a workspace folder: {workspace}")
    if existing is not None:
        # Reject invalid ownership before even borrowed trace failure events.
        _source_records(workspace)
    chosen: list[Path] = []
    for value in source_paths:
        source = Path(value).expanduser()
        if source.is_symlink() or source.is_junction():
            raise ValueError(f"Do not add a symbolic link: {source}")
        source = source.resolve(strict=True)
        if not source.is_file() and not source.is_dir():
            raise ValueError(f"Choose a regular file or folder: {source}")
        # A file KíLín wrote (outputs/) or a template may become a source;
        # the rest of the workspace (sources, indexes, logs) may not.
        inside = source == workspace or source.is_relative_to(workspace)
        if not allocate and inside and not any(
            source.is_relative_to(workspace / folder)
            and source != workspace / folder
            for folder in _COPYABLE_WORKSPACE_FOLDERS
        ):
            raise ValueError("Do not add the workspace as its own source.")
        if source not in chosen:
            chosen.append(source)

    selections: dict[str, Sequence[str]] | None = None
    if selected_files is not None:
        if not isinstance(selected_files, Mapping):
            raise ValueError("Source selections must be a path mapping.")
        selections = {}
        for key, files in selected_files.items():
            if not isinstance(key, (str, Path)) or not str(key).strip():
                raise ValueError("Invalid source selection path.")
            original = str(Path(key).expanduser().resolve())
            if original in selections:
                raise ValueError(f"Duplicate source selection: {original}")
            if not isinstance(files, (list, tuple)) or not all(
                isinstance(file, str) for file in files
            ):
                raise ValueError(f"Invalid file selection: {original}")
            selections[original] = files
        expected = {str(source) for source in chosen}
        if selections.keys() != expected:
            missing = sorted(expected - selections.keys())
            unexpected = sorted(selections.keys() - expected)
            raise ValueError(
                "Source selection paths must match requested sources; "
                f"missing: {missing}; unexpected: {unexpected}."
            )

    source_root = workspace / PROJECT_SOURCES_DIRECTORY
    if not allocate and (
        source_root.is_symlink() or source_root.is_junction()
    ):
        raise ValueError("The workspace sources folder must not be a link.")
    preparation = (
        nullcontext((existing, None))
        if existing is not None
        else _preparing_project(
            workspace, type_id, settings=settings, allocate=allocate,
            on_organization=on_organization,
        )
    )

    def complete(prepared: QAProject) -> None:
        """Record successful source preparation for the resolved project.

        Parameters
        ----------
        prepared: QAProject
            Provisional owned creation or validated existing project.

        """

        active_trace.emit(
            "workspace.prepare.completed",
            component="workspace",
            data={
                "batch_id": batch_id,
                "operation": "import" if existing is not None else "create",
                "project_directory": str(prepared.root),
                "source_directory": str(prepared.source),
                "sources_manifest": str(manifest_path),
                "source_count": len(records),
            },
            duration_ms=(perf_counter() - started_at) * 1000,
        )

    try:
        with preparation as (project, journal):
            workspace = project.root
            source_root = project.source
            # A suggested path can be occupied; only the claimed root defines
            # the creation boundary. Never inspect a skipped project's sources.
            if allocate and any(
                source == workspace or source.is_relative_to(workspace)
                for source in chosen
            ):
                raise ValueError("Do not add the workspace as its own source.")
            managed = (workspace / PROJECT_SOURCES_DIRECTORY).resolve(
                strict=True
            )
            if project.source != managed:
                raise ValueError(
                    "project.source must use the managed sources/ folder."
                )
            manifest_path = workspace / "sources.json"
            records = _source_records(workspace)
            by_original = {item["original"]: item for item in records}
            used = {item["name"] for item in records}
            imports = []
            paths = []
            for source in chosen:
                original = str(source)
                kind = "file" if source.is_file() else "folder"
                record = by_original.get(original)
                if record is not None and record["kind"] != kind:
                    raise ValueError(
                        f"Original source kind changed: {source}"
                    )
                if record is None:
                    record = _SourceRecord(
                        original=original,
                        name=_unique_name(source, used, source_root),
                        kind=kind, files=[], stamps={},
                    )
                selection = (
                    selections[original] if selections is not None else None
                )
                files = _selected_source_files(
                    source, project, workspace, selection
                )
                paths.extend(
                    record["name"] if kind == "file"
                    else f"{record['name']}/{relative}"
                    for relative in files
                )
                used.add(record["name"])
                imports.append((source, record, files, selection))
            _validate_import_paths(source_root, records, paths, reserved=used)
            if isinstance(trace, TraceConfig):
                if trace.enabled and journal is not None:
                    directory = project.logs / "traces"
                    paths = (
                        directory / "project.json",
                        ProjectTraceSequence(directory).path,
                    )
                    for path in paths:
                        journal.note(path)
                        journal.note(ConversationFileLock(path).lock_path)
                owned_trace = _project_trace_logger(trace, workspace)
                active_trace = owned_trace
                owned_creation = (
                    existing is None and isinstance(owned_trace, TraceLogger)
                )
            batch_id = active_trace.new_id("source_batch")
            active_trace.emit(
                "workspace.prepare.started",
                component="workspace",
                data={
                    "batch_id": batch_id,
                    "operation": (
                        "import" if existing is not None else "create"
                    ),
                    "source_paths": [str(path) for path in source_paths],
                    "type_id": type_id,
                    "workspace_directory": str(workspace),
                    "selected_files": selected_files,
                    "replace_existing": replace_existing,
                    "settings": settings,
                    "effective_profile": asdict(project.profile),
                },
                status="started",
            )
            reconciliation = (
                _reconcile_source_operation(project, active_trace,
                                            on_organization)
                if existing is not None else nullcontext()
            )
            with reconciliation:
                for source, record, files, selection in imports:
                    destination = source_root / record["name"]
                    copied, preserved = [], []
                    try:
                        copied, preserved = _copy_source(
                            source, destination, files, kind=record["kind"],
                            replace_existing=replace_existing,
                            on_create=(journal.note if journal is not None
                                       else None),
                            progress=(copied, preserved),
                        )
                    except BaseException as error:
                        if journal is None and (copied or preserved):
                            try:
                                _record_import(
                                    record, records, destination, copied,
                                    preserved, manifest_path,
                                )
                            except BaseException as failure:
                                error.add_note(
                                    "Partial import provenance failed: "
                                    f"{failure!r}"
                                )
                        raise
                    if journal is not None:
                        journal.note(manifest_path)
                    _record_import(record, records, destination, copied,
                                   preserved, manifest_path)
                    active_trace.emit(
                        "workspace.source.copied",
                        component="workspace",
                        data={
                            "batch_id": batch_id,
                            "source": str(source),
                            "kind": record["kind"],
                            "workspace_path": destination.relative_to(
                                workspace
                            ).as_posix(),
                            "destination": str(destination),
                            "requested_files": selection,
                            "copied_files": copied,
                            "preserved_files": preserved,
                        },
                    )
            if owned_creation:
                # Finalize the owned diagnostics while all their files are
                # still journaled. A strict failure must prevent publication.
                complete(project)
                owned_trace.close()
        prepared = open_project(workspace)
        if not owned_creation:
            # Borrowed sinks cannot be rolled back with a new workspace;
            # report completion only after the profile is published.
            complete(prepared)
            if isinstance(owned_trace, TraceLogger):
                owned_trace.close()
        return prepared
    except BaseException as error:
        if isinstance(owned_trace, TraceLogger):
            # Rollback may already have removed every trace file. Release
            # resources without writing, preserving the initiating failure.
            try:
                owned_trace.close(emit_event=False)
            except BaseException as cleanup_error:
                error.add_note(
                    f"Project trace cleanup also failed: {cleanup_error!r}"
                )
        raise


def _record_import(
    record: _SourceRecord, records: list[_SourceRecord], destination: Path,
    copied: Sequence[str], preserved: Sequence[str], manifest: Path,
) -> None:
    """Persist the completed portion of one import, including partial copies.

    Parameters
    ----------
    record: _SourceRecord
        Ownership record for this original source.
    records: list[_SourceRecord]
        Current managed import inventory.
    destination: pathlib.Path
        Managed copy of the original file or directory.
    copied: Sequence[str]
        Files whose copy completed successfully.
    preserved: Sequence[str]
        Existing selected snapshots left untouched.
    manifest: pathlib.Path
        Managed import provenance path.

    """
    if record["kind"] == "file":
        record["files"] = list(copied) + list(preserved)
    else:
        inventory = set(record["files"]) | set(copied)
        record["files"] = sorted(
            relative for relative in inventory
            if _is_regular_snapshot(destination, relative)
        )
    try:
        _stamp_copies(record, destination, copied)
    except OSError as error:
        # Completed copies still belong to this original. Avoid recording
        # stale stamps as if they described the newly imported bytes.
        unchanged = set(record["files"]) - set(copied)
        record["stamps"] = {name: stamp for name, stamp in
                            record["stamps"].items()
                            if name in unchanged}
        if record not in records:
            records.append(record)
        try:
            _write_records(manifest, records)
        except OSError as failure:
            error.add_note(f"Partial import provenance failed: {failure!r}")
        raise
    if record not in records:
        records.append(record)
    _write_records(manifest, records)



def _unique_name(source: Path, used: set[str], root: Path) -> str:
    """Keep the original name unless another source already owns it.

    Parameters
    ----------
    source: pathlib.Path
        Original local source file or directory.
    used: set[str]
        Source names already reserved in the source-origin manifest.
    root: pathlib.Path
        Managed sources directory in which a name must not collide.

    Returns
    -------
    str
        Original basename when unused, otherwise a basename incorporating a
        deterministic source-path hash.

    Raises
    ------
    ValueError
        If the hashed alternative is also occupied or reserved.

    """

    if (
        source.name not in used
        and source.name != _VERSION_DIRECTORY
        and not (root / source.name).exists()
    ):
        return source.name
    digest = sha256(str(source).encode()).hexdigest()[:8]
    name = f"{source.stem}-{digest}{source.suffix}"
    if name in used or (root / name).exists():
        raise ValueError(f"Could not choose a distinct source name: {source}")
    return name



def _eligible_file_size(source: Path, max_file_bytes: int) -> bool:
    """Check the size policy shared by source imports and synchronization.

    Parameters
    ----------
    source: pathlib.Path
        Existing regular source file.
    max_file_bytes: int
        Maximum size saved in the project profile.

    Returns
    -------
    bool
        Whether the source is nonempty and within the size limit.

    """

    return 0 < source.stat().st_size <= max_file_bytes


def _filter_source_formats(
    report: dict[str, object], *, _retain_unreadable: bool = False,
) -> dict[str, object]:
    """Exclude selected binary files that have no source extension adapter.

    Parameters
    ----------
    report: dict[str, object]
        Repository scan with the final candidate selection, including any
        explicit imports and retained versions.
    _retain_unreadable: bool, optional
        Preserve safe selected files with inaccessible content for project
        inventory and indexing. Defaults to False for strict previews.

    Returns
    -------
    dict[str, object]
        Scan report with unsupported paths marked skipped and removed from
        the selected paths and byte count. The input is not modified.

    Notes
    -----
    The scanner itself remains metadata-only. Check containment before
    reading candidate contents. Do not follow linked entries. With the
    project policy, file-local content access failures remain selected so
    they can be excluded from evidence without losing source ownership.

    """

    selected = report["selected_files"]
    if not selected:
        return report
    root = Path(report["repository"]).resolve(strict=True)
    excluded = {}
    for name in selected:
        relative = canonical_path(name)
        target = root / relative
        # Installed adapters need no content probe. In particular, do not
        # repeat PDF extraction or read ordinary code at each source view.
        if _has_source_adapter(target):
            continue
        if (not _is_regular_snapshot(root, relative)
                or not target.resolve(strict=True).is_relative_to(root)):
            raise ValueError(f"Unsafe or missing selected source: {name!r}.")
        try:
            reason = _unsupported_format_reason(target)
        except OSError as error:
            if not _retain_unreadable or not _source_access_error(error):
                raise
            continue
        if reason is not None:
            excluded[name] = reason
    if not excluded:
        return report
    rows = [
        {**row, "status": "skipped",
         "reason_code": SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT,
         "reason": excluded[row["path"]]}
        if row["path"] in excluded else row
        for row in report["entries"]
    ]
    return {
        **report,
        "entries": rows,
        "selected_files": [name for name in selected if name not in excluded],
        "selected_bytes": sum(int(row["size_bytes"]) for row in rows
                              if row["status"] == "selected"),
    }


def _selected_source_files(
    source: Path,
    project: QAProject,
    workspace: Path,
    selected_files: Sequence[str] | None,
) -> list[str]:
    """Resolve eligible source files before diagnostics or copying begin.

    Parameters
    ----------
    source: pathlib.Path
        Original local source file or directory.
    project: QAProject
        Resolved project whose profile provides extension and size-selection
        rules.
    workspace: pathlib.Path
        Resolved managed-workspace path excluded from source copies when
        applicable.
    selected_files: Sequence[str] | None
        Optional selected filenames relative to a directory or the original
        filename for a direct source file. None uses the scan selection.

    Returns
    -------
    list[str]
        Canonical selected filenames relative to the original source.

    Raises
    ------
    ValueError
        If a source file violates size rules, a directory scan is
        incomplete, a selected name is unsafe, or an explicit selection is
        empty or outside the eligible scan set.
    OSError
        If scanning fails.

    Notes
    -----
    The directory path applies scan_repository rules and excludes a nested
    workspace. Explicitly selected files bypass extension and protected-name
    selection filters but retain size, containment and format safeguards.
    Explicitly requested unsupported files are rejected before copying;
    default directory selections omit them.

    """

    profile = project.profile
    if source.is_file():
        if selected_files is not None and list(selected_files) != [
            source.name
        ]:
            raise ValueError(f"Invalid file selection: {source}")
        if not _eligible_file_size(source, profile.max_file_bytes):
            raise ValueError(
                f"File is empty or exceeds the size limit: {source}"
            )
        reason = _unsupported_format_reason(source)
        if reason is not None:
            raise ValueError(f"{reason}: {source}")
        return [canonical_path(source.name)]

    excludes: tuple[str, ...] = ()
    if workspace.is_relative_to(source):
        excludes = (workspace.relative_to(source).as_posix(),)
    report = scan_repository(
        source,
        extensions=profile.extensions,
        exclude_paths=excludes,
        max_file_bytes=profile.max_file_bytes,
    )
    if not report["complete"]:
        raise ValueError(f"Could not completely scan source folder: {source}")
    report = _filter_source_formats(report)
    selected = report["selected_files"]
    if selected_files is not None:
        unsupported = [
            row["path"] for row in report["entries"]
            if row["reason_code"] == SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT
            and row["path"] in selected_files
        ]
        if unsupported:
            raise ValueError(f"Unsupported source format: {unsupported}")
        requested = set(selected_files)
        if not requested or not requested.issubset(set(selected)):
            raise ValueError(f"Invalid file selection: {source}")
        selected = [path for path in selected if path in requested]
    if not selected:
        raise ValueError(f"No selected files in source folder: {source}")
    return [canonical_path(relative) for relative in selected]


def _copy_source(
    source: Path,
    destination: Path,
    selected_files: Sequence[str],
    *,
    kind: Literal["file", "folder"],
    replace_existing: bool = False,
    on_create: Callable[[Path], None] | None = None,
    progress: tuple[list[str], list[str]] | None = None,
) -> tuple[list[str], list[str]]:
    """Copy a validated selection while protecting existing snapshots.

    Parameters
    ----------
    source: pathlib.Path
        Original local source file or directory.
    destination: pathlib.Path
        Managed destination path for the selected source or file.
    selected_files: Sequence[str]
        Preflighted filenames relative to the original source.
    kind: {"file", "folder"}
        Explicit source kind validated before the batch begins.
    replace_existing: bool, optional
        Replace existing regular snapshot files when True. Defaults to False.
    on_create: Callable[[pathlib.Path], None] | None, optional
        Record newly created snapshot paths for first-creation rollback.
    progress: tuple[list[str], list[str]] | None, optional
        Caller-owned copied and preserved lists, recording actual successes
        even if a later file copy fails.

    Returns
    -------
    tuple[list[str], list[str]]
        Original-relative filenames copied and preserved, respectively.

    Notes
    -----
    Omitted files stay in place. Reselected copies are preserved unless the
    caller requests replacement. Filesystem failures can leave a completed
    subset whose provenance the caller must retain.

    """

    copied, preserved = progress if progress is not None else ([], [])
    if kind == "folder":
        if on_create is not None:
            on_create(destination)
        destination.mkdir(parents=True, exist_ok=True)
    for relative in selected_files:
        if _copy_file(
            source if kind == "file" else source / relative,
            destination if kind == "file" else destination / relative,
            replace_existing=replace_existing,
            on_create=on_create,
        ):
            copied.append(relative)
        else:
            preserved.append(relative)
    return copied, preserved


def _copy_file(
    source: Path,
    destination: Path,
    *,
    replace_existing: bool = False,
    on_create: Callable[[Path], None] | None = None,
) -> bool:
    """Create one snapshot, preserving an existing file by default.

    Parameters
    ----------
    source: pathlib.Path
        Original local source file or directory.
    destination: pathlib.Path
        Managed destination path for the selected source or file.
    replace_existing: bool, optional
        Explicitly allow replacement of an existing regular file. Defaults
        to False.
    on_create: Callable[[pathlib.Path], None] | None, optional
        Record a prospective new destination before writing its contents.

    Returns
    -------
    bool
        True if copied, False if an existing snapshot was preserved.

    Raises
    ------
    ValueError
        If the destination or one of its parents is a symbolic link, or an
        existing destination is not a regular file.
    OSError
        If creating directories, copying metadata/content, or replacing the
        target fails.

    Notes
    -----
    Existing regular files are not overwritten without explicit permission.
    New bytes are copied into a randomly named temporary file in the
    destination directory before atomic replacement. The temporary file is
    removed if copying or replacement fails. This is not a general defense
    against concurrent filesystem mutation by another process.

    """

    if destination.is_symlink() or destination.is_junction():
        raise ValueError(f"Do not copy through a symbolic link: {destination}")
    for parent in destination.parents:
        if parent.is_symlink() or parent.is_junction():
            raise ValueError(f"Do not copy through a symbolic link: {parent}")
    if destination.exists():
        if not destination.is_file():
            raise ValueError(
                f"Snapshot destination is not a regular file: {destination}"
            )
        if not replace_existing:
            return False
    if on_create is not None:
        on_create(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="wb",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            with source.open("rb") as original:
                shutil.copyfileobj(original, stream)
        shutil.copystat(source, temporary)
        temporary.replace(destination)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def _is_regular_snapshot(destination: Path, relative: str) -> bool:
    """Check whether a tracked imported file still exists without links.

    Parameters
    ----------
    destination: pathlib.Path
        Original source's destination file or directory in the workspace.
    relative: str
        Name of a previously imported snapshot relative to the destination.

    Returns
    -------
    bool
        True if the tracked path is a regular file reached without symlinks.

    """

    path = destination / relative
    if path.is_symlink() or path.is_junction() or not path.is_file():
        return False
    parent = path.parent
    while parent != destination:
        if parent.is_symlink() or parent.is_junction():
            return False
        parent = parent.parent
    return True


def _copy_stamp(path: Path) -> _CopyStamp:
    """Read the size and modification time of one source copy.

    Parameters
    ----------
    path: pathlib.Path
        Regular file inside the managed ``sources/`` folder.

    Returns
    -------
    _CopyStamp
        File size in bytes and modification time in nanoseconds.

    """

    status = path.stat()
    return _CopyStamp(size=status.st_size, mtime_ns=status.st_mtime_ns)


def _stamp_copies(
    record: _SourceRecord, destination: Path, copied: Sequence[str]
) -> None:
    """Keep one stamp per tracked file, renewing those just copied.

    Parameters
    ----------
    record: _SourceRecord
        Source record whose ``files`` inventory is already up to date.
    destination: pathlib.Path
        The source's copy in ``sources/``: a file for a direct-file source,
        otherwise a folder.
    copied: Sequence[str]
        Files written by this import; their stamps are renewed.

    Notes
    -----
    Preserved files keep their known stamps. An absent stamp represents an
    unknown baseline after a failed operation, so only an actual copy may
    establish it. Stamps of files no longer tracked are dropped.

    """

    stamps = record["stamps"]
    renewed: dict[str, _CopyStamp] = {}
    for relative in record["files"]:
        path = (destination if record["kind"] == "file"
                else destination / relative)
        if relative in copied:
            renewed[relative] = _copy_stamp(path)
        elif relative in stamps:
            renewed[relative] = stamps[relative]
    record["stamps"] = renewed


def _safe_relative(value: str) -> bool:
    """Apply the shared canonical path rules to an ownership field.

    Parameters
    ----------
    value: str
        Workspace-relative path from the persisted source manifest.

    Returns
    -------
    bool
        Whether the path is canonical without ambiguous or unsafe components.

    """

    try:
        canonical_path(value)
    except ValueError:
        return False
    return True


def _record_paths(
    records: Sequence[_SourceRecord], *, removed: set[str] | None = None,
) -> list[str]:
    """Collect effective managed paths, including reserved source names.

    Parameters
    ----------
    records: Sequence[_SourceRecord]
        Validated current source ownership records.
    removed: set[str] | None, optional
        Active copies explicitly scheduled for deletion. Defaults to None.

    Returns
    -------
    list[str]
        Source-relative names, active copies, and retained version paths.

    """

    paths = [_VERSION_DIRECTORY]
    for record in records:
        name = record["name"]
        paths.append(name)
        if record["kind"] == "folder":
            paths.extend(f"{name}/{relative}" for relative in record["files"]
                         if f"{name}/{relative}" not in (removed or ()))
        paths.extend(item["path"] for item in record.get("versions", []))
    return paths


def _validate_import_paths(
    root: Path,
    records: Sequence[_SourceRecord],
    paths: Sequence[str],
    *,
    reserved: set[str] | None = None,
    removed: set[str] | None = None,
) -> None:
    """Reject unsafe destinations before copying or acquiring batch state.

    Parameters
    ----------
    root: pathlib.Path
        Managed sources directory.
    records: Sequence[_SourceRecord]
        Current ownership, including copies that are temporarily absent.
    paths: Sequence[str]
        Source-relative file destinations selected for the pending batch.
    reserved: set[str] | None, optional
        Additional names allocated by this batch or preview. Defaults to None.
    removed: set[str] | None, optional
        Tracked regular copies explicitly deleted by this batch before its
        imports. Defaults to None. Untracked files cannot authorize traversal.

    Notes
    -----
    Canonical and alias checks use the same identity rules as semantic source
    manifests. Existing sibling spellings are checked without following links
    or scanning unrelated subtrees. This preflight does not reserve paths
    against concurrent filesystem changes.

    """

    for relative in paths:
        canonical_path(relative)
    removed = removed or set()
    check_aliases((*_record_paths(records, removed=removed),
                   *(reserved or ()), *paths))
    files = set(paths)
    for record in records:
        active = (record["name"] if record["kind"] == "file"
                  else f"{record['name']}/{relative}"
                  for relative in record["files"])
        files.update(path for path in active if path not in removed)
        files.update(item["path"] for item in record.get("versions", []))
    if any(parent.as_posix() in files
           for relative in files
           for parent in PurePosixPath(relative).parents):
        raise ValueError("Conflicting workspace source file destinations.")
    children: dict[Path, set[str]] = {}
    for relative in paths:
        parent = root
        for component in relative.split("/"):
            children.setdefault(parent, set()).add(component)
            parent /= component
    for parent, selected in children.items():
        if parent.is_symlink() or parent.is_junction():
            raise ValueError(f"Do not copy through a symbolic link: {parent}")
        if not parent.exists():
            continue
        if not parent.is_dir():
            if parent.relative_to(root).as_posix() in removed:
                continue
            raise ValueError(f"Snapshot parent is not a directory: {parent}")
        keys = {unicodedata.normalize("NFC", name).casefold()
                for name in selected}
        # Ignore unrelated existing aliases; inspect each directory once.
        matching = [entry.name for entry in parent.iterdir()
                    if unicodedata.normalize("NFC", entry.name).casefold()
                    in keys and entry.relative_to(root).as_posix()
                    not in removed]
        check_aliases((*selected, *matching))
    for relative in paths:
        target = root / relative
        if target.is_symlink() or target.is_junction():
            raise ValueError(f"Do not copy through a symbolic link: {target}")
        if target.exists() and not target.is_file():
            raise ValueError(
                f"Snapshot destination is not a regular file: {target}"
            )


def _source_records(
    root: Path, *, allow_mirror: bool = False,
) -> list[_SourceRecord]:
    """Validate ownership before an operation observes or changes sources.

    Parameters
    ----------
    root: pathlib.Path
        Current canonical workspace root.
    allow_mirror: bool, optional
        Permit valid mirror ownership for selection, inspection, or explicit
        local removal. Defaults to False for cumulative import operations.

    Returns
    -------
    list[_SourceRecord]
        Validated cumulative imports, or an empty list for a manual project
        or an allowed mirror. No ownership is inferred from local files.

    Raises
    ------
    ValueError
        If metadata is malformed, unsafe, conflicting, or an import operation
        is requested for a mirror.
    OSError
        If recorded ownership cannot be read.

    """

    kind = source_ownership(root)
    if kind == "mirror":
        read_mirror_manifest(root)
        if not allow_mirror:
            raise ValueError(
                "Cumulative imports cannot modify a mirror workspace; "
                "use synchronize_project_workspace for mirror updates."
            )
        return []
    return _read_records(root / "sources.json")


def _unique_source_fields(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    """Reject duplicate fields before interpreting source ownership JSON.

    Parameters
    ----------
    pairs: list[tuple[str, object]]
        JSON object fields in their original order.

    Returns
    -------
    dict[str, object]
        Object containing every distinct field.

    Raises
    ------
    ValueError
        If an object repeats a field with an ambiguous recorded value.

    """

    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate workspace source fields.")
    return result


def _read_records(path: Path) -> list[_SourceRecord]:
    """Validate persisted source ownership before using destination names.

    Parameters
    ----------
    path: pathlib.Path
        Source-origin JSON manifest path.

    Returns
    -------
    list[_SourceRecord]
        Validated ownership and inventory records, or an empty list if missing.

    Raises
    ------
    ValueError
        If the manifest format, fields, inventory, or ownership is invalid.
    OSError
        If the file cannot be read.

    Notes
    -----
    Each record requires its original, destination name, kind, file inventory,
    and stamp mapping. Inventories may be empty and stamps may be partial,
    but fields are never inferred from the current filesystem. Optional
    retained versions remain valid without an active source copy.

    """

    if not path.is_file():
        return []
    payload = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_source_fields,
    )
    if (not isinstance(payload, dict)
            or type(payload.get("version")) is not int
            or payload["version"] != SOURCE_MANIFEST_VERSION):
        raise ValueError("Invalid workspace source list format version.")
    records = payload.get("sources")
    if set(payload) != {"version", "sources"} or not isinstance(records, list):
        raise ValueError("Invalid workspace source list.")
    seen_names: set[str] = set()
    seen_originals: set[str] = set()
    seen_versions: set[str] = set()
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("Invalid workspace source entry.")
        if not set(item) <= {
            "original", "name", "kind", "files", "stamps", "versions"
        }:
            raise ValueError("Invalid workspace source entry fields.")
        original, name = item.get("original"), item.get("name")
        if not isinstance(original, str) or not isinstance(name, str):
            raise ValueError("Invalid workspace source entry.")
        if (
            not _safe_relative(name)
            or len(PurePosixPath(name).parts) != 1
            or name == _VERSION_DIRECTORY
        ):
            raise ValueError("Invalid workspace source name.")
        if not original.strip() or "\0" in original:
            raise ValueError("Invalid workspace source entry.")
        if original in seen_originals or name in seen_names:
            raise ValueError("Duplicate or conflicting workspace sources.")
        kind = item.get("kind")
        if kind not in ("file", "folder"):
            raise ValueError("Invalid workspace source kind.")
        seen_originals.add(original)
        seen_names.add(name)
        files = item.get("files")
        if not isinstance(files, list):
            raise ValueError("Invalid workspace source files inventory.")
        seen_files: set[str] = set()
        for relative in files:
            if (
                not isinstance(relative, str)
                or not _safe_relative(relative)
                or relative in seen_files
                or (kind == "file" and relative != Path(original).name)
            ):
                raise ValueError("Invalid workspace source files inventory.")
            seen_files.add(relative)
        if any(
            parent.as_posix() in seen_files
            for relative in seen_files
            for parent in PurePosixPath(relative).parents
        ):
            raise ValueError("Conflicting workspace source files inventory.")
        stamps = item.get("stamps")
        if not isinstance(stamps, dict) or not set(stamps) <= seen_files:
            raise ValueError("Invalid workspace source copy stamps.")
        for stamp in stamps.values():
            if (
                not isinstance(stamp, dict)
                or set(stamp) != {"size", "mtime_ns"}
                or not all(
                    type(value) is int and value >= 0
                    for value in stamp.values()
                )
            ):
                raise ValueError("Invalid workspace source copy stamps.")
        versions = item.get("versions", [])
        if not isinstance(versions, list):
            raise ValueError("Invalid workspace source versions.")
        for version in versions:
            if not isinstance(version, dict) or set(version) != {
                "file", "path", "sha256"
            }:
                raise ValueError("Invalid workspace source versions.")
            relative, stored, digest = (
                version["file"], version["path"], version["sha256"]
            )
            if (
                not isinstance(relative, str)
                or not _safe_relative(relative)
                or (kind == "file" and relative != Path(original).name)
            ):
                raise ValueError("Invalid workspace source version file.")
            prefix = f"{_VERSION_DIRECTORY}/{name}/"
            if (
                not isinstance(stored, str)
                or not _safe_relative(stored)
                or not stored.startswith(prefix)
                or stored in seen_versions
            ):
                raise ValueError("Invalid workspace source version path.")
            if (
                not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            ):
                raise ValueError("Invalid workspace source version digest.")
            seen_versions.add(stored)
    if any(
        parent.as_posix() in seen_versions
        for stored in seen_versions
        for parent in PurePosixPath(stored).parents
    ):
        raise ValueError("Conflicting workspace source version paths.")
    paths = _record_paths(records)
    if not all(_safe_relative(relative) for relative in paths):
        raise ValueError("Invalid effective workspace source path.")
    check_aliases(paths)
    return cast("list[_SourceRecord]", records)


def _write_records(path: Path, records: list[_SourceRecord]) -> None:
    """Save ownership after each successful source copy.

    Parameters
    ----------
    path: pathlib.Path
        Source-origin JSON manifest path.
    records: list[_SourceRecord]
        Complete current source ownership records, including required file
        and stamp containers and optional retained versions.

    Notes
    -----
    Uses a newly created temporary file in the same directory and replaces
    the manifest after writing it completely. Temporary files are cleaned up
    on errors. There is no multi-writer coordination.

    """

    stream = NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(
                json.dumps({"version": SOURCE_MANIFEST_VERSION,
                            "sources": records}, indent=2)
                + "\n"
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def remove_workspace_sources(
    project: QAProject, paths: Sequence[str], *,
    trace: TraceSink | None = None,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> list[str]:
    """Delete managed source snapshots, never the original source files.

    Parameters
    ----------
    project: QAProject
        Opened project backed by the managed ``sources/`` directory.
    paths: Sequence[str]
        Workspace-relative files or folders strictly beneath ``sources/``.

    trace: TraceSink | None, optional
        Caller-owned semantic reconciliation trace sink. Defaults to None.
    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Returns
    -------
    list[str]
        Workspace-relative paths removed, in the requested order.

    Raises
    ------
    ValueError
        If the project references external sources, an input path is unsafe,
        or a requested snapshot does not exist.

    Notes
    -----
    All paths are checked for portable names, links, junctions and physical
    containment before deletion. Source-origin records are updated
    after deletion, including when an I/O error interrupts a batch. Index
    refresh is intentionally left to the caller.

    """

    if not isinstance(project, QAProject):
        raise TypeError("Expected an opened QAProject.")
    current = _read_project(project.root, require_registered_type=False)
    if current.source != project.source:
        raise ValueError("Project source changed; reopen before removal.")
    project = current
    root = _managed_root(project)
    managed = root / PROJECT_SOURCES_DIRECTORY
    if not isinstance(paths, (list, tuple)) or not paths:
        raise ValueError("Choose source files or folders to delete.")

    targets: list[Path] = []
    identities: list[PurePosixPath] = []
    for value in paths:
        if not isinstance(value, str) or not value:
            raise ValueError("Choose a workspace-relative source path.")
        relative = PurePosixPath(value)
        if (
            not relative_posix_path(value, portable=True)
            or len(relative.parts) < 2
            or relative.parts[0] != PROJECT_SOURCES_DIRECTORY
        ):
            raise ValueError(
                f"Only items inside sources/ can be removed: {value}"
            )
        target = workspace_child_path(root, value)
        if not target.exists():
            raise ValueError(f"Source not found: {value}")
        resolved = target.resolve(strict=True)
        if resolved == managed or not resolved.is_relative_to(managed):
            raise ValueError(f"Source path escaped its root: {value}")
        identity = portable_path_identity(resolved)
        if identity == portable_path_identity(managed / _VERSION_DIRECTORY):
            raise ValueError("Remove retained versions individually.")
        targets.append(target)
        identities.append(identity)
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate source paths.")
    for index, target in enumerate(identities):
        if any(
            target.is_relative_to(other)
            for j, other in enumerate(identities) if index != j
        ):
            raise ValueError("Cannot remove a folder and its child together.")

    manifest = root / "sources.json"
    records = _source_records(root, allow_mirror=True)
    with _reconcile_source_operation(project, trace, on_organization):
        with _finish_source_batch(
            lambda: _prune_removed_records(manifest, managed, records)
        ):
            for target in targets:
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
    return [target.relative_to(root).as_posix() for target in targets]


@contextmanager
def _finish_source_batch(finalize: Callable[[], None]) -> Iterator[None]:
    """Persist completed provenance without masking a physical failure.

    Parameters
    ----------
    finalize: Callable[[], None]
        Persist the actual completed portion of the source batch.

    Yields
    ------
    None
        Physical operations that may fail after some successes.

    """
    try:
        yield
    except BaseException as error:
        try:
            finalize()
        except BaseException as failure:
            error.add_note(f"Source provenance update failed: {failure!r}")
        raise
    else:
        finalize()


def _prune_removed_records(
    manifest: Path, managed: Path, records: list[_SourceRecord],
) -> None:
    """Retain ownership records for snapshots that actually remain.

    Parameters
    ----------
    manifest: pathlib.Path
        Managed import provenance path.
    managed: pathlib.Path
        Managed source directory after deletion.
    records: list[_SourceRecord]
        Prior import inventory, pruned according to remaining copies.

    """
    if manifest.exists():
        retained: list[_SourceRecord] = []
        for record in records:
            destination = managed / record["name"]
            if destination.is_symlink() or destination.is_junction():
                record["files"] = []
            elif record["kind"] == "file" and destination.is_file():
                record["files"] = [
                    Path(record["original"]).name
                    if Path(record["original"]).name in
                    record["files"] else ""
                ]
                record["files"] = [
                    value for value in record["files"] if value
                ]
            elif record["kind"] == "folder" and destination.is_dir():
                record["files"] = [
                    item for item in record["files"]
                    if _is_regular_snapshot(destination, item)
                ]
            else:
                record["files"] = []
            if "versions" in record:
                record["versions"] = [
                    version for version in record["versions"]
                    if _is_regular_snapshot(managed, version["path"])
                ]
            if not record["files"] and not record.get("versions"):
                continue
            record["stamps"] = {
                relative: stamp
                for relative, stamp in record["stamps"].items()
                if relative in record["files"]
            }
            retained.append(record)
        _write_records(manifest, retained)


def find_source_changes(project: QAProject) -> SourceChanges:
    """Find added originals and differences from imported source copies.

    Parameters
    ----------
    project: QAProject
        Opened project with managed ``sources/`` snapshots.

    Returns
    -------
    SourceChanges
        Sorted workspace-relative paths categorized as ``added``,
        ``changed``, ``deleted``, or ``edited``.

    Notes
    -----
    Original directories are scanned recursively using the project profile.
    Empty and excluded directories contribute no new files. Missing
    previously tracked originals, including renamed paths, are deletions;
    their new locations are not inferred. A matching size and modification
    time is treated as unchanged without hashing. Detection never writes.

    """

    root = _managed_root(project)
    changes = _empty_changes()
    records = _source_records(root, allow_mirror=True)
    for _record, group, _source, copy, _relative in _differences(
        project, root, records
    ):
        changes[group].append(copy.relative_to(root).as_posix())
    for paths in changes.values():
        paths.sort()
    return changes


def list_source_versions(project: QAProject) -> list[SourceVersion]:
    """List retained source versions with their distinct retrieval paths.

    Parameters
    ----------
    project: QAProject
        Project whose retained copies are being inspected.

    Returns
    -------
    list[SourceVersion]
        Existing regular versions with workspace-relative source, version,
        and saved content digest. Missing or linked files are omitted.

    Notes
    -----
    Version files are separately selectable for retrieval indexing; the
    repository scanner's extension, size, and extraction constraints still
    determine whether a particular version is searchable.

    """

    root = _managed_root(project)
    versions: list[SourceVersion] = []
    managed = root / PROJECT_SOURCES_DIRECTORY
    for record in _source_records(root, allow_mirror=True):
        copy = f"{PROJECT_SOURCES_DIRECTORY}/{record['name']}"
        for item in record.get("versions", []):
            if not _is_regular_snapshot(managed, item["path"]):
                continue
            versions.append(SourceVersion(
                source=copy if record["kind"] == "file"
                else f"{copy}/{item['file']}",
                version=f"{PROJECT_SOURCES_DIRECTORY}/{item['path']}",
                sha256=item["sha256"],
            ))
    return sorted(versions, key=lambda item: item["version"])


def sync_project_sources(
    project: QAProject,
    *,
    decisions: Mapping[str, SourceAction] | None = None,
    trace: TraceSink | None = None,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> SourceChanges:
    """Synchronize selected files and optionally retain indexed versions.

    Parameters
    ----------
    project: QAProject
        Opened project with managed ``sources/`` snapshots.
    decisions: Mapping[str, SourceAction] | None, optional
        Actions keyed by workspace-relative paths from
        ``find_source_changes``. ``import`` accepts new originals;
        ``replace`` updates existing copies; ``keep`` leaves a changed copy
        alone or detaches a deleted original; ``keep_both`` saves the
        previous copy as a separately indexed version before replacement;
        ``delete`` removes a missing original's copy. Unlisted paths are
        untouched. None replaces tracked changes and deletes missing
        copies, while preserving edited and detached copies.
    trace: TraceSink | None, optional
        Caller-owned project diagnostic sink. Defaults to None.

    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Returns
    -------
    SourceChanges
        Paths imported, replaced, or removed, plus unchanged edited copies.
        Retained version paths can be read with ``list_source_versions``.

    Raises
    ------
    ValueError
        If a decision is invalid, refers to a no-longer-pending file, or
        would overwrite a user-owned snapshot without explicit permission.
    OSError
        If reading, copying, or saving the source inventory fails.

    Notes
    -----
    Rechecks pending changes before acting and validates all requested
    decisions before writing. Edits to a workspace copy are never discarded
    by the default policy. A restored original with a detached copy needs
    an explicit replacement or ``keep_both`` choice. The latter requires
    an existing original and archives the old copy under
    ``sources/.kilin_versions``. The archive
    is tracked and exposed for indexing as an independent file, not as an
    untracked backup. Identical bytes trigger a metadata-only update rather
    than an unnecessary duplicate. Updated files obey the saved file-size
    limit, as do new imports and retrieval indexing.
    Index refresh remains the caller's responsibility and should happen
    once after the full batch. Multi-file updates are not transactional.

    """

    if not isinstance(project, QAProject):
        raise TypeError("Expected an opened QAProject.")
    current = _read_project(project.root, require_registered_type=False)
    if current.source != project.source:
        raise ValueError("Project source changed; reopen before sync.")
    project = current
    root = _managed_root(project)
    done = _empty_changes()
    manifest = root / "sources.json"
    records = _source_records(root)
    pending = _differences(project, root, records)
    changes_by_path = {
        copy.relative_to(root).as_posix(): (
            record, group, source, copy, relative
        )
        for record, group, source, copy, relative in pending
    }
    if decisions is not None:
        if not isinstance(decisions, Mapping):
            raise ValueError("Source decisions must map paths to actions.")
        for path, action in decisions.items():
            if not isinstance(path, str) or path not in changes_by_path:
                raise ValueError(
                    f"Source is not pending synchronization: {path}"
                )
            group = changes_by_path[path][1]
            allowed = {
                "added": ("import", "keep"),
                "changed": ("replace", "keep", "keep_both"),
                "deleted": ("delete", "keep"),
                "edited": ("replace", "keep", "keep_both", "delete"),
            }[group]
            if not isinstance(action, str) or action not in allowed:
                raise ValueError(
                    f"Invalid action for {group} source: {action}"
                )
            source = changes_by_path[path][2]
            if group == "edited" and action in ("replace", "keep_both"):
                if not _regular_original(source):
                    raise ValueError(
                        f"Cannot replace a copy of a deleted source: {path}"
                    )
            if group == "edited" and action == "delete":
                if _regular_original(source):
                    raise ValueError(
                        f"Cannot delete a copy of an existing source: {path}"
                    )
            if action == "import" and (
                changes_by_path[path][3].exists()
                or changes_by_path[path][3].is_symlink()
            ):
                raise ValueError(
                    f"New source conflicts with a workspace copy: {path}"
                )
    paths = []
    archives: dict[str, _StoredVersion] = {}
    removed: set[str] = set()
    for record, group, source, copy, relative in pending:
        path = copy.relative_to(root).as_posix()
        action = (
            decisions.get(path, "keep") if decisions is not None else
            {
                "added": "keep", "changed": (
                    "replace" if relative in record["files"] else "keep"
                ),
                "deleted": "delete", "edited": "keep",
            }[group]
        )
        if action == "delete":
            removed.add(copy.relative_to(project.source).as_posix())
        if action in ("import", "replace", "keep_both") and (
            _regular_original(source)
            and not _eligible_file_size(
                source, project.profile.max_file_bytes
            )
        ):
            raise ValueError(
                f"Source is empty or exceeds the file-size limit: {source}"
            )
        if action in ("import", "replace", "keep_both"):
            if _regular_original(source):
                reason = _unsupported_format_reason(source)
                if reason is not None:
                    raise ValueError(f"{reason}: {source}")
            canonical_path(relative)
            paths.append(copy.relative_to(project.source).as_posix())
            if action == "keep_both" and not _same_contents(source, copy):
                version = _plan_source_version(root, record, relative, copy)
                archives[path] = version
                paths.append(version["path"])
    _validate_import_paths(project.source, records, paths, removed=removed)
    active_trace = trace if trace is not None else NullTraceLogger()
    batch_id = active_trace.new_id("source_sync")
    active_trace.emit(
        "workspace.sync.started", component="workspace", status="started",
        data={"batch_id": batch_id, "decisions": decisions},
    )
    with _reconcile_source_operation(project, active_trace, on_organization):
        modified = False
        def persist() -> None:
            """Save the completed portion of this synchronization."""
            if modified:
                _write_records(manifest, records)

        with _finish_source_batch(persist):
            for record, group, source, copy, relative in pending:
                path = copy.relative_to(root).as_posix()
                action = (
                    decisions.get(path, "keep") if decisions is not None else
                    {
                        "added": "keep", "changed": (
                            "replace" if relative in record["files"]
                            else "keep"
                        ),
                        "deleted": "delete", "edited": "keep",
                    }[group]
                )
                if action == "keep":
                    if decisions is not None and group == "deleted":
                        _untrack_file(record, relative)
                        modified = True
                        active_trace.emit(
                            "workspace.sync.detached", component="workspace",
                            data={"batch_id": batch_id, "path": path},
                        )
                    elif group == "edited" and (
                        decisions is None or path in decisions
                    ):
                        done["edited"].append(path)
                    continue
                if action == "import":
                    if (
                        not _regular_original(source)
                        or _linked_source_parent(
                            Path(record["original"]), source
                        )
                    ):
                        raise ValueError(
                            "The newly selected file is no longer safe: "
                            f"{source}"
                        )
                    size = source.stat().st_size
                    if not 0 < size <= project.profile.max_file_bytes:
                        raise ValueError(
                            f"New file is empty or exceeds the limit: {source}"
                        )
                    if copy.exists() or copy.is_symlink():
                        raise ValueError(
                            "New source conflicts with a workspace copy: "
                            f"{path}"
                        )
                    _copy_file(source, copy)
                    modified = True
                    record["files"] = sorted(
                        set(record["files"]) | {relative}
                    )
                    stamps = record["stamps"]
                    stamps.pop(relative, None)
                    stamps[relative] = _copy_stamp(copy)
                    done["added"].append(path)
                elif action in ("replace", "keep_both"):
                    if (
                        not _regular_original(source)
                        or _linked_source_parent(
                            Path(record["original"]), source
                        )
                    ):
                        raise FileNotFoundError(
                            "Source disappeared during synchronization: "
                            f"{source}"
                        )
                    identical = _same_contents(source, copy)
                    if action == "keep_both" and not identical:
                        if path not in archives:
                            raise ValueError(
                                "The snapshot changed during synchronization: "
                                f"{path}"
                            )
                        retained = _archive_source_version(
                            root, archives[path], copy
                        )
                        record.setdefault("versions", []).append(retained)
                        modified = True
                    if identical:
                        shutil.copystat(source, copy)
                    else:
                        _copy_file(source, copy, replace_existing=True)
                    modified = True
                    record["files"] = sorted(
                        set(record["files"]) | {relative}
                    )
                    stamps = record["stamps"]
                    stamps.pop(relative, None)
                    stamps[relative] = _copy_stamp(copy)
                    done["changed"].append(path)
                elif action == "delete":
                    if _regular_original(source) or source.is_symlink():
                        raise ValueError(
                            f"The original source is available again: {source}"
                        )
                    copy.unlink()
                    modified = True
                    _untrack_file(record, relative)
                    folder = root / PROJECT_SOURCES_DIRECTORY / record["name"]
                    parent = copy.parent
                    while (
                        parent != folder and parent.is_relative_to(folder)
                        and not any(parent.iterdir())
                    ):
                        parent.rmdir()
                        parent = parent.parent
                    done["deleted"].append(path)
                active_trace.emit(
                    "workspace.sync.file", component="workspace",
                    data={
                        "batch_id": batch_id, "action": action,
                        "path": path, "source": str(source),
                        "original": record["original"],
                        "relative": relative, "kind": record["kind"],
                    },
                )
    for paths in done.values():
        paths.sort()
    active_trace.emit(
        "workspace.sync.completed", component="workspace",
        data={"batch_id": batch_id, "changes": done},
    )
    return done


def _empty_changes() -> SourceChanges:
    """Create distinct mutable lists for source change categories.

    Returns
    -------
    SourceChanges
        Empty grouped source changes.

    """

    return SourceChanges(added=[], changed=[], deleted=[], edited=[])


def _untrack_file(record: _SourceRecord, relative: str) -> None:
    """Detach one file from an original without removing its copy.

    Parameters
    ----------
    record: _SourceRecord
        Mutable persisted source inventory.
    relative: str
        Previously tracked filename relative to the original.

    """

    record["files"] = [
        item for item in record["files"] if item != relative
    ]
    record["stamps"].pop(relative, None)


def _regular_original(source: Path) -> bool:
    """Check for an existing regular original without following a link.

    Parameters
    ----------
    source: pathlib.Path
        Original source file to examine.

    Returns
    -------
    bool
        Whether the source path itself is an ordinary regular file.

    """

    try:
        return stat.S_ISREG(source.lstat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _plan_source_version(
    root: Path, record: _SourceRecord, relative: str, copy: Path
) -> _StoredVersion:
    """Plan one historical snapshot without creating version storage.

    Parameters
    ----------
    root: pathlib.Path
        Managed project root.
    record: _SourceRecord
        Original source record owning the version.
    relative: str
        Filename relative to the original directory.
    copy: pathlib.Path
        Existing workspace snapshot to preserve.

    Returns
    -------
    _StoredVersion
        Prospective source-relative version path and current content digest.

    Notes
    -----
    A content digest distinguishes versions with identical names. A
    sequence number also permits later restorations of earlier contents.
    Each archive is an independent file under a reserved namespace, not
    a replacement for the current file.

    """

    identity = _hash_file(copy)
    original = PurePosixPath(relative)
    count = sum(
        item["file"] == relative for item in record.get("versions", [])
    )
    occupied = {item["path"] for item in record.get("versions", [])}
    while True:
        count += 1
        name = (
            f"{original.stem}__v{count:04d}__{identity[:12]}"
            f"{original.suffix}"
        )
        archived = (
            PurePosixPath(_VERSION_DIRECTORY) / record["name"] /
            original.parent / name
        ).as_posix()
        destination = root / PROJECT_SOURCES_DIRECTORY / archived
        if (archived not in occupied and not destination.exists()
                and not destination.is_symlink()):
            break
    return _StoredVersion(file=relative, path=archived, sha256=identity)


def _archive_source_version(
    root: Path, version: _StoredVersion, copy: Path
) -> _StoredVersion:
    """Create a preflighted historical snapshot and verify its bytes.

    Parameters
    ----------
    root: pathlib.Path
        Managed project root.
    version: _StoredVersion
        Validated destination and content digest captured during preflight.
    copy: pathlib.Path
        Existing workspace snapshot to preserve.

    Returns
    -------
    _StoredVersion
        Verified independent version for the source ownership record.

    Raises
    ------
    OSError
        If copying fails or the snapshot changed after planning its version.

    """

    destination = root / PROJECT_SOURCES_DIRECTORY / version["path"]
    if not _copy_file(copy, destination):
        raise FileExistsError(
            f"Version destination became occupied: {destination}"
        )
    if _hash_file(destination) != version["sha256"]:
        destination.unlink()
        raise OSError("The snapshot changed while creating its version.")
    return version


def _hash_file(path: Path) -> str:
    """Hash a potentially large source copy using bounded reads.

    Parameters
    ----------
    path: pathlib.Path
        Existing file whose content is fingerprinted.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest of the file bytes.

    """

    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _same_contents(source: Path, copy: Path) -> bool:
    """Compare file contents only after source metadata has changed.

    Parameters
    ----------
    source: pathlib.Path
        Original file that differs from its imported metadata stamp.
    copy: pathlib.Path
        Unedited workspace copy of that original.

    Returns
    -------
    bool
        True if the files have identical content, regardless of timestamps.

    Notes
    -----
    Different sizes avoid hashing. Equal-sized files are hashed in bounded
    blocks to avoid loading their contents into memory. This comparison is
    not performed when a file's size and modification time still match the
    saved stamp.

    """

    if source.stat().st_size != copy.stat().st_size:
        return False
    return _hash_file(source) == _hash_file(copy)


def _managed_root(project: QAProject) -> Path:
    """Return the project root after validating its canonical source tree.

    Parameters
    ----------
    project: QAProject
        Opened project, including a provisional project during creation.

    Returns
    -------
    pathlib.Path
        Resolved project root with an ordinary real ``sources`` directory.

    Raises
    ------
    TypeError
        If the input is not a project.
    ValueError
        If sources are noncanonical or linked.
    OSError
        If the project or sources directory is absent or not a directory.

    """

    if not isinstance(project, QAProject):
        raise TypeError("Expected an opened QAProject.")
    root = project.root.resolve(strict=True)
    validate_project_sources(root, project.source)
    return root


def _linked_source_parent(original: Path, source: Path) -> bool:
    """Check whether a tracked source passes through a linked subfolder.

    Parameters
    ----------
    original: pathlib.Path
        Root of the imported source, or the directly imported file.
    source: pathlib.Path
        Tracked original file beneath that root.

    Returns
    -------
    bool
        True if a parent of the tracked file, below the source root, is a
        symbolic link or junction. The direct-file case has no such parents.

    """

    parent = source.parent
    while source != original and parent != original:
        if parent.is_symlink() or parent.is_junction():
            return True
        parent = parent.parent
    return False


def _differences(
    project: QAProject, root: Path, records: list[_SourceRecord]
) -> list[
    tuple[
        _SourceRecord,
        Literal["added", "changed", "deleted", "edited"],
        Path,
        Path,
        str,
    ]
]:
    """Compare tracked files and discover eligible new originals recursively.

    Parameters
    ----------
    project: QAProject
        Project whose saved profile determines new-file eligibility.
    root: pathlib.Path
        Resolved root containing the managed ``sources/`` directory.
    records: list[_SourceRecord]
        Validated source ownership records.

    Returns
    -------
    list[tuple]
        Source record, change category, original, copy, and relative name.

    Notes
    -----
    Previously imported files are compared by metadata, while new paths
    are discovered with the same recursive selection rules used at import.
    An inaccessible original aborts scanning rather than suggesting a bulk
    deletion; symlink paths are never followed. When a detached copy has
    a restored eligible original, the pair is reported as changed so a
    caller can explicitly reconcile it without an import collision.

    """

    found = []
    managed = root / PROJECT_SOURCES_DIRECTORY
    for record in records:
        original = Path(record["original"])
        destination = managed / record["name"]
        if (
            original.is_symlink() or original.is_junction()
            or destination.is_symlink() or destination.is_junction()
        ):
            continue
        kind = record["kind"]
        if kind == "file":
            pairs = [
                (original, destination, original.name)
                for relative in record["files"]
                if relative == original.name and destination.is_file()
            ]
        elif destination.is_dir():
            pairs = [
                (original / relative, destination / relative, relative)
                for relative in record["files"]
                if _is_regular_snapshot(destination, relative)
            ]
        else:
            pairs = []
        for source, copy, relative in pairs:
            stamp = record["stamps"].get(relative)
            if stamp is None or _linked_source_parent(original, source):
                continue
            try:
                status = source.lstat()
            except (FileNotFoundError, NotADirectoryError):
                group = "deleted"
            else:
                if stat.S_ISLNK(status.st_mode):
                    continue
                if not stat.S_ISREG(status.st_mode):
                    group = "deleted"
                elif (
                    status.st_size == stamp["size"]
                    and status.st_mtime_ns == stamp["mtime_ns"]
                ):
                    continue
                else:
                    group = "changed"
            if _copy_stamp(copy) != stamp:
                group = "edited"
            found.append((record, group, source, copy, relative))

        # Discovery is deliberately independent of archive storage and does
        # not turn inaccessible source folders into an empty selection.
        if kind == "file":
            if (
                not record["files"] and _regular_original(original)
                and _eligible_file_size(
                    original, project.profile.max_file_bytes
                )
                and _unsupported_format_reason(original) is None
            ):
                group = (
                    "changed" if _is_regular_snapshot(
                        managed, record["name"]
                    ) else "added"
                )
                found.append((
                    record, group, original, destination, original.name
                ))
        elif original.is_dir() and not (
            original.is_symlink() or original.is_junction()
        ):
            excluded = (
                (root.relative_to(original).as_posix(),)
                if root.is_relative_to(original) else ()
            )
            report = scan_repository(
                original,
                extensions=project.profile.extensions,
                max_file_bytes=project.profile.max_file_bytes,
                exclude_paths=excluded,
            )
            if not report["complete"]:
                raise OSError(
                    f"Could not completely scan source folder: {original}"
                )
            report = _filter_source_formats(report)
            tracked = set(record["files"])
            for relative in report["selected_files"]:
                if relative not in tracked:
                    group = (
                        "changed" if _is_regular_snapshot(
                            destination, relative
                        ) else "added"
                    )
                    found.append((
                        record, group, original / relative,
                        destination / relative, relative
                    ))
    return found


def include_explicit_imports(
    project: QAProject, report: dict[str, object]
) -> dict[str, object]:
    """Keep directly imported source files eligible for indexing.

    Parameters
    ----------
    project: QAProject
        Opened project whose managed source manifest records explicit imports.
    report: dict[str, object]
        Ordinary conservative repository scan of the project's source root.

    Returns
    -------
    dict[str, object]
        Scan report that additionally selects safe, explicitly imported files
        irrespective of their filename suffix or protected-name pattern.

    Raises
    ------
    ValueError
        If the source manifest, the scan entries, or the scan's
        selected_files (a list of relative path strings, as produced by
        scan_repository) are malformed or missing. The scan is checked
        only for a project with managed sources (``sources.json``); for
        any other project the report is returned as before.
    OSError
        If an existing source manifest or snapshot cannot be read.

    Notes
    -----
    Direct-file imports and recorded retained versions are selected outside
    normal extension and protected-name rules. Folder imports retain the
    ordinary scanner policy. Unrecorded files in the reserved version folder
    are never selected. File-size and symlink restrictions still apply, and
    files without an adapter must contain plain UTF-8 text. Unsupported
    snapshots remain on disk and in ownership records, but are marked
    skipped. Inaccessible content remains selected for index diagnostics.

    """

    root = _managed_root(project)
    managed = root / PROJECT_SOURCES_DIRECTORY
    records = _source_records(root, allow_mirror=True)
    if not (root / "sources.json").exists():
        return _filter_source_formats(report, _retain_unreadable=True)
    rows = report.get("entries")
    if not isinstance(rows, list):
        raise ValueError("Invalid project source scan report.")
    indexed: dict[str, dict[str, object]] = {}
    for item in rows:
        if not isinstance(item, dict):
            raise ValueError("Invalid project source scan entry.")
        relative = item.get("path")
        if isinstance(relative, str) and not relative.startswith(
            f"{_VERSION_DIRECTORY}/"
        ):
            indexed[relative] = dict(item)
    names = report.get("selected_files")
    if not isinstance(names, list) or not all(
        isinstance(name, str) for name in names
    ):
        raise ValueError("Invalid project source scan selection.")
    selected = {
        name for name in names
        if not name.startswith(f"{_VERSION_DIRECTORY}/")
    }
    for record in records:
        name = record["name"]
        snapshot = managed / name
        if (
            record["kind"] == "file"
            and not snapshot.is_symlink() and snapshot.is_file()
        ):
            size = snapshot.stat().st_size
            if 0 < size <= project.profile.max_file_bytes:
                indexed[name] = {
                    "path": name,
                    "kind": "file",
                    "size_bytes": size,
                    "status": "selected",
                    "reason": "explicitly imported file",
                }
                selected.add(name)
        # Only recorded historical snapshots are added. The reserved
        # version directory is excluded from ordinary recursive scanning.
        for version in record.get("versions", []):
            path = version["path"]
            if not _is_regular_snapshot(managed, path):
                continue
            size = (managed / path).stat().st_size
            if not 0 < size <= project.profile.max_file_bytes:
                continue
            indexed[path] = {
                "path": path,
                "kind": "file",
                "size_bytes": size,
                "status": "selected",
                "reason": "retained source version",
            }
            selected.add(path)
    rows = [indexed[name] for name in sorted(indexed)]
    return _filter_source_formats({
        **report,
        "entries": rows,
        "selected_files": sorted(selected),
        "selected_bytes": sum(
            int(row["size_bytes"]) for row in rows
            if row["status"] == "selected"
        ),
    }, _retain_unreadable=True)
