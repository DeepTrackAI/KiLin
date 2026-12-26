"""Stage and activate validated user plugin changes without hot reloading.

Installed packages retain their original paths. A complete staged operation
is published by an atomic directory rename under the lifecycle gate. Only a
runtime starting with no live leases may apply pending operations. Moving the
old entry to a private backup before publishing the replacement allows
recovery after interruption, without exposing incomplete packages.

Key Features
------------
- Explicit trusted installation and updating of Python source packages.
- Structural installation of declarative project types in any order.
- Deferred, recoverable activation and nonexecuting inventory inspection.

Module Structure
----------------
- ``InstalledPlugin`` and ``PendingPluginChange`` describe on-disk state.
- ``install_tool``, ``update_tool``, ``uninstall_tool`` manage tools.
- The corresponding project-type operations manage JSON definitions.
- ``list_installed_plugins``, ``pending_changes`` and ``cancel_pending_change``
  inspect or cancel operations without initializing the runtime catalog.

Examples
--------
>>> from kilin import plugins
>>> callable(plugins.install_tool)
True

"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from typing import Final
from uuid import uuid4

from kilin._json import unique_keys
from kilin._paths import is_linked
from kilin.atomic_writes import atomic_write_text
from kilin.plugins._discovery import (
    _check_package, _package_digest,
)
from kilin.plugins._lifecycle import (
    PluginManagementError, _directory, _gate, _try_lock,
)
from kilin.plugins._paths import plugin_directory
from kilin.plugins._versioning import _is_semver

__all__ = [
    "InstalledPlugin", "PendingPluginChange", "PluginManagementError",
    "install_tool", "update_tool", "uninstall_tool", "install_project_type",
    "update_project_type", "uninstall_project_type", "list_installed_plugins",
    "pending_changes", "cancel_pending_change",
]

# The private journal is independent of the application and plugin API.
PENDING_OPERATION_FORMAT_VERSION: Final[int] = 1

_FOLDERS = {"tool": "tools", "project_type": "project_types"}
_ACTIONS = ("install", "update", "remove")


@dataclass(frozen=True, slots=True)
class InstalledPlugin:
    """Identify a user-owned entry without importing or validating it.

    Attributes
    ----------
    kind: str
        ``tool`` or ``project_type``.
    name: str
        Package directory name or JSON filename stem.
    path: pathlib.Path
        Actual entry under the user plugin directory.

    """

    kind: str
    name: str
    path: Path


@dataclass(frozen=True, slots=True)
class PendingPluginChange:
    """Describe a complete queued operation, including activation errors.

    Attributes
    ----------
    kind: str
        ``tool`` or ``project_type``.
    name: str
        Plugin identifier.
    action: str
        ``install``, ``update`` or ``remove``.
    sha256: str | None
        Validated replacement content digest; None for removal.
    api_version: int | None
        Validated tool API generation, if applicable.
    error: str | None
        Most recent recoverable activation failure, if any.
    version: str | None
        Validated replacement implementation version; None for removal.
    schema_version: int | None
        Validated project-type schema generation, if applicable.

    Notes
    -----
    A published install or update has a complete replacement identity
    captured during candidate validation. Removal has no replacement
    identity. These fields do not describe the still-active installation.

    """

    kind: str
    name: str
    action: str
    sha256: str | None = None
    api_version: int | None = None
    error: str | None = None
    version: str | None = None
    schema_version: int | None = None


def _check_name(kind: str, name: str) -> None:
    """Validate an identifier before using it as a filesystem component.

    Parameters
    ----------
    kind: str
        Plugin category.
    name: str
        Requested stable identifier.

    Raises
    ------
    ValueError
        If the category is unknown or the identifier is not allowed in it.

    """

    if kind not in _FOLDERS:
        raise ValueError(f"Unknown plugin category: {kind!r}.")
    pattern = (r"[a-z][a-z0-9_]*" if kind == "tool"
               else r"[a-z][a-z0-9_-]{0,31}")
    if not isinstance(name, str) or not re.fullmatch(pattern, name):
        raise ValueError(f"Invalid {kind} plugin ID: {name!r}.")


def _present(path: Path) -> bool:
    """Check existence without ignoring a broken symlink.

    Parameters
    ----------
    path: pathlib.Path
        Managed entry to inspect.

    Returns
    -------
    bool
        Whether the entry exists, including links.

    """

    return is_linked(path) or path.exists()


def _filename(kind: str, name: str) -> str:
    """Map a validated identifier to its installed entry name.

    Parameters
    ----------
    kind: str
        Plugin category.
    name: str
        Validated identifier.

    Returns
    -------
    str
        Package directory name or JSON filename.

    """

    return name if kind == "tool" else name + ".json"


def _pending_folder(state: Path, kind: str) -> Path:
    """Resolve the queue directory for one category under the gate.

    Parameters
    ----------
    state: pathlib.Path
        Verified management root.
    kind: str
        Plugin category.

    Returns
    -------
    pathlib.Path
        Ordinary category queue directory.

    """

    return _directory(_directory(state / "pending") / _FOLDERS[kind])


def _target(root: Path, kind: str, name: str) -> Path:
    """Resolve an entry without following the installed entry itself.

    Parameters
    ----------
    root: pathlib.Path
        Captured user plugin directory.
    kind: str
        Plugin category.
    name: str
        Validated identifier.

    Returns
    -------
    pathlib.Path
        Entry under a verified category directory.

    """

    return _directory(root / _FOLDERS[kind]) / _filename(kind, name)


def _check_operation(root: Path, state: Path,
                     change: PendingPluginChange) -> Path:
    """Check installation preconditions immediately before publication.

    Parameters
    ----------
    root: pathlib.Path
        User plugin directory.
    state: pathlib.Path
        Verified management root while the gate is held.
    change: PendingPluginChange
        Proposed operation.

    Returns
    -------
    pathlib.Path
        Unoccupied queue destination.

    Raises
    ------
    PluginManagementError
        If a change of this plugin is pending, or the action does not fit
        what is installed.

    """

    queue = _pending_folder(state, change.kind) / change.name
    if _present(queue):
        raise PluginManagementError(
            f"A change is already pending for {change.kind} {change.name!r}."
        )
    exists = _present(_target(root, change.kind, change.name))
    if change.action == "install" and exists:
        raise PluginManagementError(
            f"Plugin {change.name!r} is installed; use an explicit update."
        )
    if change.action != "install" and not exists:
        raise PluginManagementError(
            f"No installed user {change.kind} {change.name!r}."
        )
    return queue


def _copy_candidate(kind: str, source: Path, payload: Path) -> None:
    """Copy only ordinary source and resource files into staging.

    Parameters
    ----------
    kind: str
        Plugin category.
    source: pathlib.Path
        Original candidate path, never modified.
    payload: pathlib.Path
        Private staged entry with the original filename.

    Raises
    ------
    ValueError
        If the source or a file in it is a link or not regular, or the
        source contains the plugin store.

    """

    if kind == "tool":
        directory = _check_package(source)
        if is_linked(source) or payload.resolve().is_relative_to(directory):
            raise ValueError("Invalid or recursively nested plugin source.")
        # Reject special files before copytree can open them. Ignore caches
        # exactly as the discovery digest does; never copy generated code.
        _package_digest(directory)
        shutil.copytree(
            directory, payload, symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
    else:
        if is_linked(source) or not source.is_file():
            raise ValueError(f"Expected a regular JSON file: {source}")
        shutil.copyfile(source, payload)


def _validate_payload(change: PendingPluginChange,
                      payload: Path, *, runtime: bool) -> PendingPluginChange:
    """Check staged bytes, never an active installation or cached module.

    Parameters
    ----------
    change: PendingPluginChange
        Operation identifying the staged candidate.
    payload: pathlib.Path
        Staged entry with its original identifier.
    runtime: bool
        Execute trusted tool validation when initially staging. Activation
        only rechecks structure, compatibility and the captured digest.

    Returns
    -------
    PendingPluginChange
        Validated digest, implementation version, and compatibility
        generation appropriate to the plugin kind.

    Raises
    ------
    ValueError
        If the candidate is invalid, is not compatible with this KíLín, or
        differs from what was validated before.

    """

    from kilin.plugins import validate_project_type, validate_tool
    from kilin.tools import PLUGIN_API_VERSION

    if change.kind == "tool":
        info = validate_tool(payload, trusted=runtime)
        if info.error is not None:
            raise ValueError(info.error)
        # Nonexecuting structural validation cannot inspect a Python
        # descriptor. Reuse the trusted identity, bound to the same digest.
        version = info.version if runtime else change.version
        api = info.api_version if runtime else change.api_version
        schema = None
        if api != PLUGIN_API_VERSION:
            raise ValueError("Staged tool API is no longer compatible.")
    else:
        info = validate_project_type(payload, bind_tools=False)
        if info.error is not None:
            raise ValueError(info.error)
        version = info.version
        api = None
        schema = info.schema_version
    if change.sha256 is not None:
        if info.sha256 != change.sha256:
            raise ValueError("Staged plugin changed after validation.")
        if (version, api, schema) != (change.version, change.api_version,
                                     change.schema_version):
            raise ValueError("Staged plugin identity differs from validation.")
    return replace(change, sha256=info.sha256, version=version,
                   api_version=api, schema_version=schema)


def _stage(kind: str, name: str, action: str,
           source: Path | None = None) -> PendingPluginChange:
    """Validate a private copy and publish one complete pending operation.

    Parameters
    ----------
    kind: str
        Plugin category.
    name: str
        Requested identifier.
    action: str
        Installation, explicit update, or removal.
    source: pathlib.Path | None, optional
        Candidate path for install/update; None for removal.

    Returns
    -------
    PendingPluginChange
        Published immutable operation description.

    Raises
    ------
    ValueError
        If the identifier or the candidate is invalid.
    PluginManagementError
        If the action does not fit what is installed or pending, or another
        process prepares a change of the same plugin.
    OSError
        If the candidate cannot be copied.

    """

    _check_name(kind, name)
    change = PendingPluginChange(kind, name, action)
    root = plugin_directory()
    with _gate(root) as state:
        _check_operation(root, state, change)
        staging = _directory(state / "staging")
        # A stable reservation per category and ID excludes concurrent
        # updates even if another runtime activates a published operation
        # before the slower validator finishes.
        key = sha256(f"{kind}:{name}".encode()).hexdigest()[:32]
        operation = staging / ("stage-" + key)
        lock = operation.with_suffix(".lock")
        fd = _try_lock(lock)
        if fd is None:
            raise PluginManagementError(
                f"A change is being prepared for {kind} {name!r}."
            )
        try:
            _retire(state, operation)
            operation.mkdir()
        except BaseException:
            os.close(fd)
            lock.unlink()
            raise
    # Copy and trusted validation may take time. Do not hold the gate while
    # running user Python or while copying an arbitrarily large candidate.
    # The separate staging lock distinguishes live work from orphaned copies.
    try:
        if source is not None:
            payload = _directory(operation / "payload") / source.name
            _copy_candidate(kind, source, payload)
            change = _validate_payload(change, payload, runtime=True)
        manifest = {"format": PENDING_OPERATION_FORMAT_VERSION,
                    **asdict(change)}
        (operation / "change.json").write_text(
            json.dumps(manifest, sort_keys=True), encoding="utf-8",
        )
        with _gate(root) as state:
            queue = _check_operation(root, state, change)
            if source is not None:
                _validate_payload(change, payload, runtime=False)
            # Same-filesystem publication: discovery never sees staging.
            operation.rename(queue)
    finally:
        # Release even if gate acquisition fails; the next eligible startup
        # can then collect any unpublished copy left behind by this process.
        try:
            with _gate(root) as state:
                os.close(fd)
                fd = None
                _retire(state, operation)
                lock.unlink(missing_ok=True)
        finally:
            if fd is not None:
                os.close(fd)
    return change


def _read_change(operation: Path, kind: str) -> PendingPluginChange:
    """Read and validate a pending journal without executing candidate code.

    Parameters
    ----------
    operation: pathlib.Path
        Queued operation directory.
    kind: str
        Category selected by the queue location.

    Returns
    -------
    PendingPluginChange
        Validated operation and optional activation diagnostic.

    Raises
    ------
    PluginManagementError
        If the operation cannot be read or its journal is invalid.

    """

    try:
        if is_linked(operation) or not operation.is_dir():
            raise ValueError("Expected an ordinary operation directory.")
        manifest = operation / "change.json"
        if is_linked(manifest) or not manifest.is_file():
            raise ValueError("Missing regular operation manifest.")
        data = json.loads(manifest.read_text(encoding="utf-8"),
                          object_pairs_hook=unique_keys(manifest.name))
        version = data.pop("format")
        if (type(version) is not int
                or version != PENDING_OPERATION_FORMAT_VERSION):
            raise ValueError("Unsupported operation format.")
        if set(data) != {"kind", "name", "action", "sha256", "version",
                         "api_version", "schema_version", "error"}:
            raise ValueError("Invalid operation fields.")
        change = PendingPluginChange(**data)
        _check_name(kind, operation.name)
        if (change.kind != kind or change.name != operation.name
                or change.action not in _ACTIONS or change.error is not None):
            raise ValueError("Operation does not match its queue location.")
        if change.action == "remove":
            if any(value is not None for value in (
                change.sha256, change.version, change.api_version,
                change.schema_version,
            )):
                raise ValueError("Unexpected removal identity.")
        elif (not isinstance(change.sha256, str)
              or not re.fullmatch(r"[0-9a-f]{64}", change.sha256)):
            raise ValueError("Invalid replacement digest.")
        elif not _is_semver(change.version):
            raise ValueError("Invalid staged implementation version.")
        elif kind == "tool":
            if (type(change.api_version) is not int
                    or change.api_version < 1
                    or change.schema_version is not None):
                raise ValueError("Invalid staged API generation.")
        elif (type(change.schema_version) is not int
              or change.schema_version < 1
              or change.api_version is not None):
            raise ValueError("Invalid staged schema generation.")
        error = operation / "error.txt"
        if _present(error):
            if is_linked(error) or not error.is_file():
                raise ValueError("Invalid activation diagnostic file.")
            change = replace(change, error=error.read_text(encoding="utf-8"))
        return change
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise PluginManagementError(
            f"Cannot recover plugin operation {operation}: {error}"
        ) from error


def _queued(state: Path) -> list[tuple[Path, PendingPluginChange]]:
    """Return validated queue entries in deterministic activation order.

    Parameters
    ----------
    state: pathlib.Path
        Verified management root while the gate is held.

    Returns
    -------
    list[tuple[pathlib.Path, PendingPluginChange]]
        Tool operations first, then project types, sorted by identifier.

    """

    return [
        (path, _read_change(path, kind))
        for kind in _FOLDERS
        for path in sorted(_pending_folder(state, kind).iterdir())
    ]


def _retire(state: Path, operation: Path) -> None:
    """Atomically remove an operation from the queue or from staging.

    Parameters
    ----------
    state: pathlib.Path
        Verified management root.
    operation: pathlib.Path
        Directory of a completed, canceled or abandoned operation. Nothing
        happens if it does not exist.

    Raises
    ------
    PluginManagementError
        If it is a link or not a directory.

    Notes
    -----
    Cleanup after retirement can be interrupted without losing the journal
    of any uncompleted operation. Retired entries are no longer active.

    """

    if not _present(operation):
        return
    if is_linked(operation) or not operation.is_dir():
        raise PluginManagementError(f"Invalid staging directory: {operation}")
    destination = _directory(state / "retired") / uuid4().hex
    operation.rename(destination)
    shutil.rmtree(destination, ignore_errors=True)


def _digest(kind: str, path: Path) -> str:
    """Identify a published candidate during interrupted-commit recovery.

    Parameters
    ----------
    kind: str
        Plugin category.
    path: pathlib.Path
        Published entry to inspect without executing code.

    Returns
    -------
    str
        Current content digest.

    Raises
    ------
    ValueError
        If the entry is missing, a link or not regular.

    """

    if is_linked(path):
        raise ValueError(f"Linked published plugin: {path}")
    if kind == "tool":
        return _package_digest(_check_package(path))
    if not path.is_file():
        raise ValueError(f"Missing published JSON plugin: {path}")
    return sha256(path.read_bytes()).hexdigest()


def _apply_change(root: Path, state: Path, operation: Path,
                  change: PendingPluginChange) -> None:
    """Apply or recover a queued change with no active runtime leases.

    Parameters
    ----------
    root: pathlib.Path
        Captured plugin directory.
    state: pathlib.Path
        Verified management root while the gate is held.
    operation: pathlib.Path
        Published operation directory.
    change: PendingPluginChange
        Validated journal entry.

    Raises
    ------
    PluginManagementError
        If it is unclear what an interrupted activation has done, or the
        former plugin cannot be put back. Any other failure is written to
        ``error.txt``, and the operation stays pending.

    Notes
    -----
    A backup with no target is an interrupted replacement/removal. A
    replacement with no payload but the expected target digest has already
    committed. Ambiguous states fail closed rather than overwrite data.

    """

    target = _target(root, change.kind, change.name)
    backup = operation / "backup"
    payload_dir = operation / "payload"
    if _present(payload_dir) and (is_linked(payload_dir)
                                  or not payload_dir.is_dir()):
        raise PluginManagementError(f"Invalid staged directory: {payload_dir}")
    payload = payload_dir / _filename(change.kind, change.name)
    old = _present(backup)
    installed = _present(target)
    staged = _present(payload)

    # Recognize the commit point before attempting any new rename.
    if change.action == "remove" and old and not installed:
        _retire(state, operation)
        return
    if change.action != "remove" and not staged and installed:
        if ((change.action == "install" and not old)
                or (change.action == "update" and old)):
            if _digest(change.kind, target) == change.sha256:
                _retire(state, operation)
                return
            if old:
                raise PluginManagementError(
                    f"Ambiguous interrupted replacement: {operation}"
                )
    if old and (installed or change.action == "install"):
        raise PluginManagementError(
            f"Ambiguous interrupted plugin operation: {operation}"
        )

    try:
        if change.action == "remove":
            if not installed:
                raise ValueError("Installed entry is missing.")
            target.rename(backup)
        else:
            if not staged:
                raise ValueError("Validated staged entry is missing.")
            if change.action == "install" and installed:
                raise ValueError("Installation destination already exists.")
            if change.action == "update" and not (old or installed):
                raise ValueError("Update destination is missing.")
            _validate_payload(change, payload, runtime=False)
            if change.action == "update" and not old:
                target.rename(backup)
            payload.rename(target)
    except (OSError, ValueError) as error:
        # Restore the former entry if publication did not reach its commit
        # point. Do not continue into discovery if restoration itself fails.
        if _present(backup) and not _present(target):
            try:
                backup.rename(target)
            except OSError as failure:
                raise PluginManagementError(
                    f"Cannot restore plugin backup {backup}: {failure}"
                ) from failure
        elif _present(backup):
            raise PluginManagementError(
                f"Ambiguous failed activation: {operation}"
            ) from error
        atomic_write_text(operation / "error.txt",
                          f"{type(error).__name__}: {error}")
        return
    # Once published, recovery must roll forward rather than restore over
    # the new installation. Atomic retirement makes cleanup idempotent.
    _retire(state, operation)


def _collect_staging(state: Path) -> None:
    """Retire abandoned private copies without touching a live validator.

    Parameters
    ----------
    state: pathlib.Path
        Verified management root while the gate is held.

    Raises
    ------
    PluginManagementError
        If the folder contains anything else than staging copies.

    """

    staging = _directory(state / "staging")
    names = {path.stem if path.suffix == ".lock" else path.name
             for path in staging.iterdir()}
    for name in sorted(names):
        if not re.fullmatch(r"stage-[0-9a-f]{32}", name):
            raise PluginManagementError(f"Invalid staging entry: {name}")
        operation = staging / name
        lock = operation.with_suffix(".lock")
        fd = _try_lock(lock)
        if fd is None:
            continue
        try:
            _retire(state, operation)
        finally:
            os.close(fd)
        lock.unlink(missing_ok=True)


def _activate_pending(root: Path, state: Path) -> None:
    """Apply complete pending changes before admitting a new reader.

    Parameters
    ----------
    root: pathlib.Path
        User plugin directory.
    state: pathlib.Path
        Management root under the exclusive gate, with no active leases.

    """

    _collect_staging(state)
    for operation, change in _queued(state):
        _apply_change(root, state, operation, change)
    retired = _directory(state / "retired")
    for path in retired.iterdir():
        if not is_linked(path) and path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def install_tool(path: Path, *, trusted: bool = False) -> PendingPluginChange:
    """Queue installation of a new trusted source package.

    Parameters
    ----------
    path: pathlib.Path
        Candidate package directory named after its descriptor ID.
    trusted: bool, optional
        Explicit permission to execute its Python code during validation.
        Must be True; the default refuses execution.

    Returns
    -------
    PendingPluginChange
        Validated, published operation; activation is deferred.

    Raises
    ------
    ValueError
        If ``trusted`` is not True, or the package is invalid.
    PluginManagementError
        If the tool is installed, or a change of it is pending.

    """

    if trusted is not True:
        raise ValueError("Installing Python tools requires trusted=True.")
    source = Path(path).absolute()
    return _stage("tool", source.name, "install", source)


def update_tool(path: Path, *, trusted: bool = False) -> PendingPluginChange:
    """Queue replacement of an existing trusted user source package.

    Parameters
    ----------
    path: pathlib.Path
        Replacement package directory with the existing identifier.
    trusted: bool, optional
        Explicit permission to execute candidate code; must be True.

    Returns
    -------
    PendingPluginChange
        Validated, published update; active files are unchanged.

    Raises
    ------
    ValueError
        If ``trusted`` is not True, or the package is invalid.
    PluginManagementError
        If the tool is not installed, or a change of it is pending.

    """

    if trusted is not True:
        raise ValueError("Updating Python tools requires trusted=True.")
    source = Path(path).absolute()
    return _stage("tool", source.name, "update", source)


def uninstall_tool(name: str) -> PendingPluginChange:
    """Queue removal of a user package, including a broken candidate.

    Parameters
    ----------
    name: str
        User-level tool identifier; never a distribution package path.

    Returns
    -------
    PendingPluginChange
        Published removal, effective at the next eligible startup.

    Raises
    ------
    ValueError
        If the identifier is invalid.
    PluginManagementError
        If the tool is not installed, or a change of it is pending.

    """

    return _stage("tool", name, "remove")


def install_project_type(path: Path) -> PendingPluginChange:
    """Queue installation of a structurally valid project-type JSON file.

    Parameters
    ----------
    path: pathlib.Path
        Candidate JSON file; its stem is the new identifier.

    Returns
    -------
    PendingPluginChange
        Published installation; tool binding occurs at runtime discovery.

    Raises
    ------
    ValueError
        If the file is not a valid project type.
    PluginManagementError
        If the type is installed, or a change of it is pending.

    """

    source = Path(path).absolute()
    if source.suffix != ".json":
        raise ValueError("A project type must be a .json file.")
    return _stage("project_type", source.stem, "install", source)


def update_project_type(path: Path) -> PendingPluginChange:
    """Queue replacement of an existing user project type.

    Parameters
    ----------
    path: pathlib.Path
        Replacement JSON file with the existing identifier.

    Returns
    -------
    PendingPluginChange
        Published update; active definitions are unchanged.

    Raises
    ------
    ValueError
        If the file is not a valid project type.
    PluginManagementError
        If the type is not installed, or a change of it is pending.

    """

    source = Path(path).absolute()
    if source.suffix != ".json":
        raise ValueError("A project type must be a .json file.")
    return _stage("project_type", source.stem, "update", source)


def uninstall_project_type(name: str) -> PendingPluginChange:
    """Queue removal of a user JSON definition without touching workspaces.

    Parameters
    ----------
    name: str
        User-level project-type identifier.

    Returns
    -------
    PendingPluginChange
        Published removal, effective at the next eligible startup.

    Raises
    ------
    ValueError
        If the identifier is invalid.
    PluginManagementError
        If the type is not installed, or a change of it is pending.

    """

    return _stage("project_type", name, "remove")


def list_installed_plugins() -> tuple[InstalledPlugin, ...]:
    """Inspect user-owned on-disk entries without loading any plugin.

    Returns
    -------
    tuple[InstalledPlugin, ...]
        Installed user candidates, including broken entries and conflicts.
        Pending installations are listed separately by pending_changes.

    """

    root = plugin_directory()
    with _gate(root):
        result = []
        for kind, folder in _FOLDERS.items():
            for path in sorted(
                _directory(root / folder).iterdir()
            ):
                name = path.name if kind == "tool" else path.stem
                if kind == "project_type" and path.suffix != ".json":
                    continue
                if kind == "tool" and not (
                    path.is_dir() or is_linked(path)
                ):
                    continue
                try:
                    _check_name(kind, name)
                except ValueError:
                    continue
                result.append(InstalledPlugin(kind, name, path))
        return tuple(result)


def pending_changes() -> tuple[PendingPluginChange, ...]:
    """Inspect the durable operation queue without activating it.

    Returns
    -------
    tuple[PendingPluginChange, ...]
        Pending operations in deterministic order, including validated
        replacement identities and recoverable activation errors. No plugin
        code is imported by this operation.

    """

    with _gate(plugin_directory()) as state:
        return tuple(change for _, change in _queued(state))


def cancel_pending_change(kind: str, name: str) -> None:
    """Cancel an uncommitted operation without touching installed entries.

    Parameters
    ----------
    kind: str
        ``tool`` or ``project_type``.
    name: str
        Identifier of the pending operation.

    Raises
    ------
    ValueError
        If the category or the identifier is invalid.
    PluginManagementError
        If there is no such operation, or its activation was interrupted.

    Notes
    -----
    An interrupted activation with a backup must first be recovered by
    startup. Cancellation does not undo a change already published.

    """

    _check_name(kind, name)
    root = plugin_directory()
    with _gate(root) as state:
        operation = _pending_folder(state, kind) / name
        change = _read_change(operation, kind)
        if _present(operation / "backup"):
            raise PluginManagementError(
                "Recover interrupted activation first."
            )
        payload = operation / "payload" / _filename(kind, name)
        if (change.action == "install" and not _present(payload)
                and _present(_target(root, kind, name))):
            raise PluginManagementError(
                "Recover published installation first."
            )
        _retire(state, operation)
