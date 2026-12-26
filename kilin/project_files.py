"""Manage project-owned outputs and templates independently of the GUI.

Only files beneath a project's ``outputs/`` and ``templates/`` folders may
be added, replaced, or removed. Every operation checks the requested paths
and refuses symbolic-link or junction traversal. The project file inventory
includes empty managed directories for any frontend or Python API consumer.

Key Features
------------

- **Explicit operations**

    Copy new files, create folders, replace files, and remove entries.

- **Constrained destinations**

    Restrict writes to the two user-editable folders, never to source copies,
    profiles, indexes, or logs.

- **GUI-independent inventory**

    List project-owned files and directories without presentation logic.

Module Structure
----------------

- ``add_project_files``
- ``create_project_folder``
- ``replace_project_file``
- ``remove_project_files``
- ``list_project_files``

Examples
--------
For an already prepared project (the path below is illustrative):

>>> import kilin
>>> from kilin.project_files import list_project_files
>>> project = kilin.open_project("/path/to/project")
>>> entries = list_project_files(project)
>>> "outputs/" in entries
True

"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PurePosixPath
import shutil
from tempfile import NamedTemporaryFile

from kilin._paths import (
    is_linked, portable_path_identity, relative_posix_path,
    workspace_child_path,
)
from kilin.project import QAProject, _read_project
from kilin.project_layout import (
    CORE_PROJECT_FOLDERS, validate_project_sources,
)
from kilin.workspace_resources import (
    OUTPUTS_FOLDER,
    PROJECT_SOURCES_DIRECTORY,
    TEMPLATES_FOLDER,
)

__all__ = [
    "add_project_files",
    "create_project_folder",
    "replace_project_file",
    "remove_project_files",
    "list_project_files",
]

_EDITABLE_FOLDERS = frozenset((OUTPUTS_FOLDER, TEMPLATES_FOLDER))
_INVENTORY_LIMIT = 10_000


def _project_root(project: QAProject) -> Path:
    """Return the resolved, existing project directory.

    Parameters
    ----------
    project: QAProject
        Project whose workspace is being managed.

    Returns
    -------
    pathlib.Path
        Canonical project root.

    Raises
    ------
    TypeError
        If the argument is not a QAProject.

    """

    if not isinstance(project, QAProject):
        raise TypeError("Expected an opened QAProject.")
    return project.root.resolve(strict=True)


def _managed_directory(root: Path, folder: str) -> Path:
    """Require a real directory within either editable workspace folder.

    Parameters
    ----------
    root: pathlib.Path
        Canonical project root.
    folder: str
        Workspace-relative POSIX directory path.

    Returns
    -------
    pathlib.Path
        The folder, without following symbolic links at any level.

    Raises
    ------
    ValueError
        If the folder is not editable or its path is invalid.

    """

    relative = _relative_path(folder)
    if relative.parts[0] not in _EDITABLE_FOLDERS:
        raise ValueError("Only outputs/ and templates/ can be edited.")
    directory = workspace_child_path(root, folder)
    if not directory.is_dir():
        raise ValueError(f"Invalid project folder: {directory}")
    return directory


def _relative_path(value: str) -> PurePosixPath:
    """Validate a normalized workspace-relative POSIX path.

    Parameters
    ----------
    value: str
        Requested destination relative to the project root.

    Returns
    -------
    pathlib.PurePosixPath
        The checked relative path.

    Raises
    ------
    ValueError
        If the path is empty, absolute, or contains unsafe parts.

    """

    if not isinstance(value, str) or not value:
        raise ValueError("Choose a workspace-relative path.")
    if not relative_posix_path(value, portable=True):
        raise ValueError(f"Invalid workspace path: {value}")
    return PurePosixPath(value)


def _target(root: Path, value: str) -> Path:
    """Validate a path strictly inside a user-editable folder.

    Parameters
    ----------
    root: pathlib.Path
        Canonical project root.
    value: str
        Requested workspace-relative filename or subdirectory.

    Returns
    -------
    pathlib.Path
        Checked path without resolving its final component.

    Raises
    ------
    ValueError
        If the path is outside the editable folders or traverses a
        symbolic link or invalid parent directory.

    """

    relative = _relative_path(value)
    if len(relative.parts) < 2:
        raise ValueError("Select an item inside outputs/ or templates/.")
    directory = _managed_directory(root, relative.parent.as_posix())
    return workspace_child_path(directory, relative.name)


def _selection(paths: object, message: str) -> list[object]:
    """Return a nonempty selection of paths as a list.

    Parameters
    ----------
    paths: object
        Selection supplied by the caller.
    message: str
        Error message for a selection that is not a sequence of paths.

    Returns
    -------
    list[object]
        Elements of the selection, in their original order.

    Raises
    ------
    ValueError
        If the selection is empty, is not a sequence, or is a single string
        or byte string, which would otherwise be read character by
        character.

    """

    if (
        not isinstance(paths, Sequence)
        or isinstance(paths, (str, bytes, bytearray, memoryview))
        or not paths
    ):
        raise ValueError(message)
    return list(paths)


def _inputs(paths: Sequence[str | Path]) -> list[Path]:
    """Validate a nonempty collection of external copy sources.

    Parameters
    ----------
    paths: Sequence[str | pathlib.Path]
        Selected local source files or folders.

    Returns
    -------
    list[pathlib.Path]
        Resolved ordinary source paths.

    Raises
    ------
    ValueError
        If the selection is empty, invalid, or contains symlinks.
    OSError
        If a requested source cannot be found or inspected.

    """

    result = []
    for value in _selection(paths, "Choose files or folders."):
        if not isinstance(value, (str, Path)) or not str(value):
            raise ValueError("Choose files or folders.")
        path = Path(value).expanduser()
        if is_linked(path):
            raise ValueError(f"Do not copy a link or junction: {path}")
        path = path.resolve(strict=True)
        if not (path.is_file() or path.is_dir()):
            raise ValueError(f"Choose a regular file or folder: {path}")
        if path.is_dir():
            _validate_copy_tree(path)
        result.append(path)
    return result


def _validate_copy_tree(root: Path) -> None:
    """Preflight an imported directory without descending through links.

    Parameters
    ----------
    root: pathlib.Path
        Ordinary selected source directory, already resolved.

    Raises
    ------
    ValueError
        If a descendant has a nonportable name, is linked or nonregular.
    OSError
        If directory enumeration fails.

    """

    def on_error(error: OSError) -> None:
        """Propagate an incomplete tree inspection.

        Parameters
        ----------
        error: OSError
            Error raised during directory enumeration.

        """
        raise error

    for directory, folders, files in root.walk(on_error=on_error):
        for name in folders + files:
            if not relative_posix_path(name, portable=True):
                raise ValueError(f"Invalid workspace filename: {name}")
            child = directory / name
            if is_linked(child):
                raise ValueError(
                    f"Do not copy a folder containing links: {child}"
                )
            if not (child.is_file() or child.is_dir()):
                raise ValueError(f"Choose a regular file or folder: {child}")


def _free_path(directory: Path, name: str) -> Path:
    """Return a noncolliding destination in one managed folder.

    Parameters
    ----------
    directory: pathlib.Path
        Managed destination directory.
    name: str
        Original basename.

    Returns
    -------
    pathlib.Path
        Available destination with a numeric suffix when needed.

    """

    candidate = directory / name
    stem, suffix = candidate.stem, candidate.suffix
    number = 2
    while candidate.exists() or is_linked(candidate):
        candidate = directory / f"{stem}-{number}{suffix}"
        number += 1
    return candidate


def _copy_regular_file(source: Path, destination: Path) -> None:
    """Copy one file through an isolated temporary destination.

    Parameters
    ----------
    source: pathlib.Path
        Existing ordinary file.
    destination: pathlib.Path
        Validated destination path.

    """

    stream = NamedTemporaryFile(
        mode="wb", dir=destination.parent, prefix=".kilin-copy-",
        delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream, source.open("rb") as original:
            shutil.copyfileobj(original, stream)
        shutil.copystat(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def add_project_files(
    project: QAProject,
    folder: str,
    paths: Sequence[str | Path],
    *,
    replace: bool = False,
) -> list[str]:
    """Copy files or folders into an existing editable directory.

    Parameters
    ----------
    project: QAProject
        Project owning the destination.
    folder: str
        Workspace-relative directory within ``outputs`` or ``templates``.
    paths: Sequence[str | pathlib.Path]
        External file or directory paths to copy.
    replace: bool, optional
        Replace an existing item of the same name. Otherwise append a
        numeric suffix. Defaults to False.

    Returns
    -------
    list[str]
        Workspace-relative destinations actually written.

    Raises
    ------
    TypeError
        If ``project`` is not a QAProject instance.
    ValueError
        If the folder, source, or destination violates the managed
        file, path, or symlink restrictions.
    OSError
        If reading, copying, replacing, or removing a file fails.

    Notes
    -----
    No indexing takes place. An existing destination is never followed
    through a symlink. Directory replacement removes its prior contents,
    matching the desktop interface's existing behavior.

    """

    root = _project_root(project)
    directory = _managed_directory(root, folder)
    if type(replace) is not bool:
        raise ValueError("replace must be true or false.")
    sources = _inputs(paths)
    resolved_directory = directory.resolve(strict=True)
    for source in sources:
        if (source == resolved_directory
                or source.is_relative_to(resolved_directory)):
            raise ValueError(f"{source.name} is already in {folder}/.")
        # An ancestor directory would recursively copy the destination
        # into itself, even when the destination is a nested folder.
        if source.is_dir() and resolved_directory.is_relative_to(source):
            raise ValueError(f"Cannot copy {source} into its own subtree.")
        # Check all requested basenames and existing destinations before
        # any copy or replacement begins.
        workspace_child_path(directory, source.name)
    changed = []
    for source in sources:
        destination = workspace_child_path(directory, source.name)
        if destination.exists():
            if replace:
                _delete_path(destination)
            else:
                candidate = _free_path(directory, source.name)
                destination = workspace_child_path(directory, candidate.name)
        if source.is_dir():
            shutil.copytree(source, destination, symlinks=False)
        else:
            _copy_regular_file(source, destination)
        changed.append(destination.relative_to(root).as_posix())
    return changed


def create_project_folder(
    project: QAProject, folder: str, name: str,
) -> str:
    """Create one new directory in an existing editable project folder.

    Parameters
    ----------
    project: QAProject
        Project owning the destination.
    folder: str
        Existing workspace-relative directory within outputs or templates.
    name: str
        New directory basename, without path separators.

    Returns
    -------
    str
        Workspace-relative path of the created directory.

    Raises
    ------
    ValueError
        If the parent or basename is invalid, or the name is taken.
    OSError
        If directory creation fails.

    Notes
    -----
    No source indexing takes place. Existing files and directories are
    never replaced or adopted by this operation.

    """

    root = _project_root(project)
    directory = _managed_directory(root, folder)
    relative = _relative_path(name)
    if len(relative.parts) != 1:
        raise ValueError("Choose a single directory name.")
    destination = workspace_child_path(directory, relative.name)
    if destination.exists():
        raise ValueError(f"Project entry already exists: {destination}")
    destination.mkdir()
    return destination.relative_to(root).as_posix()


def replace_project_file(
    project: QAProject, path: str, source: str | Path
) -> str:
    """Replace an existing template or output file with local content.

    Parameters
    ----------
    project: QAProject
        Project owning the destination.
    path: str
        Workspace-relative destination file.
    source: str | pathlib.Path
        Local file used as the replacement content.

    Returns
    -------
    str
        Workspace-relative file path replaced.

    Raises
    ------
    TypeError
        If ``project`` is not a QAProject instance.
    ValueError
        If the destination or replacement source is absent, unsafe, or
        otherwise invalid.
    OSError
        If inspecting, reading, or replacing a file fails.

    """

    root = _project_root(project)
    destination = _target(root, path)
    if not destination.is_file():
        raise ValueError("Choose an existing file to replace.")
    sources = _inputs([source])
    origin = sources[0]
    if not origin.is_file():
        raise ValueError("Choose a file to replace it with.")
    if origin != destination:
        _copy_regular_file(origin, destination)
    return destination.relative_to(root).as_posix()


def _require_separate(paths: Sequence[Path]) -> None:
    """Refuse a selection for deletion that names something twice.

    Parameters
    ----------
    paths: Sequence[pathlib.Path]
        Existing files and folders without links, as resolved paths.

    Raises
    ------
    ValueError
        If two paths are the same, or differ only in capital letters or in
        the form of accented letters, or if one lies inside another.

    """

    identities = {portable_path_identity(path) for path in paths}
    if len(identities) != len(paths):
        raise ValueError("Duplicate paths in removal request.")
    if any(
        parent in identities for path in identities for parent in path.parents
    ):
        raise ValueError("Cannot remove a folder and its child together.")


def _delete_path(path: Path) -> None:
    """Remove one validated ordinary project file or directory.

    Parameters
    ----------
    path: pathlib.Path
        Checked destination without symbolic links.

    """

    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def remove_project_files(
    project: QAProject, paths: Sequence[str]
) -> list[str]:
    """Remove selected files or directories from outputs/ and templates/.

    Parameters
    ----------
    project: QAProject
        Project owning the destinations.
    paths: Sequence[str]
        Workspace-relative entries inside outputs/ or templates/.

    Returns
    -------
    list[str]
        Workspace-relative entries removed.

    Raises
    ------
    TypeError
        If ``project`` is not a QAProject instance.
    ValueError
        If the removal selection or destination violates the managed
        file, path, or symlink restrictions.
    OSError
        If removing a file fails.

    Notes
    -----
    All paths are validated before deletion. The project folders themselves
    cannot be removed, and symlinks are rejected.

    """

    paths = _selection(paths, "Choose files or folders to delete.")
    root = _project_root(project)
    targets = [_target(root, item) for item in paths]
    if any(not target.exists() for target in targets):
        raise ValueError("A selected project file does not exist.")
    _require_separate([target.resolve(strict=True) for target in targets])
    for target in targets:
        _delete_path(target)
    return [target.relative_to(root).as_posix() for target in targets]


def list_project_files(project: QAProject) -> list[str]:
    """Return a GUI-independent inventory of managed project entries.

    Parameters
    ----------
    project: QAProject
        Project whose saved files are listed.

    Returns
    -------
    list[str]
        Workspace-relative paths. Directory entries end with ``/``, so
        empty folders remain visible. Inventory is capped at 10,000 entries.

    Raises
    ------
    ValueError
        If the saved profile or captured source directory is invalid.
    OSError
        If the project profile or canonical sources directory is absent.

    Notes
    -----
    Listing revalidates the current layout without loading project types or
    models, creating missing folders, or changing files. Linked directories,
    including junctions, are pruned before their contents are enumerated.

    """

    root = _project_root(project)
    validate_project_sources(root, project.source)
    _read_project(root, require_registered_type=False)
    names = set(CORE_PROJECT_FOLDERS)
    names.add(PROJECT_SOURCES_DIRECTORY)
    found = ["profile.ini"]
    for name in sorted(names):
        directory = root / name
        if not directory.is_dir() or is_linked(directory):
            continue
        found.append(f"{name}/")
        for current, folders, files in directory.walk(top_down=True):
            # Prune before descent: filtering a yielded junction alone does
            # not stop recursive globbing from enumerating its target.
            folders[:] = sorted(
                name for name in folders if not is_linked(current / name)
            )
            for name in (*folders, *sorted(files)):
                entry = current / name
                if is_linked(entry):
                    continue
                if entry.is_dir():
                    found.append(entry.relative_to(root).as_posix() + "/")
                elif entry.is_file():
                    found.append(entry.relative_to(root).as_posix())
                if len(found) >= _INVENTORY_LIMIT:
                    break
            if len(found) >= _INVENTORY_LIMIT:
                break
    return sorted(set(found))[:_INVENTORY_LIMIT]
