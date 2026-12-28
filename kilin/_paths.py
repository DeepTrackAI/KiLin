"""Check the relative paths that KíLín stores and reads back.

Manifests, workspace records, tool resources and traces name files by
relative POSIX paths, which must read the same on every platform. One rule
checks them all; its portable variant also rejects names that Windows cannot
create, for paths that KíLín creates itself.

Key Features
------------
- One rule for stored paths: no NUL, backslash or Windows drive, and no
  empty, ``.`` or ``..`` part (so no empty path and no leading slash).
- A portable variant that rejects Windows device names, forbidden
  characters, and parts ending in a dot or a space.
- One check for links, which recognizes Windows junctions too, and one text
  about a folder of a project that is linked.
- A workspace boundary check that rejects links and junctions before use.

Module Structure
----------------
- ``relative_posix_path``: return whether a path follows the rule.
- ``is_linked``: tell whether a path is a link or a junction.
- ``linked_folder_message``: say what to do about a linked folder.
- ``workspace_child_path``: validate a physical managed child path.
- ``portable_path_identity``: compare resolved paths before deletion.

Examples
--------
>>> relative_posix_path("src/a:b.py")
True
>>> relative_posix_path("src/a:b.py", portable=True)
False
>>> relative_posix_path("../outside.py")
False

"""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
import unicodedata

__all__ = []

# Use an explicit, platform-independent rule, including the superscript
# device-number spellings recognized by Windows. PurePath.is_reserved is
# deprecated in Python 3.13 and its behavior differs between versions.
_WINDOWS_DEVICES = frozenset(
    ("CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$")
    + tuple(prefix + number for prefix in ("COM", "LPT")
            for number in "123456789¹²³")
)
_WINDOWS_FORBIDDEN = frozenset('<>:"|?*')


def relative_posix_path(path: str, *, portable: bool = False) -> bool:
    """Return whether a path is a normalized relative POSIX path.

    Parameters
    ----------
    path: str
        Path relative to a root, with ``/`` between its parts.
    portable: bool, optional
        Also reject Windows device names, forbidden characters, control
        characters, and parts ending in a dot or a space. Defaults to False.
        Use this for managed paths and native Windows filesystem access.

    Returns
    -------
    bool
        False for a NUL, a backslash, an empty, ``.`` or ``..`` part (as in
        an empty path or one with a leading slash), or a Windows drive; if
        portable, also for a component that is unsafe on Windows.

    """

    parts = path.split("/")
    if (
        "\x00" in path or "\\" in path
        or any(part in ("", ".", "..") for part in parts)
        or PureWindowsPath(path).drive
    ):
        return False
    return not portable or not any(
        part.endswith((".", " "))
        or part.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_DEVICES
        or any(c in _WINDOWS_FORBIDDEN or ord(c) < 32 for c in part)
        for part in parts
    )


def is_linked(path: Path) -> bool:
    """Return whether a path is a symbolic link or a Windows junction.

    ``Path.is_symlink`` alone does not recognize a junction. The folders
    above the path are not checked.

    Parameters
    ----------
    path: pathlib.Path
        Path to look at without following it. It need not exist.

    Returns
    -------
    bool
        True for a link or a junction, even if its target is missing.

    """

    return path.is_symlink() or path.is_junction()


def linked_folder_message(folder: Path) -> str:
    """Say that a folder of a project is linked, and what to do about it.

    KíLín does not follow links in a project: what it saves, moves or deletes
    there would be somewhere else than the project.

    Parameters
    ----------
    folder: pathlib.Path
        Folder of a project, or the project itself, that ``is_linked``
        recognizes.

    Returns
    -------
    str
        Error message for the user, with the folder.

    """

    return (
        f"A folder of a project must not be a link or a junction: {folder}. "
        "Put the real folder in its place, or choose a projects folder on "
        "the other drive."
    )


def workspace_child_path(root: Path, relative: str) -> Path:
    """Check a managed workspace-relative path before filesystem access.

    Parameters
    ----------
    root: pathlib.Path
        Trusted workspace root. Ancestor aliases of the chosen root are
        permitted, but no child may be a symbolic link or junction.
    relative: str
        Portable relative POSIX path strictly beneath the root.

    Returns
    -------
    pathlib.Path
        Checked lexical child path, which need not exist.

    Raises
    ------
    ValueError
        If the path is invalid, linked, or resolves outside the root.
    OSError
        If filesystem inspection fails.

    Notes
    -----
    Validate components before joining them using native path semantics.
    This is a preflight check, not protection against concurrent changes
    to the filesystem between validation and use.

    """

    if not isinstance(relative, str) or not relative_posix_path(
        relative, portable=True
    ):
        raise ValueError("Expected a normalized workspace-relative path.")
    path = root
    for part in relative.split("/"):
        path = path / part
        if is_linked(path):
            raise ValueError(
                f"Linked workspace path (symbolic link or junction): "
                f"{relative}"
            )
    resolved_root = root.resolve()
    resolved = path.resolve()
    if resolved == resolved_root or not resolved.is_relative_to(resolved_root):
        raise ValueError(f"Workspace path escaped its root: {relative}")
    return path


def portable_path_identity(path: Path) -> PurePosixPath:
    """Compare resolved paths conservatively for destructive operations.

    Parameters
    ----------
    path: pathlib.Path
        Existing path, already resolved and checked for containment.

    Returns
    -------
    pathlib.PurePosixPath
        Case- and NFC-normalized comparison key, never for filesystem
        access. This rejects ambiguous batch selections even on a
        case-sensitive filesystem.

    """

    return PurePosixPath(
        unicodedata.normalize("NFC", path.as_posix()).casefold()
    )
