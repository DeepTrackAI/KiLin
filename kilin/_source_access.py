"""Resolve authorized source files within a project workspace.

Share the selected-file raw-read boundary between core discovery and
reference tools. No filename mentioned in a document grants access.

Key Features
------------
- Explicit selection membership and regular-file validation.
- Workspace containment without fallback to external originals.

Module Structure
----------------
- ``selected_source_file``: resolve a selected regular workspace file.

Examples
--------
>>> from pathlib import Path
>>> selected_source_file(Path("/missing"), Path("/missing/sources"),
...                      Path("paper.tex"), {Path("paper.tex")}) is None
True

"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

from kilin.workspace_resources import PROJECT_SOURCES_DIRECTORY

__all__ = []


def selected_source_file(
    project_root: Path,
    source_root: Path,
    path: Path,
    selected: Collection[Path],
) -> Path | None:
    """Locate one selected regular file under the project source root.

    Parameters
    ----------
    project_root: pathlib.Path
        Workspace root, containing project state and managed sources.
    source_root: pathlib.Path
        Canonical real ``sources`` directory inside the workspace.
    path: pathlib.Path
        Source-relative file path, as recorded by the source inventory.
    selected: Collection[pathlib.Path]
        Explicitly selected source-relative file paths.

    Returns
    -------
    pathlib.Path | None
        Validated source file path, or ``None`` if the selection, file,
        source root, containment or symlink conditions fail.

    Notes
    -----
    No fallback searches the workspace root or an original import folder.
    Alternate source roots are not read through this helper. Aliases of
    ancestor directories do not change the identity of a real source root.
    The checks do not prevent an uncooperative process from changing files
    or links after validation.

    """

    if not isinstance(path, Path) or path.is_absolute():
        return None
    if not path.parts or any(part in ("", ".", "..") for part in path.parts):
        return None
    if path.as_posix() not in {item.as_posix() for item in selected}:
        return None
    try:
        root = project_root.resolve(strict=True)
        # Reject a linked or differently named source entry, not aliases of
        # its ancestors (such as /var on macOS).
        if (
            source_root.name != PROJECT_SOURCES_DIRECTORY
            or source_root.is_symlink() or source_root.is_junction()
        ):
            return None
        source = source_root.resolve(strict=True)
        if (
            source != root / PROJECT_SOURCES_DIRECTORY
            or not source.is_dir()
        ):
            return None
        candidate = source
        for part in path.parts:
            candidate = candidate / part
            if candidate.is_symlink() or candidate.is_junction():
                return None
        target = candidate.resolve(strict=True)
        if target.is_relative_to(source) and target.is_file():
            return candidate
    except (OSError, ValueError):
        pass
    return None
