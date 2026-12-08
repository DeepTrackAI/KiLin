"""Represent packaged resources installed into a KíLín project workspace.

A tool may declare files that a new project needs, independently of the
GUI. This module holds the resource contract and common folder names, so tool
modules can import them without importing project creation or the GUI.

Key Features
------------

- **Declarative resources**

    Identify a packaged source file and its workspace-relative destination.

- **No side effects**

    Declaring resources never creates or copies project files.

Module Structure
----------------

- ``WorkspaceResource``

    One source file and its destination in a new project.

- ``OUTPUTS_FOLDER`` and ``TEMPLATES_FOLDER``

    Names of the shared user-editable workspace directories.

- ``PROJECT_SOURCES_DIRECTORY``

    Name of the source directory every new project creates, whatever its
    project type.

- ``templates_folder`` and ``template_resource``

    Resolve a project template namespace and declare a packaged template.

Examples
--------
>>> from pathlib import Path
>>> from kilin.tools import template_resource
>>> resource = template_resource(Path("format.md"), "example")
>>> resource.destination
'templates/example/format.md'

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import re
from typing import Final

__all__ = [
    "OUTPUTS_FOLDER",
    "PROJECT_SOURCES_DIRECTORY",
    "TEMPLATES_FOLDER",
    "WorkspaceResource",
    "template_resource",
    "templates_folder",
]

OUTPUTS_FOLDER: Final[str] = "outputs"
TEMPLATES_FOLDER: Final[str] = "templates"
# Every new project keeps its sources here. Existing projects keep the
# source folder recorded in their profile.ini.
PROJECT_SOURCES_DIRECTORY: Final[str] = "sources"


def _template_owner(tool_name: str) -> str:
    """Validate a canonical tool identifier before using it as a path.

    Parameters
    ----------
    tool_name: str
        Identifier of the registered tool.

    Returns
    -------
    str
        Validated namespace name.

    Raises
    ------
    ValueError
        If the identifier is invalid.

    """

    if (
        not isinstance(tool_name, str)
        or re.fullmatch(r"[a-z][a-z0-9_]*", tool_name) is None
    ):
        raise ValueError(f"Invalid template tool identifier: {tool_name!r}")
    return tool_name


def templates_folder(
    project_root: Path, tool_name: str | None = None,
) -> Path:
    """Return the project-owned template directory without creating it.

    Parameters
    ----------
    project_root: pathlib.Path
        Root of the initialized project workspace.
    tool_name: str or None, optional
        Registered tool identifier; None returns the common parent.

    Returns
    -------
    pathlib.Path
        The common parent or the tool's template namespace.

    Raises
    ------
    ValueError
        If the tool identifier is invalid or a managed component is a
        symbolic link or a non-directory entry.

    """

    parent = Path(project_root) / TEMPLATES_FOLDER
    folder = parent if tool_name is None else parent / _template_owner(
        tool_name
    )
    # Do not traverse a linked parent just because the leaf is ordinary.
    for path in (parent, folder):
        if path.is_symlink():
            raise ValueError(f"Template folder cannot be a link: {path}")
        if path.exists() and not path.is_dir():
            raise ValueError(f"Template path is not a folder: {path}")
    return folder


def template_resource(source: Path, tool_name: str) -> WorkspaceResource:
    """Declare a packaged template under its tool's workspace namespace.

    Parameters
    ----------
    source: pathlib.Path
        Package-owned source file; its basename is retained.
    tool_name: str
        Identifier of the declaring tool.

    Returns
    -------
    WorkspaceResource
        Declaration for templates/<tool_name>/<filename>.

    Raises
    ------
    ValueError
        If the identifier or basename is invalid.

    """

    path = Path(source)
    if (
        not path.name or path.name in (".", "..")
        or path.name.endswith((".", " "))
        or any(char in path.name for char in ("\\", ":", "\x00"))
    ):
        raise ValueError(f"Invalid template filename: {path.name!r}")
    destination = PurePosixPath(
        TEMPLATES_FOLDER, _template_owner(tool_name), path.name
    )
    return WorkspaceResource(path, destination.as_posix())


@dataclass(frozen=True, slots=True)
class WorkspaceResource:
    """One packaged resource required by a configured tool.

    Attributes
    ----------
    source: pathlib.Path
        File supplied by the installed tool package.
    destination: str
        Relative POSIX path in the workspace; the core validates it.
        Template files belong under templates/<declaring tool>/.

    """

    source: Path
    destination: str
