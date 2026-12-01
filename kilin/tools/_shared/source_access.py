"""Resolve source files only from an authorized project selection.

Tools may inspect a selected source's original text, but a filename in a
source document does not grant permission to open another file. This module
uses the active source manifest and the project's configured source root to
find only selected regular files inside the workspace.

The checks are best-effort filesystem containment, not a race-free sandbox.
The caller must obtain selections from KíLín's validated source inventory.

Key Features
------------

- **Manifest authorization**

    Only paths selected for the active project can be opened.

- **Workspace containment**

    Reject files outside the project, traversal and descendant symlinks.

Module Structure
----------------

- ``selected_paths``

    Obtain authorized relative names from the project source inventory.

- ``selected_source_file``

    Resolve one authorized source without searching elsewhere.

Examples
--------
>>> from pathlib import Path
>>> from kilin.tools._shared.source_access import selected_source_file
>>> selected_source_file(Path("/missing"), Path("/missing/sources"),
...                      Path("paper.tex"), {Path("paper.tex")}) is None
True

"""

from __future__ import annotations

from pathlib import Path

from kilin._source_access import selected_source_file
from kilin.tools._contract import ToolContext

__all__ = [
    "selected_paths",
    "selected_source_file",
]


def selected_paths(context: ToolContext) -> frozenset[Path]:
    """Return the active source inventory's relative selected file paths.

    Parameters
    ----------
    context: ToolContext
        Tool services and selected source inventory. Legacy mock contexts
        without ``source_files`` use their indexed paths.

    Returns
    -------
    frozenset[pathlib.Path]
        Names authorized for the current project. An available but empty
        inventory remains empty and is not replaced by stale index data.

    """

    inventory = getattr(context, "source_files", None)
    if callable(inventory):
        return frozenset(inventory())
    return frozenset(chunk.path for chunk in context.chunks)
