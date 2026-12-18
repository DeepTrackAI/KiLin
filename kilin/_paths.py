"""Check the relative paths that KíLín stores and reads back.

Manifests, workspace records, tool resources and traces name files by
relative POSIX paths, which must read the same on every platform. One rule
checks them all; its portable variant also rejects names that Windows cannot
create, for paths that KíLín creates itself.

Key Features
------------
- One rule for stored paths: no NUL, backslash or Windows drive, and no
  empty, ``.`` or ``..`` part (so no empty path and no leading slash).
- A portable variant that also rejects ``:`` anywhere and parts ending in a
  dot or a space.

Module Structure
----------------
- ``relative_posix_path``: return whether a path follows the rule.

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

from pathlib import PureWindowsPath

__all__ = []


def relative_posix_path(path: str, *, portable: bool = False) -> bool:
    """Return whether a path is a normalized relative POSIX path.

    Parameters
    ----------
    path: str
        Path relative to a root, with ``/`` between its parts.
    portable: bool, optional
        Also reject a ``:`` anywhere and parts ending in a dot or a space,
        which Windows cannot create. Defaults to False.

    Returns
    -------
    bool
        False for a NUL, a backslash, an empty, ``.`` or ``..`` part (as in
        an empty path or one with a leading slash), or a Windows drive; if
        portable, also for a ``:`` or a part ending in a dot or a space.

    """

    parts = path.split("/")
    if (
        "\x00" in path or "\\" in path
        or any(part in ("", ".", "..") for part in parts)
        or PureWindowsPath(path).drive
    ):
        return False
    return not portable or (
        ":" not in path
        and not any(part.endswith((".", " ")) for part in parts)
    )
