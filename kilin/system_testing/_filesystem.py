"""Recognize incidental filesystem metadata in managed test inventories.

Key Features
------------
- Exclude only narrowly identified, unrecorded regular metadata files.
- Keep source ownership and file safety checks independent of exclusion.

Module Structure
----------------
- ``is_incidental_metadata`` implements the shared inventory policy.

Examples
--------
>>> from pathlib import Path
>>> from tempfile import TemporaryDirectory
>>> from kilin.system_testing._filesystem import is_incidental_metadata
>>> with TemporaryDirectory() as directory:
...     relative = ".DS_Store"
...     path = Path(directory) / relative
...     path.touch()
...     print(is_incidental_metadata(path, relative))
...     print(is_incidental_metadata(path, relative, {relative}))
True
False

"""

from collections.abc import Collection
from pathlib import Path

__all__ = []


def is_incidental_metadata(
    path: Path, relative: str, recorded: Collection[str] = (),
) -> bool:
    """Identify a regular metadata file outside the recorded inventory.

    Parameters
    ----------
    path: pathlib.Path
        Physical file encountered during a managed inventory scan.
    relative: str
        Relative path in the same namespace as the recorded paths.
    recorded: collection of str, optional
        Authoritative expected paths. Recorded files are never excluded.
        Defaults to an empty collection.

    Returns
    -------
    bool
        True only for an unrecorded regular Finder metadata file.

    Notes
    -----
    Callers still reject links and nonregular entries before checking
    this policy. No other protected or hidden filenames are excluded.

    """
    return (path.name == ".DS_Store" and relative not in recorded
            and not path.is_symlink() and not path.is_junction()
            and path.is_file())
