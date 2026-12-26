"""List and identify the files of a workspace that does not change.

Key Features
------------
- Exclude only narrowly identified, unrecorded regular metadata files.
- Keep source ownership and file safety checks independent of exclusion.
- Refuse the hash of a file that is written at the same time.
- Do not skip a folder that cannot be read.

Module Structure
----------------
- ``is_incidental_metadata`` implements the shared inventory policy.
- ``file_identity`` gives the size and the hash of a file.
- ``raise_error`` lets a walk through folders stop at an error.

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
from hashlib import file_digest
import os
from pathlib import Path

from kilin._paths import is_linked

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
    recorded: Collection[str], optional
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
            and not is_linked(path) and path.is_file())


def file_identity(path: Path, relative: str) -> dict:
    """Return the size and the hash of a file that stays as it is.

    Parameters
    ----------
    path: pathlib.Path
        Regular file, already checked for links.
    relative: str
        Name of the file for the message of an error.

    Returns
    -------
    dict
        ``size_bytes`` and ``sha256``.

    Raises
    ------
    ValueError
        If the file was changed or replaced while it was read.
    OSError
        If the file cannot be read.

    """
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    if any(getattr(before, name) != getattr(after, name) for name in (
            "st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")):
        raise ValueError(f"File changed: {relative}")
    return {"size_bytes": after.st_size, "sha256": digest}


def raise_error(error: OSError) -> None:
    """Pass on an error of ``os.walk`` or ``Path.walk``, which skip it.

    Parameters
    ----------
    error: OSError
        Error of a folder that cannot be read.

    Raises
    ------
    OSError
        Always the given error.

    """
    raise error
