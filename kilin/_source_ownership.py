"""Validate the separate import and mirror ownership metadata.

A canonical workspace may have cumulative import provenance in
``sources.json``, single-folder mirror provenance in
``source_snapshot.json``, or neither. Both files together are a conflict.
Missing metadata is distinct from an invalid or unsafe existing entry.

Key Features
------------
- Read-only ownership classification without inferring an owner's identity.
- Strict mirror provenance using the existing repository content format.

Module Structure
----------------
- ``source_ownership`` checks metadata entries and mutual exclusion.
- ``read_mirror_manifest`` validates the complete single-folder inventory.

Examples
--------
>>> from pathlib import Path
>>> from kilin._source_ownership import source_ownership
>>> kind = source_ownership(Path("/path/to/workspace"))

"""

from __future__ import annotations

import json
from pathlib import Path
import stat
from typing import Literal

from kilin._source_manifest import canonical_path, check_aliases
from kilin.repository import _manifest_files

__all__ = []


def _metadata_exists(path: Path) -> bool:
    """Distinguish a missing ownership file from an unsafe existing entry.

    Parameters
    ----------
    path: pathlib.Path
        Expected ordinary ownership JSON file.

    Returns
    -------
    bool
        Whether a regular file exists at the exact requested path.

    Raises
    ------
    ValueError
        If the entry is a symbolic link, junction, or nonregular file.
    OSError
        If the entry cannot be inspected.

    """
    try:
        status = path.lstat()
    except FileNotFoundError:
        return False
    if path.is_junction() or not stat.S_ISREG(status.st_mode):
        raise ValueError(
            f"Source ownership metadata must be a regular file: {path.name}"
        )
    return True


def source_ownership(root: Path) -> Literal["imports", "mirror"] | None:
    """Classify safe, mutually exclusive ownership metadata entries.

    Parameters
    ----------
    root: pathlib.Path
        Canonical workspace root.

    Returns
    -------
    str | None
        ``imports``, ``mirror``, or None for a manual/empty project.

    Raises
    ------
    ValueError
        If both ownership files exist or either entry is unsafe.

    Notes
    -----
    This checks entries, not JSON contents. Import callers also validate
    ``sources.json`` with the workspace reader; mirror callers use
    ``read_mirror_manifest``. Neither reader changes the ownership mode.

    """
    imports = _metadata_exists(root / "sources.json")
    mirror = _metadata_exists(root / "source_snapshot.json")
    if imports and mirror:
        raise ValueError(
            "Conflicting source ownership: sources.json and "
            "source_snapshot.json cannot both exist."
        )
    if imports:
        return "imports"
    return "mirror" if mirror else None


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate JSON keys before ownership records are interpreted.

    Parameters
    ----------
    pairs: list[tuple[str, object]]
        One JSON object's ordered key/value pairs.

    Returns
    -------
    dict[str, object]
        Mapping preserving every distinct recorded key.

    """
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate mirror provenance key: {key!r}.")
        result[key] = value
    return result


def read_mirror_manifest(root: Path) -> dict[str, object]:
    """Read a complete mirror inventory without repairing missing metadata.

    Parameters
    ----------
    root: pathlib.Path
        Canonical workspace root containing only mirror ownership.

    Returns
    -------
    dict[str, object]
        Validated original identity and repository content inventory.

    Raises
    ------
    ValueError
        If mirror ownership is absent, conflicting, or malformed.
    OSError
        If an existing metadata file cannot be read.

    Notes
    -----
    The saved original need not currently exist. Its absolute recorded
    identity remains authoritative. Missing local copies do not invalidate
    their recorded ownership, and an empty file inventory is valid.

    """
    if source_ownership(root) != "mirror":
        raise ValueError(
            "Synchronization requires saved mirror provenance in "
            "source_snapshot.json."
        )
    path = root / "source_snapshot.json"
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs,
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid mirror provenance JSON.") from error
    return validate_mirror_manifest(value)


def validate_mirror_manifest(value: object) -> dict[str, object]:
    """Check mirror provenance from either disk or a fresh complete scan.

    Parameters
    ----------
    value: object
        Complete original identity and repository content inventory.

    Returns
    -------
    dict[str, object]
        Checked mapping, unchanged and without consulting the filesystem.

    Raises
    ------
    ValueError
        If fields, identities, paths, or content records are invalid.

    """
    if not isinstance(value, dict) or set(value) != {
        "format_version", "files", "source_directory",
    }:
        raise ValueError("Invalid mirror provenance fields.")
    source = value["source_directory"]
    if (not isinstance(source, str) or not source
            or not Path(source).is_absolute()
            or str(Path(source)) != source
            or ".." in Path(source).parts
            or "\0" in source):
        raise ValueError("Invalid original directory in mirror provenance.")
    files = _manifest_files(value)
    for name, record in value["files"].items():
        canonical_path(name)
        if set(record) != {"size_bytes", "sha256"}:
            raise ValueError("Invalid mirror file record fields.")
        if name.split("/", 1)[0] == ".kilin_versions":
            raise ValueError("Mirror provenance cannot own retained versions.")
        if any(parent.as_posix() in files
               for parent in Path(name).parents if parent != Path(".")):
            raise ValueError("Mirror file paths overlap their directories.")
    check_aliases(files)
    return value
