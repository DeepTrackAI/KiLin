"""Capture physical source freshness independently of portable content IDs.

A session records metadata for the exact source generation it prepared.
Filesystem stamps accelerate change detection; SHA-256 remains the
authority for accepting evidence. No source or cache is written here.

Key Features
------------
- Capture immutable physical source identities without reading file bytes.
- Verify accepted evidence against content digests before use.
- Reject unavailable or unsafe sources instead of accepting stale evidence.

Module Structure
----------------
- ``SourceSnapshot``: immutable session-local selection and file stamps.
- ``capture_snapshot``: capture a validated physical selection.
- ``verify_content``: verify selected file bytes against accepted digests.

Examples
--------
Capture the physical identity of an empty managed source selection.

>>> from kilin._source_sync import capture_snapshot
>>> snapshot = capture_snapshot(project, [])  # doctest: +SKIP

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
from stat import S_ISREG

from kilin._source_access import selected_source_file
from kilin.project import QAProject
from kilin.project_layout import validate_project_sources
from kilin.repository import build_repository_manifest
from kilin.source_views import SourceViewConflict

__all__ = []


@dataclass(frozen=True)
class SourceSnapshot:
    """Session-local physical identity, never persisted as content proof.

    Parameters
    ----------
    root: pathlib.Path
        Validated managed source directory.
    root_identity: tuple[int, int]
        Device and inode of the directory.
    files: tuple
        Sorted relative paths and corresponding file stat identities.
    policy: tuple
        Index-relevant saved configuration.

    """

    root: Path
    root_identity: tuple[int, int]
    files: tuple[tuple[str, tuple[int, ...]], ...]
    policy: tuple

    @property
    def names(self) -> tuple[str, ...]:
        """Return the complete selected inventory in canonical order."""

        return tuple(name for name, _ in self.files)

    @property
    def reliable(self) -> bool:
        """Whether the operating system supplies usable file identities."""

        # Windows ctime can represent creation, not metadata changes.
        return os.name != "nt" and self.root_identity[1] > 0 and all(
            stamp[1] > 0 and stamp[3] >= 0 and stamp[4] >= 0
            for _, stamp in self.files
        )


def capture_snapshot(
    project: QAProject, selected: Sequence[str],
) -> SourceSnapshot:
    """Capture stamps for a complete, already selected managed inventory.

    Parameters
    ----------
    project: QAProject
        Current saved workspace and selection configuration.
    selected: Sequence[str]
        Canonical selected paths from a complete repository scan.

    Returns
    -------
    SourceSnapshot
        Immutable metadata identity. No contents are read.

    Raises
    ------
    SourceViewConflict
        If a selected file or source directory becomes unsafe or missing.

    """

    try:
        root = validate_project_sources(project.root, project.source)
        directory = root.stat()
        files = []
        for name in sorted(selected):
            path = Path(name)
            candidate = selected_source_file(
                project.root, root, path, (path,),
            )
            if candidate is None:
                raise SourceViewConflict(f"Source changed: {name}")
            info = candidate.lstat()
            if not S_ISREG(info.st_mode):
                raise SourceViewConflict(f"Source changed: {name}")
            stamp = (
                info.st_dev, info.st_ino, info.st_size,
                getattr(info, "st_mtime_ns", -1),
                getattr(info, "st_ctime_ns", -1),
            )
            files.append((name, stamp))
        if len(set(selected)) != len(selected):
            raise SourceViewConflict("Duplicate selected sources.")
    except (OSError, ValueError) as error:
        raise SourceViewConflict(
            "Cannot inspect the current sources; please retry."
        ) from error
    profile = project.profile
    policy = (
        profile.type_id, profile.backend, profile.embedding_mlx,
        profile.embedding_torch, profile.extensions, profile.max_file_bytes,
        profile.query_format, profile.target_tokens, profile.max_tokens,
        profile.overlap_tokens, profile.ocr_mode,
    )
    return SourceSnapshot(
        root, (directory.st_dev, directory.st_ino), tuple(files), policy,
    )


def verify_content(
    project: QAProject, snapshot: SourceSnapshot,
    manifest: Mapping, names: Sequence[str],
) -> None:
    """Reject evidence whose physical bytes differ from indexed content.

    Parameters
    ----------
    project: QAProject
        Current workspace.
    snapshot: SourceSnapshot
        Accepted physical membership.
    manifest: Mapping
        Portable accepted index source state.
    names: Sequence[str]
        Relative paths actually needed by the operation.

    Raises
    ------
    SourceViewConflict
        If an operand is unavailable or its content has changed.

    """

    files = manifest.get("files", {})
    allowed = set(snapshot.names)

    def reject(path: Path, error: Exception) -> None:
        """Reject a file-local failure instead of omitting evidence.

        Parameters
        ----------
        path: pathlib.Path
            Absolute path of the selected file that could not be read.
        error: Exception
            Underlying verification failure.

        """
        raise SourceViewConflict(
            f"Cannot verify source: {path}"
        ) from error

    for name in dict.fromkeys(names):
        path = Path(name)
        try:
            if (name not in allowed or name not in files
                    or selected_source_file(
                        project.root, snapshot.root, path, (path,),
                    ) is None):
                raise SourceViewConflict(f"Source unavailable: {name}")
            actual = build_repository_manifest({
                "repository": str(snapshot.root),
                "complete": True, "selected_files": [name],
            }, _on_unreadable=reject)["files"][name]["sha256"]
            if actual != files[name]["sha256"]:
                raise SourceViewConflict(f"Source bytes changed: {name}")
        except (OSError, ValueError) as error:
            raise SourceViewConflict(
                f"Cannot verify source: {name}"
            ) from error
