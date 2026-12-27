"""Record and inspect reference publication without freezing GUI history.

Key Features
------------
- An optional receipt fingerprints the published trace prefix and artifacts.
- Closed inspection sessions may extend a reference without rewriting it.
- Strict KíLín comparison remains authoritative; benign tails are annotated.

Module Structure
----------------
- ``receipt_path`` names the file of the receipt.
- ``publish_receipt`` writes it once, after a successful validation.
- ``inspect_receipt`` compares the reference with it.

Examples
--------
>>> receipt_path(Path('workspaces/010_hello_world_original')).name
'010_hello_world_reference.json'

"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Final

from kilin._paths import is_linked, workspace_child_path
from kilin.atomic_writes import atomic_create_text

from ._experiment_files import ORIGINAL, ExperimentFiles
from ._filesystem import (
    file_identity, is_incidental_metadata, raise_error,
)
from ._inspection import inspection_suffix
from .traces import TraceEvent, read_json
from .validation import ValidationReport

__all__ = [
    "receipt_path", "publish_receipt", "inspect_receipt",
    "REFERENCE_RECEIPT_FORMAT_VERSION",
]

REFERENCE_RECEIPT_FORMAT_VERSION: Final[int] = 1


def receipt_path(original: Path) -> Path:
    """Return the optional publication receipt beside a reference.

    Parameters
    ----------
    original: pathlib.Path
        Reference directory named with the ``_original`` suffix.

    Returns
    -------
    pathlib.Path
        ``<name>_reference.json`` beside ``<name>_original``.

    Raises
    ------
    ValueError
        If the folder does not end in ``_original``.

    """
    original = Path(original)
    if not original.name.endswith(ORIGINAL):
        raise ValueError("Expected a reference workspace name.")
    return ExperimentFiles.beside(original).receipt


def _prefix_digest(events: tuple[TraceEvent, ...], count: int) -> str:
    """Hash exact decoded event payloads, not mutable trace containers.

    Parameters
    ----------
    events: tuple[TraceEvent, ...]
        Decoded chronological trace events.
    count: int
        Number of initial events to fingerprint.

    Returns
    -------
    str
        SHA-256 of the events up to this number.

    Raises
    ------
    ValueError
        If an event of the prefix is missing.

    """
    prefix = [e for e in events if e.sequence <= count]
    if [e.sequence for e in prefix] != list(range(1, count + 1)):
        raise ValueError("Published trace prefix is not contiguous.")
    digest = sha256()
    for event in prefix:
        payload = {"path": event.path, "metadata": event.metadata,
                   "details": event.details,
                   "exact_content": event.exact_content}
        digest.update(json.dumps(payload, ensure_ascii=False,
                                 sort_keys=True, allow_nan=False,
                                 separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _prefix_counts(record: dict) -> tuple[int, int]:
    """Read how many events and commands a receipt describes.

    Parameters
    ----------
    record: dict
        Receipt, or the part of it about one recording.

    Returns
    -------
    tuple[int, int]
        Number of events and of commands.

    Raises
    ------
    ValueError
        If one of them is no positive integer.
    KeyError
        If one of them is missing.

    """
    counts = record["event_count"], record["operation_count"]
    if any(type(count) is not int or count < 1 for count in counts):
        raise ValueError("Invalid counts of events and commands.")
    return counts


def _ends_closed(report: ValidationReport, count: int,
                 operations: int) -> bool:
    """Tell whether two counts describe the same closed part of a recording.

    Parameters
    ----------
    report: ValidationReport
        Valid recording.
    count: int
        Number of events of the part.
    operations: int
        Number of commands of the part.

    Returns
    -------
    bool
        Whether the last of the commands closed the project, and the next one,
        if there is one, begins after the events. A count from the middle of a
        later session gives False.

    """
    commands = report.operations
    return (operations <= len(commands)
            and commands[operations - 1].kind == "close_project"
            and commands[operations - 1].end_sequence <= count
            and (operations == len(commands)
                 or commands[operations].start_sequence > count))


def _artifacts(original: Path) -> dict[str, str]:
    """Fingerprint managed source, template and output files only.

    Parameters
    ----------
    original: pathlib.Path
        Closed reference workspace, with regular managed directories.

    Returns
    -------
    dict[str, str]
        SHA-256 of each file by its path in the workspace.

    Raises
    ------
    ValueError
        If a folder is missing, or if something in it is a link or no regular
        file.

    """
    files = {}
    for folder in ("sources", "templates", "outputs"):
        root = workspace_child_path(original, folder)
        if not root.is_dir():
            raise ValueError(f"Expected a real artifact directory: {root}")
        # Inspect children before descent; recursive globbing can enumerate
        # junction targets before a later link check sees the junction.
        for directory, folders, names in root.walk(on_error=raise_error):
            folders.sort()
            for name in sorted(folders + names):
                relative = (directory / name).relative_to(original).as_posix()
                path = workspace_child_path(original, relative)
                if path.is_dir():
                    continue
                if not path.is_file():
                    raise ValueError(f"Nonregular artifact: {path}")
                # The files of the macOS Finder are no part of a reference.
                if is_incidental_metadata(path, relative):
                    continue
                files[relative] = file_identity(path, relative)["sha256"]
    return files


def publish_receipt(original: Path, report: ValidationReport,
                    coverage: list[str]) -> Path:
    """Publish a new receipt only after successful reference validation.

    Parameters
    ----------
    original: pathlib.Path
        Published, closed reference workspace.
    report: ValidationReport
        Fresh validation of the same reference. The caller must ensure no
        intervening writes or concurrent GUI access.
    coverage: list[str]
        Generator observations, including explicit missing coverage.

    Returns
    -------
    pathlib.Path
        The new receipt.

    Raises
    ------
    InvalidRecordingError
        If the reference is not valid.
    ValueError
        If the reference is a link, if the report describes another one, or if
        the coverage is no list of texts.
    FileExistsError
        If there is a receipt already.

    Notes
    -----
    The receipt describes the reference at publication. It is never updated
    by a replay or ordinary GUI inspection. A preexisting receipt is not
    overwritten, and a failed publication leaves the closed reference intact.

    """
    report.raise_for_errors()
    original = Path(original)
    if is_linked(original):
        raise ValueError("Reference must not be a symbolic link.")
    if (not isinstance(coverage, list) or
            any(not isinstance(item, str) for item in coverage)):
        raise ValueError("Coverage must be a list of strings.")
    if report.workspace != original.resolve():
        raise ValueError("Receipt must describe this validated reference.")
    target = receipt_path(original)
    if target.exists() or is_linked(target):
        raise FileExistsError(target)
    data = {"format_version": REFERENCE_RECEIPT_FORMAT_VERSION,
            "reference": original.name,
            "event_count": report.event_count,
            "operation_count": len(report.operations),
            "prefix_sha256": _prefix_digest(report.events,
                                            report.event_count),
            "artifacts": _artifacts(original), "coverage": list(coverage)}
    atomic_create_text(target, json.dumps(
        data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return target


def inspect_receipt(original: Path, report: ValidationReport) -> dict:
    """Describe preservation or extension of an optional published baseline.

    Parameters
    ----------
    original: pathlib.Path
        Closed original workspace.
    report: ValidationReport
        Fresh validation of this same workspace.

    Returns
    -------
    dict
        ``status``: ``unchanged``, ``inspection_only`` or ``extended`` if the
        published part is as it was; ``changed``; ``unavailable`` without a
        receipt; ``not_validated`` for an invalid reference; or ``error``. With
        it come the counts, the notes of the recipe and a ``message``.

    Notes
    -----
    A reference that was not made by a recipe has no receipt. A changed
    prefix or artifact is a review finding, not a replacement for validation.
    The original can intentionally be extended through recorded commands.

    """
    original = Path(original)
    if not original.name.endswith(ORIGINAL):
        return {"status": "unavailable"}
    path = receipt_path(original)
    if not (path.exists() or is_linked(path)):
        return {"status": "unavailable"}
    try:
        if is_linked(original) or is_linked(path) or not path.is_file():
            raise ValueError(f"Nonregular receipt: {path}")
        data = read_json(path.parent, path.name)
        if (type(data["format_version"]) is not int or
                data["format_version"] != REFERENCE_RECEIPT_FORMAT_VERSION or
                data["reference"] != original.name):
            raise ValueError("Receipt does not identify this reference.")
        count, operations = _prefix_counts(data)
        if (not isinstance(data["coverage"], list) or
                any(not isinstance(item, str) for item in data["coverage"])):
            raise ValueError("Invalid publication coverage.")
        if not report.valid:
            return {"status": "not_validated"}
        if report.workspace != original.resolve():
            raise ValueError("Validation report describes another reference.")
        result = {"status": "unchanged", "published_events": count,
                  "published_operations": operations,
                  "additional_events": report.event_count - count,
                  "coverage": data["coverage"]}
        if count > report.event_count or (
                _prefix_digest(report.events, count) != data["prefix_sha256"]
        ):
            return {**result, "status": "changed",
                    "message": "Published trace prefix differs."}
        if not isinstance(data["artifacts"], dict):
            raise ValueError("Invalid published artifact inventory.")
        current = _artifacts(original)
        changed = sorted(k for k in current.keys() | data["artifacts"].keys()
                         if current.get(k) != data["artifacts"].get(k))
        if changed:
            return {**result, "status": "changed", "artifacts": changed,
                    "message": "Published managed artifacts differ."}
        if not _ends_closed(report, count, operations):
            return {**result, "status": "changed",
                    "message": "Published command boundary differs."}
        if operations < len(report.operations):
            tail = inspection_suffix(report, operations)
            if tail:
                result.update(status="inspection_only", operations=tail)
            else:
                result.update(status="extended",
                              message="Additional recorded commands.")
        elif report.event_count != count:
            result.update(status="extended",
                          message="Additional diagnostic events.")
        return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {"status": "error", "message": str(error)}
