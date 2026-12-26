"""Encode repeated source observations without discarding event context.

Key Features
------------
- Exact canonical JSON equality shared with configuration observations.
- Direct, digest-checked references to complete source snapshot fields.
- Event-specific snapshot boundaries that retain paths, decisions, errors,
  and other operation-specific details in their original observations.

Module Structure
----------------
- ``SOURCE_SNAPSHOT_FIELDS`` names the shared fields of each source event,
  and ``SOURCE_SNAPSHOT_REFERENCE`` the field that replaces them.
- ``SEMANTIC_SNAPSHOT_EVENTS`` and ``SEMANTIC_SNAPSHOT_WRITERS`` name the
  events with a manifest and those that can refer to one, with
  ``SEMANTIC_SNAPSHOT_REFERENCE``.
- ``snapshot_bytes`` and ``snapshot_reference`` encode snapshots and their
  direct references.
- ``is_snapshot_reference`` checks the form of a reference.
- ``source_snapshot`` extracts the supported source observation fields.
- ``resolve_source_reference`` verifies and expands a compact observation.
- ``semantic_snapshot`` and ``resolve_semantic_reference`` share the exact
  semantic manifest between supported project event types.

Examples
--------
>>> from kilin._trace_snapshots import snapshot_bytes
>>> snapshot_bytes({"b": 2, "a": 1})
b'{"a":1,"b":2}'

"""

from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
import json
from typing import Final

__all__ = [
    "SOURCE_SNAPSHOT_REFERENCE",
    "SOURCE_SNAPSHOT_FIELDS",
    "snapshot_bytes",
    "snapshot_reference",
    "is_snapshot_reference",
    "source_snapshot",
    "resolve_source_reference",
    "SEMANTIC_SNAPSHOT_REFERENCE",
    "SEMANTIC_SNAPSHOT_EVENTS",
    "SEMANTIC_SNAPSHOT_WRITERS",
    "semantic_snapshot",
    "resolve_semantic_reference",
]

SOURCE_SNAPSHOT_REFERENCE: Final[str] = "source_snapshot_reference"
SOURCE_SNAPSHOT_FIELDS: Final[Mapping[str, tuple[str, ...]]] = {
    "source.scan.completed": ("selected_files", "entries"),
    "index.check.completed": (
        "source_manifest", "expected_metadata", "saved_metadata",
    ),
    "gui.source_organization.observed": (
        "source_organization", "selected", "pending", "pending_roles",
        "retained_versions",
    ),
}
SEMANTIC_SNAPSHOT_REFERENCE: Final[str] = "semantic_snapshot_reference"
SEMANTIC_SNAPSHOT_WRITERS: Final[frozenset[str]] = frozenset({
    "source_organization.committed",
    "source_organization.reconciled",
    "gui.source_organization.apply.completed",
})
# An opening observation is compacted as a whole group. It can supply the full
# manifest for the others, but has no reference to a manifest itself: a
# reference to its group would then be indirect.
SEMANTIC_SNAPSHOT_EVENTS: Final[frozenset[str]] = (
    SEMANTIC_SNAPSHOT_WRITERS | {"gui.source_organization.observed"}
)


def snapshot_bytes(snapshot: Mapping[str, object]) -> bytes:
    """Encode JSON-ready snapshot fields for exact comparison.

    Parameters
    ----------
    snapshot: Mapping[str, object]
        Complete snapshot data, with JSON-compatible values.

    Returns
    -------
    bytes
        Canonical UTF-8 JSON. Mapping order is ignored; scalar types and
        array order remain significant. Nonfinite numbers are rejected.

    """

    return json.dumps(
        dict(snapshot), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def snapshot_reference(key: str, sequence: int, encoded: bytes) -> dict:
    """Construct a reference to an already published full snapshot.

    Parameters
    ----------
    key: str
        Reserved reference field in the observation payload.
    sequence: int
        Project-wide allocation number of the full snapshot.
    encoded: bytes
        Canonical snapshot bytes.

    Returns
    -------
    dict
        Reference containing the target sequence and SHA-256 digest.

    """

    return {key: {"sequence": sequence, "sha256": sha256(encoded).hexdigest()}}


def is_snapshot_reference(reference: object, sequence: int) -> bool:
    """Tell whether a value has the form of a reference to an earlier record.

    Parameters
    ----------
    reference: object
        Value under the key of the reference.
    sequence: int
        Number of the record that contains it.

    Returns
    -------
    bool
        True for a smaller number together with a checksum. Whether this
        record exists and has this checksum is not checked here.

    """

    return (
        isinstance(reference, dict)
        and set(reference) == {"sequence", "sha256"}
        and type(reference["sequence"]) is int
        and 0 < reference["sequence"] < sequence
        and isinstance(reference["sha256"], str)
    )


def source_snapshot(event_type: str, details: Mapping[str, object]) -> dict:
    """Extract only complete, supported source snapshot fields.

    Parameters
    ----------
    event_type: str
        Physical scan, index check, or semantic observation event type.
    details: Mapping[str, object]
        Full observation payload. Operation-specific fields are not extracted.

    Returns
    -------
    dict
        Exact fields eligible for compaction.

    Raises
    ------
    ValueError
        If the event is unsupported, incomplete, or already compact.

    """

    fields = SOURCE_SNAPSHOT_FIELDS.get(event_type)
    if (fields is None or SOURCE_SNAPSHOT_REFERENCE in details
            or any(field not in details for field in fields)
            or (event_type == "source.scan.completed"
                and details.get("complete") is not True)
            or (event_type == "gui.source_organization.observed"
                and details.get("error") is not None)):
        raise ValueError("Expected a complete source snapshot.")
    snapshot = {field: details[field] for field in fields}
    if event_type == "index.check.completed":
        valid = (isinstance(snapshot["source_manifest"], dict)
                 and isinstance(snapshot["expected_metadata"], dict)
                 and (snapshot["saved_metadata"] is None
                      or isinstance(snapshot["saved_metadata"], dict)))
    elif event_type == "source.scan.completed":
        valid = all(isinstance(value, list) for value in snapshot.values())
    else:
        valid = (isinstance(snapshot["source_organization"], dict)
                 and all(isinstance(snapshot[field], list)
                         for field in fields[1:])
                 and details.get("trace_error") is None)
    if not valid:
        raise ValueError("Invalid source snapshot fields.")
    return snapshot


def resolve_source_reference(
    event_type: str, details: dict, sequence: int,
    latest: tuple[int, dict] | None,
) -> dict:
    """Verify and expand a direct reference to the latest full observation.

    Parameters
    ----------
    event_type: str
        Type of the current observation and its required target.
    details: dict
        Compact observation, including its independent inline fields.
    sequence: int
        Sequence number of the current observation.
    latest: tuple[int, dict] | None
        Latest preceding complete observation of this type, not a reference.

    Returns
    -------
    dict
        Independent copy of the complete observation.

    Raises
    ------
    ValueError
        If the reference or snapshot is invalid, the target is unavailable,
        inline fields overlap the snapshot, or the digest differs.

    """

    key = SOURCE_SNAPSHOT_REFERENCE
    reference = details.get(key)
    fields = SOURCE_SNAPSHOT_FIELDS.get(event_type)
    if (fields is None or any(field in details for field in fields)
            or not is_snapshot_reference(reference, sequence)):
        raise ValueError("Invalid source snapshot reference.")
    if latest is None or latest[0] != reference["sequence"]:
        raise ValueError("Source reference does not identify latest snapshot.")
    snapshot = source_snapshot(event_type, latest[1])
    if {key: reference} != snapshot_reference(
            key, latest[0], snapshot_bytes(snapshot)):
        raise ValueError("Source snapshot reference digest mismatch.")
    expanded = {field: value for field, value in details.items()
                if field != key}
    expanded.update(deepcopy(snapshot))
    # A compact observation must itself satisfy the snapshot preconditions.
    source_snapshot(event_type, expanded)
    return expanded


def semantic_snapshot(
    event_type: str, details: Mapping[str, object],
) -> dict:
    """Extract a complete semantic manifest from a supported full event.

    Parameters
    ----------
    event_type: str
        Semantic commit, reconciliation, application or opening observation.
    details: Mapping[str, object]
        Original payload. Revisions, command inputs, inspection results and
        operation outcomes remain separate from the shared manifest.

    Returns
    -------
    dict
        The exact ``source_organization`` field, without normalization.

    Raises
    ------
    ValueError
        If the event is unsupported, incomplete, failed or already compact.

    """

    if (event_type not in SEMANTIC_SNAPSHOT_EVENTS
            or SEMANTIC_SNAPSHOT_REFERENCE in details
            or SOURCE_SNAPSHOT_REFERENCE in details
            or not isinstance(details.get("source_organization"), dict)
            or details.get("error") is not None
            or details.get("trace_error") is not None):
        raise ValueError("Expected a complete semantic snapshot.")
    if event_type == "gui.source_organization.observed":
        source_snapshot(event_type, details)
    return {"source_organization": details["source_organization"]}


def resolve_semantic_reference(
    event_type: str, details: dict, sequence: int,
    latest: tuple[int, str, dict] | None,
) -> dict:
    """Expand a direct semantic reference across supported event types.

    Parameters
    ----------
    event_type: str
        Semantic event whose manifest was omitted.
    details: dict
        Compact payload with all independent operation details still inline.
    sequence: int
        Sequence number of the current event.
    latest: tuple[int, str, dict] | None
        Number, type and full details of the most recent eligible semantic
        observation. A compact event never becomes a reference target.

    Returns
    -------
    dict
        Independent reconstruction of the original full event details.

    Raises
    ------
    ValueError
        If the reference is malformed, mixed, chained, forward, superseded,
        or inconsistent with the full target's canonical digest.

    """

    key = SEMANTIC_SNAPSHOT_REFERENCE
    reference = details.get(key)
    if (event_type not in SEMANTIC_SNAPSHOT_WRITERS
            or "source_organization" in details
            or SOURCE_SNAPSHOT_REFERENCE in details
            or not is_snapshot_reference(reference, sequence)):
        raise ValueError("Invalid semantic snapshot reference.")
    if latest is None or latest[0] != reference["sequence"]:
        raise ValueError("Semantic reference does not identify latest state.")
    snapshot = semantic_snapshot(latest[1], latest[2])
    if {key: reference} != snapshot_reference(
            key, latest[0], snapshot_bytes(snapshot)):
        raise ValueError("Semantic snapshot reference digest mismatch.")
    expanded = {field: value for field, value in details.items()
                if field != key}
    expanded.update(deepcopy(snapshot))
    semantic_snapshot(event_type, expanded)
    return expanded
