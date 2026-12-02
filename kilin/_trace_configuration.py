"""Define compact representations of effective project configurations.

Only project-opening configuration observations use this representation.
A reference preserves the original event identity and identifies the latest
complete configuration by sequence number and a digest of its canonical JSON.
Relocation references retain the exact current project path inline while
sharing all other configuration content with the latest complete snapshot.

Key Features
------------
- Canonical JSON equality independent of mapping order.
- Direct references to complete snapshots, never to other references.
- Separate path-preserving references for otherwise identical settings.

Module Structure
----------------
- ``CONFIGURATION_EVENT`` and ``CONFIGURATION_REFERENCE`` identify the
  configuration observation and its compact payload.
- ``configuration_bytes`` and ``configuration_content_bytes`` encode complete
  snapshots and their path-independent content for comparison.
- ``configuration_reference`` and ``configuration_content_reference``
  construct compact references without changing the observed configuration.
- ``resolve_configuration_reference`` verifies and expands a reference.

Examples
--------
>>> from kilin._trace_configuration import configuration_reference
>>> reference = configuration_reference(12, b"{}")
>>> reference["configuration_reference"]["sequence"]
12

"""

from collections.abc import Mapping
from copy import deepcopy
from typing import Final

from kilin._trace_snapshots import snapshot_bytes, snapshot_reference

__all__ = [
    "CONFIGURATION_EVENT",
    "CONFIGURATION_REFERENCE",
    "CONFIGURATION_CONTENT_REFERENCE",
    "configuration_bytes",
    "configuration_content_bytes",
    "configuration_reference",
    "configuration_content_reference",
    "resolve_configuration_reference",
]

CONFIGURATION_EVENT: Final[str] = "gui.project.configuration.effective"
CONFIGURATION_REFERENCE: Final[str] = "configuration_reference"
CONFIGURATION_CONTENT_REFERENCE: Final[str] = "configuration_content_reference"
_CONFIGURATION_FIELDS: Final[frozenset[str]] = frozenset({
    "profile", "effort_levels", "router_models", "search_depth",
    "source_cards", "behavior", "tools",
})


def configuration_bytes(configuration: Mapping[str, object]) -> bytes:
    """Encode a complete JSON-ready configuration for exact comparison.

    Parameters
    ----------
    configuration: mapping of str to object
        Complete effective configuration, already converted to trace JSON
        values. Extra fields are retained and included in equality.

    Returns
    -------
    bytes
        UTF-8 JSON with ordered object keys and compact separators. List
        ordering and JSON scalar representations remain significant.

    Raises
    ------
    ValueError
        If required fields are missing, the payload is a reference, or a
        nonfinite number cannot be represented in standard JSON.
    TypeError
        If a value cannot be serialized as JSON.

    """

    if (CONFIGURATION_REFERENCE in configuration
            or CONFIGURATION_CONTENT_REFERENCE in configuration
            or not _CONFIGURATION_FIELDS <= configuration.keys()):
        raise ValueError("Expected a complete effective configuration.")
    return snapshot_bytes(configuration)


def configuration_content_bytes(configuration: Mapping[str, object]) -> bytes:
    """Encode every configuration value except the observed project path.

    Parameters
    ----------
    configuration: mapping of str to object
        Complete JSON-ready effective configuration. The ``behavior`` mapping
        must contain ``project``; absence never means a null or empty path.

    Returns
    -------
    bytes
        Canonical JSON preserving all other settings and unknown fields.

    Raises
    ------
    ValueError
        If the configuration is incomplete, compact, or has no project path.
    TypeError
        If a retained value cannot be serialized as JSON.

    """

    behavior = configuration.get("behavior")
    if (CONFIGURATION_REFERENCE in configuration
            or CONFIGURATION_CONTENT_REFERENCE in configuration
            or not _CONFIGURATION_FIELDS <= configuration.keys()
            or not isinstance(behavior, dict) or "project" not in behavior):
        raise ValueError("Expected a configuration with a project path.")
    content = dict(configuration)
    content["behavior"] = {key: value for key, value in behavior.items()
                           if key != "project"}
    return snapshot_bytes(content)


def configuration_reference(sequence: int, encoded: bytes) -> dict:
    """Construct the compact payload for an already published snapshot.

    Parameters
    ----------
    sequence: int
        Project-wide sequence number of the complete snapshot.
    encoded: bytes
        Canonical JSON of the complete snapshot.

    Returns
    -------
    dict
        Reference containing the sequence number and lowercase SHA-256 digest.

    """

    return snapshot_reference(CONFIGURATION_REFERENCE, sequence, encoded)


def configuration_content_reference(
    sequence: int, encoded: bytes, project: object,
) -> dict:
    """Reference shared settings while retaining the exact observed path.

    Parameters
    ----------
    sequence: int
        Project-wide sequence number of the complete snapshot.
    encoded: bytes
        Canonical configuration content with only ``behavior.project`` absent.
    project: object
        Original JSON value of ``behavior.project`` in the current event.
        Explicit null remains present and is never confused with absence.

    Returns
    -------
    dict
        Direct content reference and an independent copy of the current path.

    """

    return {
        **snapshot_reference(CONFIGURATION_CONTENT_REFERENCE, sequence,
                             encoded),
        "project": deepcopy(project),
    }


def resolve_configuration_reference(
    details: dict, sequence: int, latest: tuple[int, dict] | None,
) -> dict:
    """Resolve only a direct, backward reference to the latest full snapshot.

    Parameters
    ----------
    details: dict
        Compact payload of the current configuration observation.
    sequence: int
        Sequence number of that observation.
    latest: tuple of int and dict or None
        Sequence and details of the most recent preceding full observation in
        this project trace. References do not replace this candidate.

    Returns
    -------
    dict
        Independent copy of the complete configuration.

    Raises
    ------
    ValueError
        If the payload is malformed, the target is missing or not the latest
        complete observation, or the digest does not match the target.

    """

    content_reference = CONFIGURATION_CONTENT_REFERENCE in details
    key = (CONFIGURATION_CONTENT_REFERENCE if content_reference
           else CONFIGURATION_REFERENCE)
    fields = {key, "project"} if content_reference else {key}
    reference = details.get(key)
    if (set(details) != fields
            or not isinstance(reference, dict)
            or set(reference) != {"sequence", "sha256"}
            or type(reference["sequence"]) is not int
            or not 0 < reference["sequence"] < sequence
            or not isinstance(reference["sha256"], str)):
        raise ValueError("Invalid project configuration reference.")
    if latest is None or latest[0] != reference["sequence"]:
        raise ValueError(
            "Configuration reference does not identify the latest snapshot."
        )
    if content_reference:
        encoded = configuration_content_bytes(latest[1])
    else:
        encoded = configuration_bytes(latest[1])
    if reference != snapshot_reference(key, latest[0], encoded)[key]:
        raise ValueError("Project configuration reference digest mismatch.")
    resolved = deepcopy(latest[1])
    if content_reference:
        resolved["behavior"]["project"] = deepcopy(details["project"])
    return resolved
