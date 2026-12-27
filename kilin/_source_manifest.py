"""Define the immutable semantic source-manifest format and its validator.

The persisted record describes accepted organization, not file contents or
permission to read them. Parsing is independent of a workspace, installed
project types, and models. Live availability is resolved by source_manifest.

Key Features
------------
- Strict, bounded JSON records with canonical paths and stable ordering.
- Directed acyclic dependencies, symmetric associations and orphan records.

Module Structure
----------------
- ``SourceManifest`` holds the accepted state: ``SourceRoot``,
  ``AcceptedOrganization`` with ``OrganizationIdentity``, ``SourceRole``,
  ``SourceRelation`` with ``RelationKey``, and ``UnresolvedSource``.
- ``parse_manifest`` and ``manifest_data`` own the disk representation.
- ``canonical_path``, ``check_aliases``, ``root_binding`` and
  ``relation_key`` check paths, the root and links.
- ``active_roles`` and ``active_relations`` keep what is available now.

Examples
--------
>>> from kilin.source_manifest import SOURCE_ORGANIZATION_FORMAT
>>> SOURCE_ORGANIZATION_FORMAT
'kilin-source-manifest-v2'

"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import re
from typing import Final
import unicodedata

from kilin._paths import relative_posix_path
from kilin.plugins._versioning import _require_semver
from kilin.source_organization import (
    SourceOrganization, _identifier, parse_source_organization,
)

__all__ = []

SOURCE_ORGANIZATION_FORMAT: Final[str] = "kilin-source-manifest-v2"
SOURCE_MANIFEST_FILE: Final[str] = "source_manifest.json"
_MAX_BYTES: Final[int] = 16 * 1024 * 1024
_MAX_FILES: Final[int] = 10_000
_MAX_LINKS: Final[int] = 40_000
_MAX_DECLARATIONS: Final[int] = 256
_MAX_REVISION: Final[int] = 2**63 - 1


@dataclass(frozen=True, slots=True)
class SourceRoot:
    """Bind accepted file identities to the canonical project sources.

    Attributes
    ----------
    base: str
        ``project``; other source-root bases are unsupported.
    path: str
        ``sources``; identities remain relative when the workspace moves.

    """

    base: str
    path: str


@dataclass(frozen=True, slots=True)
class OrganizationIdentity:
    """Capture the exact project-type definition from which settings derive.

    Attributes
    ----------
    project_type: str
        Registered identifier at acceptance time.
    project_type_version: str
        Implementation SemVer.
    schema_version: int
        Definition schema generation.
    origin: str
        Distribution or user definition.
    sha256: str
        SHA-256 of the captured definition bytes.

    """

    project_type: str
    project_type_version: str
    schema_version: int
    origin: str
    sha256: str


@dataclass(frozen=True, slots=True)
class AcceptedOrganization:
    """Store project-local organization independently of installed defaults.

    Attributes
    ----------
    derived_from: OrganizationIdentity
        Origin of the accepted vocabulary, not the current runtime catalog.
    declaration: SourceOrganization
        Accepted roles, relationship behaviors and discovery settings.
    detector_versions: tuple[tuple[str, str], ...]
        Accepted implementation identities by declared detector name.

    """

    derived_from: OrganizationIdentity
    declaration: SourceOrganization
    detector_versions: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True, order=True)
class SourceRole:
    """One materialized assignment, including an accepted default.

    Attributes
    ----------
    path: str
        Canonical source-relative path.
    role: str
        Accepted role identifier.
    origin: str
        ``default`` or ``user``.

    """

    path: str
    role: str
    origin: str


@dataclass(frozen=True, slots=True, order=True)
class RelationKey:
    """Identify a relationship independently of its provenance.

    Attributes
    ----------
    source, target: str
        Canonical source-relative endpoint paths, dependent first for a
        dependency and lexically ordered for an association.
    type: str
        Relationship identifier in the accepted vocabulary.

    """

    source: str
    target: str
    type: str


@dataclass(frozen=True, slots=True)
class SourceRelation:
    """One accepted graph edge with user or deterministic-rule provenance.

    Attributes
    ----------
    key: RelationKey
        Endpoints and relation identifier.
    origin: str
        ``user`` or ``rule``.
    rule: str | None
        Rule identifier for automatic edges; None for manual edges.

    """

    key: RelationKey
    origin: str
    rule: str | None = None


@dataclass(frozen=True, slots=True, order=True)
class UnresolvedSource:
    """Retain a previously accepted path without reactivating its meaning.

    Attributes
    ----------
    path: str
        Path whose prior assignment is retained.
    reason: str
        ``removed`` or ``missing_assignment``.

    """

    path: str
    reason: str


@dataclass(frozen=True, slots=True)
class SourceManifest:
    """Immutable semantic state, independent of live source availability.

    Attributes
    ----------
    revision: int
        Monotonic semantic revision; initialization starts at zero.
    source_root: SourceRoot
        Accepted source-root binding.
    organization: AcceptedOrganization
        Accepted declarations and captured provenance.
    files: tuple[SourceRole, ...]
        Materialized roles, including unresolved assignments.
    relations: tuple[SourceRelation, ...]
        Stored graph edges, including inactive edges.
    suppressed_automatic: tuple[RelationKey, ...]
        Edges which automatic discovery may not recreate.
    unresolved: tuple[UnresolvedSource, ...]
        Previously accepted paths requiring explicit resolution.

    """

    revision: int
    source_root: SourceRoot
    organization: AcceptedOrganization
    files: tuple[SourceRole, ...] = ()
    relations: tuple[SourceRelation, ...] = ()
    suppressed_automatic: tuple[RelationKey, ...] = ()
    unresolved: tuple[UnresolvedSource, ...] = ()


def _exact(value: object, fields: str, where: str) -> dict:
    """Require exactly the declared object fields.

    Parameters
    ----------
    value: object
        Candidate object.
    fields: str
        Space-separated required keys.
    where: str
        Diagnostic location.

    Returns
    -------
    dict
        Checked object.

    Raises
    ------
    ValueError
        If the value is no object or has other fields.

    """
    if not isinstance(value, dict) or set(value) != set(fields.split()):
        raise ValueError(f"Invalid fields in {where}; expected {fields}.")
    return value


def _bounded(value: object, kind: type, limit: int, where: str) -> object:
    """Reject invalid or excessive collection sizes.

    Parameters
    ----------
    value: object
        Candidate collection.
    kind: type
        Required container type.
    limit: int
        Maximum record count.
    where: str
        Diagnostic location.

    Returns
    -------
    object
        Checked collection.

    Raises
    ------
    ValueError
        If the value has another type or too many items.

    """
    if type(value) is not kind or len(value) > limit:
        raise ValueError(f"Invalid or excessive {where} (limit {limit}).")
    return value


def _text(value: object, where: str, limit: int = 4096) -> str:
    """Validate bounded Unicode text without control characters.

    Parameters
    ----------
    value: object
        Candidate text.
    where: str
        Diagnostic location.
    limit: int, optional
        Maximum UTF-8 bytes.

    Returns
    -------
    str
        Unmodified text.

    Raises
    ------
    ValueError
        If the text is empty, too long, or has control characters.

    """
    if not isinstance(value, str) or not value or any(
        unicodedata.category(char) in ("Cc", "Cs") for char in value
    ) or len(value.encode("utf-8")) > limit:
        raise ValueError(f"Invalid text in {where}.")
    return value


def canonical_path(value: object) -> str:
    """Require a portable, canonical source-relative path without traversal.

    Parameters
    ----------
    value: object
        Unmodified POSIX relative path string.

    Returns
    -------
    str
        Validated path.

    Raises
    ------
    ValueError
        If the path is not canonical.

    """
    name = _text(value, "source path")
    if not relative_posix_path(name, portable=True):
        raise ValueError(f"Noncanonical source path: {name!r}.")
    return name


def check_aliases(paths: object) -> None:
    """Reject path aliases conservatively across portable filesystems.

    Parameters
    ----------
    paths: Iterable[str]
        Canonical path spellings; identical paths may repeat as references.

    Raises
    ------
    ValueError
        If two paths, or folders of them, would be the same on another system.

    """
    spellings: dict[str, str] = {}
    for path in paths:
        # Check directory components as well as complete names.
        parts = path.split("/")
        for end in range(1, len(parts) + 1):
            prefix = "/".join(parts[:end])
            key = unicodedata.normalize("NFC", prefix).casefold()
            previous = spellings.setdefault(key, prefix)
            if previous != prefix:
                raise ValueError(
                    f"Source path alias: {previous!r}, {prefix!r}."
                )


def root_binding(value: object) -> SourceRoot:
    """Validate the saved root identity without opening its path.

    Parameters
    ----------
    value: object
        JSON root binding.

    Returns
    -------
    SourceRoot
        Validated binding to the project's ``sources`` directory.

    Raises
    ------
    ValueError
        If the root is not the ``sources`` folder of the project.

    """
    raw = _exact(value, "base path", "source_root")
    if raw["base"] != "project" or raw["path"] != "sources":
        raise ValueError("Source root must be the project sources directory.")
    return SourceRoot("project", "sources")


def _identity(value: object) -> OrganizationIdentity:
    """Validate captured type provenance independently of today's catalog.

    Parameters
    ----------
    value: object
        JSON identity record.

    Returns
    -------
    OrganizationIdentity
        Validated historical identity.

    Raises
    ------
    ValueError
        If a field of the project type is invalid.

    """
    raw = _exact(value, (
        "project_type project_type_version schema_version origin sha256"
    ), "derived_from")
    _identifier(raw["project_type"], "project_type")
    _require_semver(raw["project_type_version"], "project_type_version")
    if (type(raw["schema_version"]) is not int
            or not 1 <= raw["schema_version"] <= _MAX_REVISION
            or raw["origin"] not in ("distribution", "user")
            or not isinstance(raw["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", raw["sha256"])):
        raise ValueError("Invalid captured project-type identity.")
    return OrganizationIdentity(**raw)


def _organization(value: object) -> AcceptedOrganization:
    """Parse the complete saved vocabulary and detector identities.

    Parameters
    ----------
    value: object
        JSON organization record.

    Returns
    -------
    AcceptedOrganization
        Validated accepted settings.

    Raises
    ------
    ValueError
        If the vocabulary is invalid or incomplete, or the detectors do not fit
        the rules.

    """
    raw = _exact(value, (
        "derived_from roles default_role relation_types automatic_rules "
        "detector_versions"
    ), "organization")
    data = {k: raw[k] for k in (
        "roles", "default_role", "relation_types", "automatic_rules",
    )}
    for key, kind in (("roles", list), ("relation_types", dict),
                      ("automatic_rules", list)):
        _bounded(data[key], kind, _MAX_DECLARATIONS, key)
    data["relation_types"] = dict(sorted(data["relation_types"].items()))
    declaration = parse_source_organization(data)
    if set(declaration.relation_ids) != set(data["relation_types"]):
        raise ValueError("Saved organization must declare generic relations.")
    versions = _bounded(raw["detector_versions"], dict,
                        _MAX_DECLARATIONS, "detector_versions")
    if set(versions) != {r.detector for r in declaration.automatic_rules}:
        raise ValueError("Detector identities must match accepted rules.")
    return AcceptedOrganization(
        _identity(raw["derived_from"]), declaration,
        tuple(sorted((key, _text(val, key, 128))
                     for key, val in versions.items())),
    )


def relation_key(
    source: object, target: object, type_id: object,
    declaration: SourceOrganization, *, normalize: bool = False,
) -> RelationKey:
    """Validate edge identity, canonicalizing symmetric user operations.

    Parameters
    ----------
    source: object
        Candidate dependent or first endpoint path.
    target: object
        Candidate parent or second endpoint path.
    type_id: object
        Candidate relation identifier.
    declaration: SourceOrganization
        Accepted graph vocabulary.
    normalize: bool, optional
        Sort association endpoints for user commands, rather than rejecting
        noncanonical persisted spelling.

    Returns
    -------
    RelationKey
        Validated edge key, even if its syntactically valid ID is unknown.

    Raises
    ------
    ValueError
        If a file is linked to itself, or the saved ends of an association are
        in the wrong order.

    """
    first, second = canonical_path(source), canonical_path(target)
    kind = _identifier(type_id, "Relation type")
    if first == second:
        raise ValueError("A source cannot be related to itself.")
    behaviors = {item.id: item.behavior for item in declaration.relation_types}
    if behaviors.get(kind) == "association" and first > second:
        if not normalize:
            raise ValueError("Association endpoints must be canonical.")
        first, second = second, first
    return RelationKey(first, second, kind)


def active_roles(
    manifest: SourceManifest, selected: set[str],
) -> tuple[SourceRole, ...]:
    """Select available accepted assignments, never unresolved records.

    Parameters
    ----------
    manifest: SourceManifest
        Saved state.
    selected: set[str]
        Current authorized source inventory.

    Returns
    -------
    tuple[SourceRole, ...]
        Active assignments under the saved declarations.

    """
    unresolved = {item.path for item in manifest.unresolved}
    roles = set(manifest.organization.declaration.roles)
    return tuple(item for item in manifest.files
                 if item.path in selected and item.path not in unresolved
                 and item.role in roles)


def active_relations(
    manifest: SourceManifest, selected: set[str],
) -> tuple[SourceRelation, ...]:
    """Resolve graph edges using accepted endpoints and relation types.

    Parameters
    ----------
    manifest: SourceManifest
        Saved state.
    selected: set[str]
        Current authorized source inventory.

    Returns
    -------
    tuple[SourceRelation, ...]
        Active links; unknown or unavailable endpoints stay inspectable.

    """
    paths = {item.path for item in active_roles(manifest, selected)}
    declaration = manifest.organization.declaration
    kinds = set(declaration.relation_ids)
    rules = {item.id: item.relation for item in declaration.automatic_rules}
    suppressed = set(manifest.suppressed_automatic)
    return tuple(item for item in manifest.relations
                 if item.key.source in paths and item.key.target in paths
                 and item.key.type in kinds
                 and (item.origin == "user" or (
                     item.key not in suppressed
                     and rules.get(item.rule) == item.key.type)))


def _check_graph(manifest: SourceManifest) -> None:
    """Reject dependency cycles using an iterative topological traversal.

    Parameters
    ----------
    manifest: SourceManifest
        Structurally decoded state, including inactive records.

    Raises
    ------
    ValueError
        If the dependencies contain a cycle.

    """
    paths = {item.path for item in manifest.files}
    kinds = {r.id for r in manifest.organization.declaration.relation_types
             if r.behavior == "dependency"}
    incoming: dict[str, int] = {}
    outgoing: dict[str, list[str]] = {}
    for item in active_relations(manifest, paths):
        key = item.key
        if key.type not in kinds:
            continue
        incoming.setdefault(key.source, 0)
        incoming[key.target] = incoming.get(key.target, 0) + 1
        outgoing.setdefault(key.source, []).append(key.target)
    queue = deque(path for path, count in incoming.items() if count == 0)
    visited = 0
    while queue:
        path = queue.popleft()
        visited += 1
        for parent in outgoing.get(path, ()):
            incoming[parent] -= 1
            if incoming[parent] == 0:
                queue.append(parent)
    if visited != len(incoming):
        raise ValueError("Source dependencies contain a directed cycle.")


def parse_manifest(value: object) -> SourceManifest:
    """Decode a strict semantic manifest, retaining inactive orphan records.

    Parameters
    ----------
    value: object
        JSON-compatible data with duplicate keys already rejected.

    Returns
    -------
    SourceManifest
        Structurally valid immutable state.

    Raises
    ------
    ValueError
        If the format, a field, a path or a link is invalid or repeated.

    """
    raw = _exact(value, (
        "format revision source_root organization files relations "
        "suppressed_automatic unresolved"
    ), "source manifest")
    if raw["format"] != SOURCE_ORGANIZATION_FORMAT:
        raise ValueError("Unsupported semantic source-manifest format.")
    revision = raw["revision"]
    if type(revision) is not int or not 0 <= revision <= _MAX_REVISION:
        raise ValueError("Invalid source-manifest revision.")
    binding = root_binding(raw["source_root"])
    organization = _organization(raw["organization"])
    declaration = organization.declaration
    files = []
    for name, value in _bounded(raw["files"], dict, _MAX_FILES,
                                "files").items():
        row = _exact(value, "role origin", "file assignment")
        role = _identifier(row["role"], "File role")
        if row["origin"] not in ("default", "user"):
            raise ValueError("Invalid role origin.")
        files.append(SourceRole(canonical_path(name), role, row["origin"]))
    relations = []
    for value in _bounded(raw["relations"], list, _MAX_LINKS, "relations"):
        row = _exact(value, "source target type origin rule", "relation")
        key = relation_key(row["source"], row["target"], row["type"],
                           declaration)
        if row["origin"] == "rule":
            _identifier(row["rule"], "Relation rule")
        elif row["origin"] != "user" or row["rule"] is not None:
            raise ValueError("Invalid relation provenance.")
        relations.append(SourceRelation(key, row["origin"], row["rule"]))
    suppressed = []
    for value in _bounded(raw["suppressed_automatic"], list, _MAX_LINKS,
                          "suppressions"):
        row = _exact(value, "source target type", "suppression")
        suppressed.append(relation_key(
            row["source"], row["target"], row["type"], declaration,
        ))
    unresolved = []
    for value in _bounded(raw["unresolved"], list, _MAX_FILES, "unresolved"):
        row = _exact(value, "path reason", "unresolved source")
        path = canonical_path(row["path"])
        if row["reason"] not in (
            "removed", "missing_assignment"
        ):
            raise ValueError("Invalid unresolved reason.")
        unresolved.append(UnresolvedSource(path, row["reason"]))
    keys = [item.key for item in relations]
    paths = {item.path for item in files}
    inactive = {item.path for item in unresolved}
    if (len(set(keys)) != len(keys)
            or len(set(suppressed)) != len(suppressed)
            or len(inactive) != len(unresolved)):
        raise ValueError("Duplicate source relation, suppression or orphan.")
    if not inactive <= paths:
        raise ValueError("Unresolved path has no retained assignment.")
    check_aliases((*paths, *(p for key in (*keys, *suppressed)
                             for p in (key.source, key.target))))
    manifest = SourceManifest(
        revision, binding, organization, tuple(sorted(files)),
        tuple(sorted(relations, key=lambda item: item.key)),
        tuple(sorted(suppressed)), tuple(sorted(unresolved)),
    )
    _check_graph(manifest)
    return manifest


def manifest_data(manifest: SourceManifest) -> dict:
    """Produce the complete JSON representation without runtime dependencies.

    Parameters
    ----------
    manifest: SourceManifest
        Semantic state.

    Returns
    -------
    dict
        Fresh JSON-compatible data.

    """
    org = manifest.organization
    declaration = org.declaration
    return {
        "format": SOURCE_ORGANIZATION_FORMAT,
        "revision": manifest.revision,
        "source_root": asdict(manifest.source_root),
        "organization": {
            "derived_from": asdict(org.derived_from),
            "roles": list(declaration.roles),
            "default_role": declaration.default_role,
            "relation_types": {r.id: {"behavior": r.behavior}
                               for r in declaration.relation_types},
            "automatic_rules": [
                asdict(r) for r in declaration.automatic_rules
            ],
            "detector_versions": dict(org.detector_versions),
        },
        "files": {r.path: {"role": r.role, "origin": r.origin}
                  for r in manifest.files},
        "relations": [{**asdict(r.key), "origin": r.origin, "rule": r.rule}
                      for r in manifest.relations],
        "suppressed_automatic": [
            asdict(k) for k in manifest.suppressed_automatic
        ],
        "unresolved": [asdict(r) for r in manifest.unresolved],
    }
