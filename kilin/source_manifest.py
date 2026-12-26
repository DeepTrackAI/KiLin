"""Inspect and edit a project's accepted semantic source organization.

This module owns root ``source_manifest.json`` independently of managed
imports and derived indexes. New projects establish revision zero inside
creation; existing projects can initialize explicitly. Opening a project
never creates or modifies metadata. Edits are previewed as a batch and
revalidated against the current selected sources under exclusive ownership.
No role or link confers authorization. Accepted discovery rules reconcile
literal bibliography relationships during explicit previews and source
lifecycle operations.

Key Features
------------
- Immutable snapshots bound to the canonical project sources directory.
- Transactional role and relation edits, suppressions and orphan resolution.
- Deterministic bibliography discovery under accepted detector identities.
- Revision and exact-content conflict detection with atomic publication.

Module Structure
----------------
- ``SourceManifestSnapshot`` is the saved state, and
  ``SourceManifestInspection`` adds which sources are there now.
- ``RoleEdit``, ``RelationEdit`` and ``ResolveSourceEdit`` describe edits.
- ``initialize_source_manifest`` establishes accepted settings.
- ``read_source_manifest`` and ``inspect_source_manifest`` do not write.
- ``preview_source_manifest`` and ``apply_source_manifest`` edit one batch,
  with ``SourceManifestPreview`` and ``SourceManifestResult``.
- ``refresh_source_manifest`` reconciles an actual source-operation outcome,
  reported as ``SourceLifecycleResult``.
- ``SourceManifestConflict``: another writer, or a preview that is stale.

Examples
--------
>>> import kilin
>>> # project = kilin.open_project("/path/to/project")
>>> # change = kilin.preview_source_manifest(project, (
>>> #     kilin.RoleEdit("paper.pdf", "primary"),
>>> #     kilin.RelationEdit("supplement.pdf", "paper.pdf", "attached_to"),
>>> # ))
>>> # result = kilin.apply_source_manifest(project, change)

"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from typing import Iterator, Literal, TypeAlias
import warnings

from kilin._json import unique_keys
from kilin._paths import is_linked
from kilin._source_discovery import (
    DiscoveryDiagnostic, SourceDiscovery, detector_versions,
    reconcile_discovery,
)
from kilin._source_manifest import (
    SOURCE_MANIFEST_FILE, SOURCE_ORGANIZATION_FORMAT, AcceptedOrganization,
    OrganizationIdentity, RelationKey, SourceManifest, SourceRelation,
    SourceRole, SourceRoot, UnresolvedSource, _MAX_BYTES, _MAX_FILES,
    _MAX_LINKS, active_relations, active_roles, canonical_path,
    check_aliases, manifest_data, parse_manifest, relation_key,
)
from kilin.atomic_writes import atomic_create_text, atomic_write_text
from kilin.conversation_ownership import (
    ConversationFileLock, ConversationLockedError,
)
from kilin.project import QAProject, _read_project
from kilin.project_layout import (
    source_scan_exclusions, validate_project_sources,
)
from kilin.project_type import project_type, project_type_catalog
from kilin.repository import scan_repository
from kilin.source_organization import SourceOrganization, _identifier
from kilin.trace_logging import TraceSink

__all__ = [
    "SOURCE_MANIFEST_FILE", "SOURCE_ORGANIZATION_FORMAT",
    "SourceRoot", "OrganizationIdentity", "AcceptedOrganization",
    "SourceRole", "RelationKey", "SourceRelation", "UnresolvedSource",
    "SourceManifest", "SourceManifestSnapshot", "SourceManifestInspection",
    "SourceManifestPreview", "SourceManifestResult", "SourceManifestConflict",
    "RoleEdit", "RelationEdit", "ResolveSourceEdit", "SourceManifestEdit",
    "DiscoveryDiagnostic", "SourceDiscovery",
    "initialize_source_manifest", "read_source_manifest",
    "inspect_source_manifest", "preview_source_manifest",
    "apply_source_manifest", "refresh_source_manifest",
    "SourceLifecycleResult",
]

_EVENT = "source_organization.committed"
_LIFECYCLE_EVENT = "source_organization.reconciled"


class SourceManifestConflict(RuntimeError):
    """A stale preview, competing writer, or changed source binding."""


@dataclass(frozen=True, slots=True)
class SourceManifestSnapshot:
    """Exact saved semantic state and its on-disk content digest.

    Attributes
    ----------
    manifest: SourceManifest
        Structurally parsed saved state, including inactive records.
    sha256: str
        Digest of the original bytes, not a reserialization.

    """

    manifest: SourceManifest
    sha256: str


@dataclass(frozen=True, slots=True)
class SourceManifestInspection:
    """Read-only view of saved organization and current selected sources.

    Attributes
    ----------
    snapshot: SourceManifestSnapshot
        Saved state and exact-content identity.
    source_root: SourceRoot
        Validated canonical source-root binding.
    selected: tuple[str, ...]
        Authoritative scanner and managed-import selection.
    active_files: tuple[SourceRole, ...]
        Available accepted assignments, excluding unresolved paths.
    active_relations: tuple[SourceRelation, ...]
        Available accepted links.
    pending: tuple[str, ...]
        Selected paths with no active role.
    inactive_files: tuple[SourceRole, ...]
        Retained records not active in the current selection.
    inactive_relations: tuple[SourceRelation, ...]
        Links not active in the current selection.
    retained_versions: tuple[str, ...]
        Selected historical copies, distinct from current source identities.

    """

    snapshot: SourceManifestSnapshot
    source_root: SourceRoot
    selected: tuple[str, ...]
    active_files: tuple[SourceRole, ...]
    active_relations: tuple[SourceRelation, ...]
    pending: tuple[str, ...]
    inactive_files: tuple[SourceRole, ...]
    inactive_relations: tuple[SourceRelation, ...]
    retained_versions: tuple[str, ...] = ()

    @property
    def binding_matches(self) -> bool:
        """Return whether the accepted root is still the configured root."""
        return self.source_root == self.snapshot.manifest.source_root

    @property
    def current_files(self) -> tuple[SourceRole, ...]:
        """Return active current assignments, excluding retained versions."""
        retained = set(self.retained_versions)
        return tuple(item for item in self.active_files
                     if item.path not in retained)

    @property
    def pending_roles(self) -> tuple[str, ...]:
        """Return current paths needing an explicit role or resolution."""
        paths = set(self.pending) | {
            item.path for item in self.current_files
            if item.role == "unassigned"
        }
        return tuple(sorted(paths - set(self.retained_versions)))


@dataclass(frozen=True, slots=True)
class RoleEdit:
    """Assign a declared role or clear to the accepted default.

    Attributes
    ----------
    path: str
        Selected source-relative path.
    role: str | None
        Explicit role, or None to reset to the accepted default.

    """

    path: str
    role: str | None = None


@dataclass(frozen=True, slots=True)
class RelationEdit:
    """Link, unlink, or explicitly restore automatic eligibility of an edge.

    Attributes
    ----------
    source, target: str
        Source-relative endpoints, dependent first for a dependency.
    relation: str
        Relation identifier.
    action: str
        ``link``, ``unlink`` or ``restore_suppression``.

    """

    source: str
    target: str
    relation: str
    action: Literal["link", "unlink", "restore_suppression"] = "link"


@dataclass(frozen=True, slots=True)
class ResolveSourceEdit:
    """Resolve a selected path with a retained inactive assignment.

    Attributes
    ----------
    path: str
        Selected source-relative path.
    restore: bool
        True explicitly restores the old role and eligible links. False
        resets to the accepted default and removes links incident to the
        old assignment, retaining suppressions.

    """

    path: str
    restore: bool = False


SourceManifestEdit: TypeAlias = RoleEdit | RelationEdit | ResolveSourceEdit


@dataclass(frozen=True, slots=True)
class SourceManifestPreview:
    """Proposed state transition bound to one saved revision and inventory.

    Attributes
    ----------
    project_root: pathlib.Path
        Canonical workspace where the preview was created.
    before: SourceManifestInspection
        Exact saved state and selected sources used for the preview.
    after: SourceManifest
        Proposed semantic state; revision advances only for a change.
    edits: tuple[SourceManifestEdit, ...]
        Ordered batch of explicit operations.
    organization: SourceOrganization | None
        Optional explicit project-local declaration replacement.
    adopt_type_defaults: bool
        Explicitly adopt the current installed type's declarations.
    role_mapping, relation_mapping: tuple[tuple[str, str], ...]
        Explicit resolutions for previously used vocabulary identifiers.
    adopt_detector_versions: bool
        Explicitly accept installed detector implementations.
    discovery: SourceDiscovery
        Automatic deltas, proposals and diagnostics of this preview.

    """

    project_root: Path
    before: SourceManifestInspection
    after: SourceManifest
    edits: tuple[SourceManifestEdit, ...]
    organization: SourceOrganization | None
    adopt_type_defaults: bool
    role_mapping: tuple[tuple[str, str], ...]
    relation_mapping: tuple[tuple[str, str], ...]
    adopt_detector_versions: bool = False
    discovery: SourceDiscovery = SourceDiscovery()

    @property
    def changed(self) -> bool:
        """Return whether applying this preview would advance revision."""
        return self.after != self.before.snapshot.manifest


@dataclass(frozen=True, slots=True)
class SourceManifestResult:
    """Durable result, including a post-commit notification failure if any.

    Attributes
    ----------
    snapshot: SourceManifestSnapshot
        Committed or unchanged semantic state and exact-content identity.
    changed: bool
        Whether this operation published new semantic metadata.
    trace_error: str | None
        Diagnostic if supplied tracing could not report the committed state.
        None when no trace was requested or the notification succeeded.
    discovery: SourceDiscovery
        Applied automatic deltas and nonpersistent proposals/diagnostics.

    """

    snapshot: SourceManifestSnapshot
    changed: bool
    trace_error: str | None = None
    discovery: SourceDiscovery = SourceDiscovery()


@dataclass(frozen=True, slots=True)
class SourceLifecycleResult:
    """Report the semantic outcome independently of physical source changes.

    Attributes
    ----------
    inspection: SourceManifestInspection | None
        Current resolved organization, when its canonical source binding can
        be validated. Unsupported bindings are rejected without rebinding.
    added_files: tuple[SourceRole, ...]
        Newly persisted default assignments in this batch.
    discovery: SourceDiscovery
        Applied automatic changes, proposals and diagnostics.
    changed: bool
        Whether the semantic manifest was initialized or advanced.
    error: str | None
        Actionable reconciliation failure, without implying physical rollback.
    trace_error: str | None
        Post-commit trace failure, if any.

    """

    inspection: SourceManifestInspection | None = None
    added_files: tuple[SourceRole, ...] = ()
    discovery: SourceDiscovery = SourceDiscovery()
    changed: bool = False
    error: str | None = None
    trace_error: str | None = None


def _regular_entry(path: Path, *, missing: bool = False) -> None:
    """Reject linked, nonregular or multiply linked metadata entries.

    Parameters
    ----------
    path: pathlib.Path
        Root metadata or stable lock sidecar.
    missing: bool, optional
        Permit an absent entry, but never a dangling link.

    Raises
    ------
    ValueError
        If the entry is a link, has several names, or is no regular file.

    """
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        if missing:
            return
        raise
    if (not stat.S_ISREG(metadata.st_mode) or path.is_junction()
            or metadata.st_nlink != 1):
        raise ValueError(f"Unsafe source-manifest metadata entry: {path}.")


def _read_manifest_file(path: Path) -> SourceManifestSnapshot:
    """Read bounded metadata without consulting the current runtime catalog.

    Parameters
    ----------
    path: pathlib.Path
        Root semantic manifest, not a derived index cache.

    Returns
    -------
    SourceManifestSnapshot
        Validated saved state and original-byte digest.

    Raises
    ------
    FileNotFoundError
        If the project has no source manifest.
    ValueError
        If the file is unsafe, too large or not a valid manifest.

    """
    try:
        _regular_entry(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Missing {SOURCE_MANIFEST_FILE}; initialize explicitly."
        ) from error
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError("Unsafe source-manifest metadata file.")
        content = stream.read(_MAX_BYTES + 1)
    if len(content) > _MAX_BYTES:
        raise ValueError("Semantic source manifest exceeds the size limit.")
    try:
        data = json.loads(content.decode("utf-8"),
                          object_pairs_hook=unique_keys(path.name))
        manifest = parse_manifest(data)
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError(f"Invalid source manifest {path}: {error}") from error
    return SourceManifestSnapshot(manifest, sha256(content).hexdigest())


def _serialize(manifest: SourceManifest) -> str:
    """Validate and serialize canonical semantic state before publication.

    Parameters
    ----------
    manifest: SourceManifest
        Candidate state.

    Returns
    -------
    str
        Canonical UTF-8 JSON text ending in a newline.

    Raises
    ------
    ValueError
        If the state is invalid or exceeds the size limit.

    """
    data = manifest_data(manifest)
    parse_manifest(data)
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False) + "\n"
    if len(text.encode("utf-8")) > _MAX_BYTES:
        raise ValueError("Semantic source manifest exceeds the size limit.")
    return text


def _publish(
    path: Path, manifest: SourceManifest, *, create: bool = False,
) -> SourceManifestSnapshot:
    """Write a manifest and return what a reader of the file would get.

    Parameters
    ----------
    path: pathlib.Path
        Canonical manifest path.
    manifest: SourceManifest
        State in the order of the file, as ``reconcile_discovery`` returns it.
    create: bool, optional
        Refuse to replace a file. Defaults to ``False``.

    Returns
    -------
    SourceManifestSnapshot
        The state with the checksum of its text.

    """
    text = _serialize(manifest)
    if create:
        atomic_create_text(path, text)
    else:
        atomic_write_text(path, text)
    return SourceManifestSnapshot(
        manifest, sha256(text.encode("utf-8")).hexdigest(),
    )


def _current_project(project: QAProject) -> QAProject:
    """Refresh saved profile identity without constructing a model or catalog.

    Parameters
    ----------
    project: QAProject
        Opened project; its cached source path may be stale.

    Returns
    -------
    QAProject
        Current saved project profile and resolved directories.

    """
    from kilin.workspace import _source_records

    current = _read_project(project.root, require_registered_type=False)
    _source_records(current.root, allow_mirror=True)
    return current


def _binding(project: QAProject) -> SourceRoot:
    """Bind file identities after validating the canonical source directory.

    Parameters
    ----------
    project: QAProject
        Current or provisionally owned project.

    Returns
    -------
    SourceRoot
        Project-relative identity that survives moving the whole workspace.

    """
    validate_project_sources(project.root, project.source)
    return SourceRoot("project", "sources")


def _selected(project: QAProject) -> tuple[str, ...]:
    """Resolve the selected inventory without extracting source documents.

    Parameters
    ----------
    project: QAProject
        Current or provisionally owned project.

    Returns
    -------
    tuple[str, ...]
        Safe selected paths, including recorded explicit imports and versions.

    Raises
    ------
    ValueError
        If the scan is incomplete, or a selected path is repeated, linked,
        unsafe or missing.

    """
    from kilin.workspace import include_explicit_imports

    report = scan_repository(
        project.source, extensions=project.profile.extensions,
        max_file_bytes=project.profile.max_file_bytes,
        exclude_paths=source_scan_exclusions(project.root, project.source),
    )
    if report["complete"] is not True:
        raise ValueError("Incomplete source scan; cannot reconcile metadata.")
    report = include_explicit_imports(project, report)
    names = report["selected_files"]
    if len(names) > _MAX_FILES:
        raise ValueError(
            "Selected source inventory exceeds the manifest limit."
        )
    paths = tuple(sorted(canonical_path(name) for name in names))
    check_aliases(paths)
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate selected source paths.")
    root = project.source.resolve(strict=True)
    for name in paths:
        current = root
        for part in name.split("/"):
            current = current / part
            if is_linked(current):
                raise ValueError(f"Linked selected source: {name!r}.")
        if (not current.is_file()
                or not current.resolve(strict=True).is_relative_to(root)):
            raise ValueError(f"Unsafe or missing selected source: {name!r}.")
    return paths


def _retained_versions(
    project: QAProject, selected: tuple[str, ...],
) -> tuple[str, ...]:
    """Identify selected historical snapshots from managed provenance.

    Parameters
    ----------
    project: QAProject
        Current or provisional project.
    selected: tuple[str, ...]
        Complete authorized selection, including historical copies.

    Returns
    -------
    tuple[str, ...]
        Source-relative paths of selected retained versions.

    """
    from kilin.workspace import list_source_versions

    names = {Path(item["version"]).relative_to("sources").as_posix()
             for item in list_source_versions(project)}
    return tuple(sorted(names.intersection(selected)))


def _accepted(project: QAProject) -> AcceptedOrganization:
    """Capture today's installed type only during explicit acceptance.

    Parameters
    ----------
    project: QAProject
        Current or provisionally owned project.

    Returns
    -------
    AcceptedOrganization
        Declarations, exact origin and detector implementation identities.

    Raises
    ------
    ValueError
        If no installed project type with a version has this identifier.

    """
    type_id = project.profile.type_id
    info = project_type_catalog().get(type_id)
    if (info is None or not info.available or info.version is None
            or info.schema_version is None or info.sha256 is None):
        raise ValueError(
            f"Missing source-organization identity for {type_id}."
        )
    declaration = project_type(type_id).source_organization
    identity = OrganizationIdentity(
        type_id, info.version, info.schema_version, info.origin, info.sha256,
    )
    return AcceptedOrganization(
        identity, declaration, detector_versions(declaration),
    )


def _initial_manifest(
    project: QAProject, *, revision: int,
) -> tuple[SourceManifest, SourceDiscovery, tuple[str, ...]]:
    """Materialize accepted defaults for a complete initial inventory.

    Parameters
    ----------
    project: QAProject
        Current or provisionally owned project.
    revision: int
        Zero inside new creation; one for explicit existing initialization.

    Returns
    -------
    tuple[SourceManifest, SourceDiscovery, tuple[str, ...]]
        Initial semantic record, discovery outcome and selected paths.

    """
    accepted = _accepted(project)
    selected = _selected(project)
    files = tuple(SourceRole(path, accepted.declaration.default_role,
                             "default") for path in selected)
    manifest = SourceManifest(revision, _binding(project), accepted, files)
    manifest, discovery = reconcile_discovery(
        project.root, project.source, project.profile.max_file_bytes,
        manifest, selected, retained_versions=_retained_versions(
            project, selected),
    )
    return manifest, discovery, selected


def _initialize_during_creation(
    project: QAProject,
) -> SourceLifecycleResult:
    """Publish initial metadata while the exclusive creation claim is held.

    Parameters
    ----------
    project: QAProject
        Provisional project whose final source copies are already present.

    Returns
    -------
    SourceLifecycleResult
        Initial assignments and discovery, publishable after creation.

    """
    manifest, discovery, selected = _initial_manifest(project, revision=0)
    snapshot = _publish(
        project.root / SOURCE_MANIFEST_FILE, manifest, create=True,
    )
    return SourceLifecycleResult(
        _inspection(project, snapshot, selected), manifest.files,
        discovery, changed=True,
    )


@contextmanager
def _write_owner(path: Path) -> Iterator[None]:
    """Own the manifest with the same kind of lock as a saved chat.

    Parameters
    ----------
    path: pathlib.Path
        Canonical root semantic manifest path.

    Yields
    ------
    None
        Exclusive cooperating writer ownership.

    Raises
    ------
    SourceManifestConflict
        If another process owns the manifest.
    ValueError
        If the manifest or its lock is a link or no regular file.

    """
    _regular_entry(path, missing=True)
    owner = ConversationFileLock(path)
    _regular_entry(owner.lock_path, missing=True)
    try:
        with owner:
            _regular_entry(path, missing=True)
            _regular_entry(owner.lock_path)
            yield
    except ConversationLockedError as error:
        raise SourceManifestConflict(
            "Another writer owns the semantic source manifest."
        ) from error


def _notify(
    snapshot: SourceManifestSnapshot, before: SourceManifestSnapshot | None,
    trace: TraceSink | None,
    discovery: SourceDiscovery = SourceDiscovery(), *,
    event_type: str = _EVENT,
) -> SourceManifestResult:
    """Report committed state without treating a trace failure as rollback.

    Parameters
    ----------
    snapshot: SourceManifestSnapshot
        Committed semantic state.
    before: SourceManifestSnapshot | None
        Previous state, or None for explicit initialization.
    trace: TraceSink | None
        Optional caller-owned trace logger.
    discovery: SourceDiscovery, optional
        Automatic deltas and proposals for the completed preview.
    event_type: str, optional
        Distinguish explicit editing from lifecycle reconciliation.

    Returns
    -------
    SourceManifestResult
        Durable result with a diagnostic for notification failure.

    """
    error = None
    if trace is not None:
        try:
            trace.emit(event_type, component="source_organization", data={
                "previous_revision": (before.manifest.revision
                                      if before is not None else None),
                "previous_sha256": before.sha256 if before else None,
                "revision": snapshot.manifest.revision,
                "sha256": snapshot.sha256,
                "source_organization": manifest_data(snapshot.manifest),
            })
            if getattr(trace, "_closed", False) is True or getattr(
                trace, "_failed", False
            ) is True:
                error = "Trace logger is closed or incomplete."
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
    return SourceManifestResult(snapshot, True, error, discovery)


def initialize_source_manifest(
    project: QAProject, *, trace: TraceSink | None = None,
) -> SourceManifestResult:
    """Explicitly initialize missing semantic metadata for an open project.

    Parameters
    ----------
    project: QAProject
        Existing workspace. Its saved profile is refreshed before selection.
    trace: TraceSink | None, optional
        Caller-owned trace logger for the committed semantic change.

    Returns
    -------
    SourceManifestResult
        Initialized revision one, or the unchanged valid existing state.

    Raises
    ------
    ValueError
        Existing metadata is malformed or unsupported; never replace it.
    SourceManifestConflict
        A competing writer owns the metadata.

    """
    current = _current_project(project)
    path = current.root / SOURCE_MANIFEST_FILE
    with _write_owner(path):
        if path.exists():
            return SourceManifestResult(_read_manifest_file(path), False)
        current = _current_project(project)
        manifest, discovery, _ = _initial_manifest(current, revision=1)
        return _notify(
            _publish(path, manifest, create=True), None, trace, discovery,
        )


def read_source_manifest(project: QAProject) -> SourceManifestSnapshot:
    """Read accepted organization without scanning, adopting or writing.

    Parameters
    ----------
    project: QAProject
        Project containing the authoritative semantic manifest.

    Returns
    -------
    SourceManifestSnapshot
        Saved record and original-byte digest.

    """
    return _read_manifest_file(project.root / SOURCE_MANIFEST_FILE)


def _inspect(project: QAProject) -> SourceManifestInspection:
    """Combine structural state and current inventory without writing.

    Parameters
    ----------
    project: QAProject
        Current saved profile and resolved directories.

    Returns
    -------
    SourceManifestInspection
        Read-only resolved organization.

    """
    return _inspection(project, read_source_manifest(project),
                       _selected(project))


def _inspection(
    project: QAProject, snapshot: SourceManifestSnapshot,
    selected: tuple[str, ...], *,
    retained_versions: tuple[str, ...] | None = None,
    source_root: SourceRoot | None = None,
) -> SourceManifestInspection:
    """Resolve one snapshot against an already validated selection.

    Parameters
    ----------
    project: QAProject
        Current or provisional project.
    snapshot: SourceManifestSnapshot
        Exact saved or newly committed semantic metadata.
    selected: tuple[str, ...]
        Authoritative selected paths.
    retained_versions: tuple[str, ...] | None, optional
        Previously inspected historical copies; None reads provenance.
    source_root: SourceRoot | None, optional
        Previously inspected binding; None resolves the configured source.

    Returns
    -------
    SourceManifestInspection
        Active, pending, inactive and historical source identities.

    """
    manifest = snapshot.manifest
    binding = _binding(project) if source_root is None else source_root
    available = set(selected) if binding == manifest.source_root else set()
    roles = active_roles(manifest, available)
    relations = active_relations(manifest, available)
    active_file_set, active_relation_set = set(roles), set(relations)
    return SourceManifestInspection(
        snapshot, binding, selected, roles, relations,
        tuple(sorted(set(selected) - {item.path for item in roles})),
        tuple(item for item in manifest.files if item not in active_file_set),
        tuple(item for item in manifest.relations
              if item not in active_relation_set),
        (_retained_versions(project, selected) if retained_versions is None
         else retained_versions),
    )


def inspect_source_manifest(project: QAProject) -> SourceManifestInspection:
    """Inspect live availability under the saved vocabulary and binding.

    Parameters
    ----------
    project: QAProject
        Opened workspace; refresh its saved profile first.

    Returns
    -------
    SourceManifestInspection
        Active, pending and inactive records without reconciliation writes.

    """
    return _inspect(_current_project(project))


def _mapping(values: Mapping[str, str] | None) -> tuple[tuple[str, str], ...]:
    """Freeze and validate explicit vocabulary mappings.

    Parameters
    ----------
    values: Mapping[str, str] | None
        Old-to-new role or relation identifiers.

    Returns
    -------
    tuple[tuple[str, str], ...]
        Immutable sorted mappings.

    Raises
    ------
    ValueError
        If a value is no mapping, or has invalid identifiers.

    """
    if values is None:
        return ()
    if not isinstance(values, Mapping):
        raise ValueError("Vocabulary mappings must be mappings.")
    return tuple(sorted((_identifier(a, "Old identifier"),
                         _identifier(b, "New identifier"))
                        for a, b in values.items()))


def _change_settings(
    manifest: SourceManifest, accepted: AcceptedOrganization,
    role_mapping: tuple[tuple[str, str], ...],
    relation_mapping: tuple[tuple[str, str], ...],
) -> SourceManifest:
    """Adopt explicit settings without silently reinterpreting used records.

    Parameters
    ----------
    manifest: SourceManifest
        Existing accepted state, including inactive records.
    accepted: AcceptedOrganization
        Proposed vocabulary and provenance.
    role_mapping: tuple[tuple[str, str], ...]
        Explicit mappings for incompatible used roles.
    relation_mapping: tuple[tuple[str, str], ...]
        Explicit mappings for incompatible used relations or behaviors.

    Returns
    -------
    SourceManifest
        Proposed settings with all old assignments and links accounted for.

    Raises
    ------
    ValueError
        If a role or relation in use is not mapped, a mapping names an unknown
        one, or an automatic link would change its rule.

    """
    old = manifest.organization.declaration
    new = accepted.declaration
    roles, kinds = dict(role_mapping), dict(relation_mapping)
    old_kinds = {r.id: r.behavior for r in old.relation_types}
    new_kinds = {r.id: r.behavior for r in new.relation_types}
    used_roles = {item.role for item in manifest.files}
    if not set(roles) <= set(old.roles) | used_roles:
        raise ValueError("Role mapping has unknown source roles.")
    if not set(roles.values()) <= set(new.roles):
        raise ValueError("Role mapping has undeclared destination roles.")
    if not set(kinds.values()) <= set(new_kinds):
        raise ValueError("Relation mapping has undeclared destinations.")
    files = []
    for item in manifest.files:
        role = roles.get(item.role, item.role)
        if role not in new.roles or (
            item.role not in old.roles and item.role not in roles
        ):
            raise ValueError(f"Map or resolve used role {item.role!r} first.")
        files.append(replace(item, role=role))
    keys = {r.key for r in manifest.relations} | set(
        manifest.suppressed_automatic
    )
    if not set(kinds) <= set(old_kinds) | {key.type for key in keys}:
        raise ValueError("Relation mapping has unknown source relations.")
    remapped = {}
    for key in keys:
        kind = kinds.get(key.type, key.type)
        if (kind not in new_kinds or (key.type not in kinds
                and old_kinds.get(key.type) != new_kinds.get(kind))):
            raise ValueError(f"Map or resolve used relation {key.type!r}.")
        remapped[key] = relation_key(
            key.source, key.target, kind, new, normalize=True,
        )
    # Changing a rule identity or relation still requires explicit
    # resolution of its edges. Version-only adoption previews new deltas.
    old_rules = {r.id: r for r in old.automatic_rules}
    new_rules = {r.id: r for r in new.automatic_rules}
    for item in manifest.relations:
        if item.origin != "rule":
            continue
        rule = old_rules.get(item.rule)
        if (rule is None or rule != new_rules.get(item.rule)
                or remapped[item.key] != item.key):
            raise ValueError("Resolve existing automatic edges before "
                             "changing their detector or rule.")
    return replace(
        manifest, organization=accepted, files=tuple(files),
        relations=tuple(replace(r, key=remapped[r.key])
                        for r in manifest.relations),
        suppressed_automatic=tuple(remapped[k]
                                   for k in manifest.suppressed_automatic),
    )


def _propose(
    manifest: SourceManifest, selected: tuple[str, ...], binding: SourceRoot,
    edits: tuple[SourceManifestEdit, ...],
) -> SourceManifest:
    """Reconcile selection and apply explicit edits as one proposed state.

    Parameters
    ----------
    manifest: SourceManifest
        Saved state with any explicitly accepted vocabulary changes.
    selected: tuple[str, ...]
        Complete current source selection.
    binding: SourceRoot
        Current configured root identity.
    edits: tuple[SourceManifestEdit, ...]
        Ordered explicit edits; validation of graph cycles occurs at the end.

    Returns
    -------
    SourceManifest
        Candidate state without an incremented revision.

    Raises
    ------
    SourceManifestConflict
        If the saved root is not the ``sources`` folder of the project.
    ValueError
        If an edit is unknown, names a file that is not selected or not active,
        or uses an undeclared role or relation.

    """
    declaration = manifest.organization.declaration
    files = {r.path: r for r in manifest.files}
    links = {r.key: r for r in manifest.relations}
    suppressed = set(manifest.suppressed_automatic)
    unresolved = {r.path: r for r in manifest.unresolved}
    available = set(selected)
    if binding != manifest.source_root:
        raise SourceManifestConflict(
            "Source root does not match the project sources directory."
        )
    for path in files.keys() - available:
        unresolved.setdefault(path, UnresolvedSource(path, "removed"))
    # A structurally inspectable orphan edge must not become active merely
    # because its formerly unassigned endpoint appears in a later scan.
    orphan_endpoints = {
        path for key in (*links, *suppressed)
        for path in (key.source, key.target) if path not in files
    }
    for path in selected:
        files.setdefault(path, SourceRole(path, declaration.default_role,
                                          "default"))
        if path in orphan_endpoints:
            unresolved[path] = UnresolvedSource(path, "missing_assignment")
    check_aliases((*files, *available))
    if len(edits) > _MAX_LINKS:
        raise ValueError("Too many source-manifest edits in one batch.")
    for edit in edits:
        if type(edit) in (RoleEdit, ResolveSourceEdit):
            path = canonical_path(edit.path)
            if path not in available:
                raise ValueError(f"Source is not selected: {path!r}.")
            if isinstance(edit, ResolveSourceEdit):
                if type(edit.restore) is not bool:
                    raise ValueError("Restore flag must be a boolean.")
                if path not in unresolved:
                    raise ValueError(f"Source is not unresolved: {path!r}.")
                if edit.restore:
                    if files[path].role not in declaration.roles:
                        raise ValueError("Map or reset the old role first.")
                else:
                    files[path] = SourceRole(path, declaration.default_role,
                                             "default")
                    links = {k: r for k, r in links.items()
                             if path not in (k.source, k.target)}
                del unresolved[path]
                continue
            if path in unresolved:
                raise ValueError(f"Resolve retained source {path!r} first.")
            role = declaration.default_role if edit.role is None else edit.role
            if role not in declaration.roles:
                raise ValueError(f"Undeclared role {role!r}.")
            origin = "default" if edit.role is None else "user"
            files[path] = SourceRole(path, role, origin)
        elif type(edit) is RelationEdit:
            key = relation_key(edit.source, edit.target, edit.relation,
                               declaration, normalize=True)
            if edit.action == "link":
                if key.type not in declaration.relation_ids:
                    raise ValueError(f"Undeclared relation {key.type!r}.")
                if any(p not in available or p in unresolved
                       or files[p].role not in declaration.roles
                       for p in (key.source, key.target)):
                    raise ValueError("Link endpoints must be active sources.")
                links[key] = SourceRelation(key, "user")
            elif edit.action == "unlink":
                if key in links:
                    del links[key]
                    suppressed.add(key)
            elif edit.action == "restore_suppression":
                suppressed.discard(key)
            else:
                raise ValueError(f"Unknown relation edit {edit.action!r}.")
        else:
            raise ValueError("Unknown source-manifest edit record.")
    return replace(
        manifest, files=tuple(files.values()),
        relations=tuple(links.values()),
        suppressed_automatic=tuple(suppressed),
        unresolved=tuple(unresolved.values()),
    )


def _preview(
    current: QAProject, edits: tuple[SourceManifestEdit, ...], *,
    organization: SourceOrganization | None, adopt_type_defaults: bool,
    role_mapping: tuple[tuple[str, str], ...],
    relation_mapping: tuple[tuple[str, str], ...],
    adopt_detector_versions: bool = False,
    before: SourceManifestInspection | None = None,
) -> SourceManifestPreview:
    """Build one deterministic proposal against a freshly resolved project.

    Parameters
    ----------
    current: QAProject
        Current project profile and resolved directories.
    edits: tuple[SourceManifestEdit, ...]
        Explicit semantic edits.
    organization: SourceOrganization | None
        Optional project-local replacement declaration.
    adopt_type_defaults: bool
        Whether to explicitly accept the current installed type defaults.
    role_mapping: tuple[tuple[str, str], ...]
        Explicit resolutions for used roles.
    relation_mapping: tuple[tuple[str, str], ...]
        Explicit resolutions for used relations.
    adopt_detector_versions: bool, optional
        Explicitly accept installed detector identities.
    before: SourceManifestInspection | None, optional
        Already inspected inventory under the held writer lease.

    Returns
    -------
    SourceManifestPreview
        Reproducible proposal, not a write.

    Raises
    ------
    SourceManifestConflict
        If the saved root is not the ``sources`` folder of the project.
    ValueError
        If options contradict each other, an edit is invalid, or the result
        breaks a rule of the graph.

    """
    if any(type(flag) is not bool for flag in (
        adopt_type_defaults, adopt_detector_versions,
    )):
        raise ValueError("Adoption flags must be booleans.")
    if organization is not None and (
        adopt_type_defaults or type(organization) is not SourceOrganization
    ):
        raise ValueError("Specify either local settings or type adoption.")
    if (role_mapping or relation_mapping) and not (
        organization is not None or adopt_type_defaults
    ):
        raise ValueError("Mappings require an explicit settings change.")
    if before is None:
        before = _inspect(current)
    saved = before.snapshot.manifest
    manifest = saved
    if adopt_type_defaults or organization is not None:
        accepted = _accepted(current) if adopt_type_defaults else replace(
            saved.organization, declaration=organization,
            detector_versions=tuple(
                (name, dict(saved.organization.detector_versions).get(
                    name, version))
                for name, version in detector_versions(organization)
            ),
        )
        manifest = _change_settings(manifest, accepted, role_mapping,
                                    relation_mapping)
        # A mapping that merges edge identities must not silently lose a
        # record when the batch constructs its dictionaries.
        keys = [r.key for r in manifest.relations]
        if (len(keys) != len(set(keys))
                or len(manifest.suppressed_automatic)
                != len(set(manifest.suppressed_automatic))):
            raise ValueError("Relation mapping merges stored identities.")
    if adopt_detector_versions:
        accepted = manifest.organization
        manifest = replace(manifest, organization=replace(
            accepted, detector_versions=detector_versions(
                accepted.declaration),
        ))
    after = _propose(manifest, before.selected, before.source_root, edits)
    after, discovery = reconcile_discovery(
        current.root, current.source, current.profile.max_file_bytes,
        after, before.selected, retained_versions=before.retained_versions,
    )
    # An implementation upgrade cannot certify retained active automatic
    # links whose referring document could not be inspected.
    old_versions = dict(saved.organization.detector_versions)
    changed_detectors = {
        name for name, version in after.organization.detector_versions
        if name in old_versions and old_versions[name] != version
    }
    changed_rules = {r.id for r in after.organization.declaration
                     .automatic_rules if r.detector in changed_detectors}
    unreadable = {(d.rule, d.target) for d in discovery.diagnostics
                  if d.reason == "source_unavailable"}
    if any(item.origin == "rule" and item.rule in changed_rules
           and (item.rule, item.key.target) in unreadable
           for item in active_relations(after, set(before.selected))):
        raise ValueError("Cannot adopt detector with unreadable active links.")
    if after != saved:
        after = replace(after, revision=saved.revision + 1)
    _serialize(after)
    return SourceManifestPreview(
        current.root, before, after, edits, organization, adopt_type_defaults,
        role_mapping, relation_mapping, adopt_detector_versions,
        discovery,
    )


def preview_source_manifest(
    project: QAProject, edits: Sequence[SourceManifestEdit] = (), *,
    organization: SourceOrganization | None = None,
    adopt_type_defaults: bool = False,
    role_mapping: Mapping[str, str] | None = None,
    relation_mapping: Mapping[str, str] | None = None,
    adopt_detector_versions: bool = False,
) -> SourceManifestPreview:
    """Preview an atomic batch, reconciliation or explicit settings change.

    Parameters
    ----------
    project: QAProject
        Opened workspace. The saved profile is refreshed before scanning.
    edits: Sequence[SourceManifestEdit], optional
        Explicit role, link, unlink, suppression or orphan resolution edits.
        An empty sequence previews inventory and discovery reconciliation.
    organization: SourceOrganization | None, optional
        Explicit project-local vocabulary and discovery settings.
    adopt_type_defaults: bool, optional
        Adopt current installed type defaults, identity and detectors.
    role_mapping: Mapping[str, str] | None, optional
        Explicit old-to-new roles when changing the accepted vocabulary.
    relation_mapping: Mapping[str, str] | None, optional
        Explicit old-to-new relation IDs. Include an identity mapping to
        explicitly accept a changed behavior.
    adopt_detector_versions: bool, optional
        Accept installed detector versions without changing the saved type
        declarations. Automatic edge changes are included in the preview.

    Returns
    -------
    SourceManifestPreview
        Candidate state and exact saved-state preconditions. No writes occur.

    """
    return _preview(
        _current_project(project), tuple(edits), organization=organization,
        adopt_type_defaults=adopt_type_defaults,
        adopt_detector_versions=adopt_detector_versions,
        role_mapping=_mapping(role_mapping),
        relation_mapping=_mapping(relation_mapping),
    )


def apply_source_manifest(
    project: QAProject, preview: SourceManifestPreview, *,
    trace: TraceSink | None = None,
) -> SourceManifestResult:
    """Revalidate a preview under writer ownership and atomically publish it.

    Parameters
    ----------
    project: QAProject
        Same workspace used for preview.
    preview: SourceManifestPreview
        Previously inspected proposal; exact revision, bytes, root and
        selection must still agree with the live workspace.
    trace: TraceSink | None, optional
        Caller-owned trace logger. Notification happens after publication.

    Returns
    -------
    SourceManifestResult
        Committed or unchanged state; a trace failure does not roll it back.

    Raises
    ------
    SourceManifestConflict
        Another writer owns the file or the preview no longer agrees.
    ValueError
        Invalid or unsupported metadata, preserved without modification.

    """
    if type(preview) is not SourceManifestPreview:
        raise ValueError("Expected a source-manifest preview.")
    current = _current_project(project)
    if current.root != preview.project_root:
        raise SourceManifestConflict("Preview belongs to another workspace.")
    path = current.root / SOURCE_MANIFEST_FILE
    with _write_owner(path):
        before = _read_manifest_file(path)
        if before != preview.before.snapshot:
            raise SourceManifestConflict(
                "Source manifest changed; preview again."
            )
        current = _current_project(project)
        # Check root and inventory before evaluating commands against a
        # changed source selection, so stale proposals report a conflict.
        inspected = _inspect(current)
        if inspected != preview.before:
            raise SourceManifestConflict(
                "Source selection changed; preview again."
            )
        updated = _preview(
            current, preview.edits, organization=preview.organization,
            adopt_type_defaults=preview.adopt_type_defaults,
            role_mapping=preview.role_mapping,
            relation_mapping=preview.relation_mapping,
            adopt_detector_versions=preview.adopt_detector_versions,
            before=inspected,
        )
        if updated != preview:
            raise SourceManifestConflict(
                "Source preview changed; preview again."
            )
        return _commit_preview(path, updated, trace)


def _commit_preview(
    path: Path, preview: SourceManifestPreview, trace: TraceSink | None,
    *, event_type: str = _EVENT,
) -> SourceManifestResult:
    """Publish a validated preview under the caller's writer lease.

    Parameters
    ----------
    path: pathlib.Path
        Canonical manifest path.
    preview: SourceManifestPreview
        Proposal validated under the current writer lease.
    trace: TraceSink | None
        Caller-owned notification sink.
    event_type: str, optional
        Semantic edit or lifecycle reconciliation event.

    Returns
    -------
    SourceManifestResult
        Durable outcome, including any notification failure.

    Raises
    ------
    SourceManifestConflict
        If the manifest, the selection or the links found are no longer those
        of the preview.

    """
    before = preview.before.snapshot
    if not preview.changed:
        return SourceManifestResult(before, False, discovery=preview.discovery)
    # Protect against exact-byte changes made by noncooperating writers.
    if _read_manifest_file(path) != before:
        raise SourceManifestConflict("Source manifest changed; preview again.")
    return _notify(_publish(path, preview.after), before, trace,
                   preview.discovery, event_type=event_type)


def refresh_source_manifest(
    project: QAProject, *, trace: TraceSink | None = None,
) -> SourceLifecycleResult:
    """Reconcile selected sources under the saved organization settings.

    Parameters
    ----------
    project: QAProject
        Workspace after physical changes, or an explicit source refresh.
    trace: TraceSink | None, optional
        Caller-owned notification sink.

    Returns
    -------
    SourceLifecycleResult
        One batch outcome, or an actionable error when reconciliation is
        unsafe. Missing metadata requires explicit initialization; source
        roots outside ``sources`` are rejected. No defaults are adopted.

    Notes
    -----
    This operation never embeds sources, loads a model or edits source bytes.
    A failed reconciliation never repairs malformed metadata or implies that
    an earlier physical operation was rolled back.

    """
    inspected = None
    try:
        current = _current_project(project)
        path = current.root / SOURCE_MANIFEST_FILE
        # Do not create even a lock sidecar for missing semantic metadata.
        _regular_entry(path)
        with _write_owner(path):
            current = _current_project(project)
            inspected = _inspect(current)
            preview = _preview(
                current, (), organization=None, adopt_type_defaults=False,
                role_mapping=(), relation_mapping=(),
                before=inspected,
            )
            # Source operations do not share the semantic writer lease.
            # A changed selection or profile must be reconciled afresh.
            if preview.changed and _inspect(_current_project(current)) != (
                inspected
            ):
                raise SourceManifestConflict(
                    "Source selection changed; refresh again."
                )
            result = _commit_preview(
                path, preview, trace, event_type=_LIFECYCLE_EVENT,
            )
            previous = {item.path for item in
                        inspected.snapshot.manifest.files}
            added = tuple(item for item in result.snapshot.manifest.files
                          if item.path not in previous)
            return SourceLifecycleResult(
                _inspection(current, result.snapshot, inspected.selected,
                            retained_versions=inspected.retained_versions,
                            source_root=inspected.source_root),
                added, result.discovery, result.changed,
                trace_error=result.trace_error,
            )
    except (OSError, ValueError, SourceManifestConflict) as error:
        message = f"{type(error).__name__}: {error}"
        if isinstance(error, FileNotFoundError):
            message += "; initialize missing source metadata explicitly."
        return SourceLifecycleResult(inspection=inspected, error=message)


def _report_lifecycle(
    result: SourceLifecycleResult,
    callback: Callable[[SourceLifecycleResult], None] | None,
) -> None:
    """Deliver a committed result after releasing writer ownership.

    Parameters
    ----------
    result: SourceLifecycleResult
        Outcome, including any semantic or notification failure.
    callback: Callable[[SourceLifecycleResult], None] | None
        Optional adapter observer. Without an observer, report failures as
        warnings instead of silently treating physical success as complete.

    """
    if callback is not None:
        try:
            callback(result)
        except Exception as error:
            error.add_note("Source operations already completed; "
                           "notification failure did not roll them back.")
            raise
    elif result.error or result.trace_error:
        warnings.warn(
            "Source organization refresh: "
            f"{result.error or result.trace_error}",
            RuntimeWarning, stacklevel=3,
        )


@contextmanager
def _reconcile_source_operation(
    project: QAProject, trace: TraceSink | None = None,
    callback: Callable[[SourceLifecycleResult], None] | None = None,
) -> Iterator[None]:
    """Reconcile actual files after a possibly partial physical operation.

    Parameters
    ----------
    project: QAProject
        Project whose source inventory may change.
    trace: TraceSink | None, optional
        Caller-owned notification sink.
    callback: Callable[[SourceLifecycleResult], None] | None, optional
        Adapter observer, called after reconciliation and outside ownership.

    Yields
    ------
    None
        Physical operation, including its provenance updates.

    Raises
    ------
    TypeError
        If the observer is not callable.

    """
    if callback is not None and not callable(callback):
        raise TypeError("on_organization must be callable or None.")
    try:
        yield
    except BaseException as error:
        # Neither a semantic nor an observer failure may hide the original
        # copying/deletion error or claim that completed copies rolled back.
        try:
            result = refresh_source_manifest(project, trace=trace)
            if result.error or result.trace_error:
                error.add_note("Source organization refresh: "
                               f"{result.error or result.trace_error}")
            _report_lifecycle(result, callback)
        except BaseException as failure:
            error.add_note(f"Source organization refresh failed: {failure!r}")
        raise
    else:
        _report_lifecycle(refresh_source_manifest(project, trace=trace),
                          callback)
