"""Resolve immutable operation views of accepted source organization.

Physical identities remain distinct from logical anchors. The resolver uses
one inspected manifest and one captured physical generation without reading
source bytes, scanning directories or consulting installed project types.

Key Features
------------
- Explicit project, preferred and restricted scopes, including empty ones.
- Separate target, candidate, evidence and lookup membership.
- One-hop groups, shared dependencies and unavailable-member diagnostics.
- Captured policy and generation identity, with verified raw-file reads.

Module Structure
----------------
- ``SourceScope`` and ``SourcePolicy``: operation selection declarations.
- ``SourceFileState`` and ``SourceInventory``: captured physical identities.
- ``SourceOperation`` and ``SourceView``: immutable operation resolution.
- ``SourceGroup`` and ``UnavailableMember``: anchor-centered membership.
- ``capture_source_inventory`` and ``resolve_source_view``: pure services.
- ``validate_source_view`` and ``read_source_bytes``: consistency checks.
- ``validate_source_policy``: accepted-vocabulary validation.
- ``SourceViewConflict``: the sources are not those of the view any more.

Examples
--------
>>> from pathlib import Path
>>> from kilin.source_views import SourceScope, SourcePolicy
>>> scope = SourceScope("restricted", (Path("paper.pdf"),))
>>> policy = SourcePolicy(related_evidence=("supplement_to",))
>>> scope.mode
'restricted'

"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Literal, TypeAlias

from kilin._source_access import selected_source_file
from kilin._source_manifest import (
    SourceRoot, active_relations, active_roles, canonical_path, check_aliases,
    root_binding,
)
from kilin.source_eligibility import document_candidate
from kilin.source_organization import SourceOrganization, _identifier

if TYPE_CHECKING:
    from kilin.source_manifest import SourceManifestInspection

__all__ = [
    "ScopeMode", "SourcePurpose", "SourceScope", "SourcePolicy",
    "SourceFileState", "SourceInventory", "SourceOperation", "SourceView",
    "SourceGroup", "UnavailableMember", "SourceViewConflict",
    "capture_source_inventory", "resolve_source_view",
    "validate_source_view", "validate_source_policy", "read_source_bytes",
]

ScopeMode: TypeAlias = Literal["project", "preferred", "restricted"]
SourcePurpose: TypeAlias = Literal["document", "lookup", "raw"]


class SourceViewConflict(RuntimeError):
    """An operation's captured organization or physical identity changed."""


def _paths(values: tuple[Path, ...], where: str) -> None:
    """Validate an immutable sequence of distinct portable paths.

    Parameters
    ----------
    values: tuple[pathlib.Path, ...]
        Source-relative operands or members.
    where: str
        Diagnostic location.

    Raises
    ------
    ValueError
        If the value is no tuple of canonical paths, or a path is repeated.

    """
    if type(values) is not tuple or any(
        not isinstance(path, Path) for path in values
    ):
        raise ValueError(f"{where} requires a tuple of relative paths.")
    names = tuple(canonical_path(path.as_posix()) for path in values)
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate paths in {where}.")
    check_aliases(names)


def _ids(values: tuple[str, ...], where: str) -> None:
    """Check a unique immutable sequence of policy identifiers.

    Parameters
    ----------
    values: tuple[str, ...]
        Role or relation identifiers.
    where: str
        Diagnostic location.

    Raises
    ------
    ValueError
        If the value is no tuple of identifiers, or one is repeated.

    """
    if type(values) is not tuple:
        raise ValueError(f"{where} requires a tuple of identifiers.")
    for value in values:
        _identifier(value, where)
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate identifiers in {where}.")


def _digest(value: str, where: str) -> None:
    """Require an exact lowercase SHA-256 identity.

    Parameters
    ----------
    value: str
        Candidate hexadecimal digest.
    where: str
        Diagnostic location.

    Raises
    ------
    ValueError
        If the value is no lowercase SHA-256.

    """
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{where} requires a SHA-256 digest.")


@dataclass(frozen=True, slots=True)
class SourceScope:
    """Explicit operation scope, separate from comparison and grouping.

    Attributes
    ----------
    mode: ScopeMode
        Project-wide, preferred anchors, or restricted anchors.
    paths: tuple[pathlib.Path, ...]
        Ordered explicit operands. Restricted empty means no sources;
        preferred requires at least one operand; project has none.

    """

    mode: ScopeMode = "project"
    paths: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        """Reject contradictory scope declarations and unsafe operands."""
        if self.mode not in ("project", "preferred", "restricted"):
            raise ValueError("Unknown source scope mode.")
        _paths(self.paths, "Source scope")
        if self.mode == "project" and self.paths:
            raise ValueError("Project-wide scope cannot have operands.")
        if self.mode == "preferred" and not self.paths:
            raise ValueError("Preferred scope requires operands.")


@dataclass(frozen=True, slots=True)
class SourcePolicy:
    """Declarative operation policy interpreted under accepted vocabulary.

    Attributes
    ----------
    purpose: SourcePurpose
        Document discovery/support, explicit lookup, or raw-file access.
        Lookup and raw purposes permit selected physical bibliography,
        dependent and historical paths without classifying them as papers.
    target_roles: tuple[str, ...] | None
        Eligible anchor roles, unrestricted when None. An empty tuple
        permits no roles. Explicit document targets must be independent.
    candidate_roles: tuple[str, ...] | None
        Role filter for independent document candidates; None inherits the
        target role filter. Explicit filters may differ from target roles.
    evidence_roles: tuple[str, ...] | None
        Role filter for related evidence members, not anchor selection.
    lookup_roles: tuple[str, ...] | None
        Role filter for related lookup members, not anchor selection.
    related_evidence: tuple[str, ...]
        Relation types permitted for one-hop supporting evidence.
    related_lookup: tuple[str, ...]
        Relation types permitted for one-hop lookup.
    grouped: bool
        Opt into logical-group quotas/ranking when supported by the host.
        Relationship expansion is independent of this setting.

    """

    purpose: SourcePurpose = "document"
    target_roles: tuple[str, ...] | None = None
    candidate_roles: tuple[str, ...] | None = None
    evidence_roles: tuple[str, ...] | None = None
    lookup_roles: tuple[str, ...] | None = None
    related_evidence: tuple[str, ...] = ()
    related_lookup: tuple[str, ...] = ()
    grouped: bool = False

    def __post_init__(self) -> None:
        """Validate syntax before checking the accepted project vocabulary."""
        if self.purpose not in ("document", "lookup", "raw"):
            raise ValueError("Unknown source purpose.")
        for name in ("target_roles", "candidate_roles", "evidence_roles",
                     "lookup_roles"):
            values = getattr(self, name)
            if values is not None:
                _ids(values, name)
        _ids(self.related_evidence, "related_evidence")
        _ids(self.related_lookup, "related_lookup")
        if type(self.grouped) is not bool:
            raise ValueError("grouped must be boolean.")
        if self.grouped and self.purpose != "document":
            raise ValueError("Grouping requires document purpose.")


@dataclass(frozen=True, slots=True)
class SourceFileState:
    """One selected physical source's captured index identity.

    Attributes
    ----------
    path: pathlib.Path
        Selected source-relative path, never a synthetic parent identity.
    sha256: str | None
        Content digest from the captured physical state; None when no
        content identity was recorded for this selected file.
    indexed: bool
        Whether this generation contains original passages for the file.

    """

    path: Path
    sha256: str | None = None
    indexed: bool = False

    def __post_init__(self) -> None:
        """Reject unsafe paths and indexed files without content identity."""
        _paths((self.path,), "Source file")
        if self.sha256 is not None:
            _digest(self.sha256, "Source file")
        if type(self.indexed) is not bool or (
            self.indexed and self.sha256 is None
        ):
            raise ValueError("Indexed files require a content digest.")


@dataclass(frozen=True, slots=True)
class SourceInventory:
    """Physical selection and index-generation identity captured together.

    Attributes
    ----------
    files: tuple[SourceFileState, ...]
        Every selected physical file, including those without passages.
    index_generation: str
        Digest identifying the host's captured index generation, including
        applicable indexing configuration. Not a semantic manifest digest.

    """

    files: tuple[SourceFileState, ...]
    index_generation: str

    def __post_init__(self) -> None:
        """Require a canonical immutable inventory and generation digest."""
        if type(self.files) is not tuple or any(
            type(item) is not SourceFileState for item in self.files
        ):
            raise ValueError("files requires a tuple of SourceFileState.")
        _paths(tuple(item.path for item in self.files), "Source inventory")
        _digest(self.index_generation, "Index generation")
        object.__setattr__(self, "files", tuple(sorted(
            self.files, key=lambda item: item.path.as_posix(),
        )))

    @property
    def generation(self) -> str:
        """Return a stable digest of selection, contents and index identity."""
        data = [self.index_generation, [
            [item.path.as_posix(), item.sha256, item.indexed]
            for item in self.files
        ]]
        return sha256(json.dumps(data, separators=(",", ":"))
                      .encode("utf-8")).hexdigest()

    @property
    def selected(self) -> tuple[Path, ...]:
        """Return all selected physical paths in canonical order."""
        return tuple(item.path for item in self.files)


@dataclass(frozen=True, slots=True)
class SourceOperation:
    """Frozen semantic and physical generation for one operation.

    Attributes
    ----------
    revision: int
        Accepted semantic revision.
    manifest_sha256: str
        Exact saved semantic-manifest digest.
    source_root: SourceRoot
        Accepted portable or external source binding.
    inventory: SourceInventory
        Physical identities captured independently of semantic state.
    policy: SourcePolicy
        Effective task policy checked against the accepted vocabulary.
    scope: SourceScope
        Explicit target operands and scope mode.
    retained_versions: tuple[pathlib.Path, ...]
        Captured historical identities, independent of the semantic digest.

    """

    revision: int
    manifest_sha256: str
    source_root: SourceRoot
    inventory: SourceInventory
    policy: SourcePolicy
    scope: SourceScope
    retained_versions: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        """Reject invalid operation identities and mutable declarations."""
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("Invalid semantic revision.")
        _digest(self.manifest_sha256, "Semantic manifest")
        if (type(self.source_root) is not SourceRoot
                or type(self.inventory) is not SourceInventory
                or type(self.policy) is not SourcePolicy
                or type(self.scope) is not SourceScope):
            raise ValueError("Invalid source-operation declaration.")
        root_binding({"base": self.source_root.base,
                      "path": self.source_root.path})
        _paths(self.retained_versions, "Retained versions")
        selected = {path.as_posix() for path in self.inventory.selected}
        if not {p.as_posix() for p in self.retained_versions} <= selected:
            raise ValueError("Retained versions must be selected.")
        if not {path.as_posix() for path in self.scope.paths} <= selected:
            raise ValueError("Source scope contains unselected operands.")

    @property
    def selected_generation(self) -> str:
        """Return the physical generation identity for this operation."""
        return self.inventory.generation


@dataclass(frozen=True, slots=True)
class UnavailableMember:
    """One unavailable physical member, with the reason for omission.

    Attributes
    ----------
    path: pathlib.Path
        Selected but unreadable, or inactive recorded source-relative path.
    reason: str
        Unselected, unresolved, unindexed, or raw_unavailable.

    """

    path: Path
    reason: str

    def __post_init__(self) -> None:
        """Validate member identity and diagnostic category."""
        _paths((self.path,), "Unavailable member")
        if self.reason not in (
            "unselected", "unresolved", "unindexed", "raw_unavailable",
        ):
            raise ValueError("Unknown unavailable-member reason.")


@dataclass(frozen=True, slots=True)
class SourceGroup:
    """One anchor's physical membership, not a merged document or index.

    Attributes
    ----------
    anchor: pathlib.Path
        Independent document or explicit physical lookup target.
    evidence: tuple[pathlib.Path, ...]
        Selected scientific-support members, including the anchor for
        document purpose. May include files without indexed text.
    lookup: tuple[pathlib.Path, ...]
        Selected lookup members; never scientific support merely by being
        linked. The anchor belongs here for lookup/raw purpose.
    unavailable: tuple[UnavailableMember, ...]
        Missing, unresolved or unreadable members, with explicit reasons.

    """

    anchor: Path
    evidence: tuple[Path, ...]
    lookup: tuple[Path, ...]
    unavailable: tuple[UnavailableMember, ...] = ()

    def __post_init__(self) -> None:
        """Require distinct physical identities and immutable diagnostics."""
        _paths((self.anchor,), "Group anchor")
        _paths(self.evidence, "Evidence members")
        _paths(self.lookup, "Lookup members")
        names = {p.as_posix() for p in (*self.evidence, *self.lookup)}
        check_aliases((*names, self.anchor.as_posix()))
        if self.anchor.as_posix() not in names:
            raise ValueError("Group membership must include its anchor.")
        if any(not document_candidate(path) for path in self.evidence):
            raise ValueError("Bibliographies cannot be scientific evidence.")
        if type(self.unavailable) is not tuple or any(
            type(item) is not UnavailableMember for item in self.unavailable
        ) or len(set(self.unavailable)) != len(self.unavailable):
            raise ValueError("Invalid unavailable members.")


@dataclass(frozen=True, slots=True)
class SourceView:
    """Exact operation membership and immutable generation identity.

    Attributes
    ----------
    operation: SourceOperation
        Shared snapshot for all services within this operation.
    targets: tuple[pathlib.Path, ...]
        Explicit operands, or eligible anchors for project-wide selection.
    candidates: tuple[pathlib.Path, ...]
        Eligible independent document candidates inside the operation scope.
    groups: tuple[SourceGroup, ...]
        One group for each target/candidate, never transitively merged.

    """

    operation: SourceOperation
    targets: tuple[Path, ...]
    candidates: tuple[Path, ...]
    groups: tuple[SourceGroup, ...]

    def __post_init__(self) -> None:
        """Check that every usable member belongs to the frozen selection."""
        if type(self.operation) is not SourceOperation:
            raise ValueError("SourceView requires a SourceOperation.")
        _paths(self.targets, "Targets")
        _paths(self.candidates, "Candidates")
        if type(self.groups) is not tuple or any(
            type(group) is not SourceGroup for group in self.groups
        ):
            raise ValueError("groups requires a tuple of SourceGroup.")
        anchors = tuple(dict.fromkeys((*self.targets, *self.candidates)))
        if tuple(group.anchor for group in self.groups) != anchors:
            raise ValueError("Source groups must match ordered anchors.")
        selected = {p.as_posix() for p in self.operation.inventory.selected}
        scope = self.operation.scope
        if scope.mode == "restricted" and (
            tuple(p.as_posix() for p in self.targets)
            != tuple(p.as_posix() for p in scope.paths)
            or not {p.as_posix() for p in self.candidates} <= {
                p.as_posix() for p in scope.paths
            }
        ):
            raise ValueError("Group anchors exceed the restricted scope.")
        if scope.mode == "preferred" and not {
            p.as_posix() for p in scope.paths
        } <= {p.as_posix() for p in self.targets}:
            raise ValueError("Preferred operands must remain targets.")
        if any(not {p.as_posix() for p in (*group.evidence, *group.lookup)}
               <= selected for group in self.groups):
            raise ValueError("Group includes an unselected source.")

    @property
    def evidence(self) -> tuple[Path, ...]:
        """Return deduplicated selected evidence members in group order."""
        return tuple(dict.fromkeys(path for group in self.groups
                                   for path in group.evidence))

    @property
    def lookup(self) -> tuple[Path, ...]:
        """Return deduplicated selected lookup members in group order."""
        return tuple(dict.fromkeys(path for group in self.groups
                                   for path in group.lookup))

    @property
    def unavailable(self) -> tuple[UnavailableMember, ...]:
        """Return deduplicated diagnostics without granting membership."""
        return tuple(dict.fromkeys(item for group in self.groups
                                   for item in group.unavailable))


def capture_source_inventory(
    inspection: SourceManifestInspection,
    index_state: Mapping[str, object],
    indexed: Collection[Path],
    index_generation: str,
) -> SourceInventory:
    """Capture physical identities from the saved state of the index.

    Parameters
    ----------
    inspection: SourceManifestInspection
        Authoritative selected-source inspection, including unindexed files.
    index_state: Mapping[str, object]
        Captured repository manifest with a ``files`` mapping containing
        SHA-256 content identities. No physical cache is written here.
    indexed: Collection[pathlib.Path]
        Paths with original passages in the captured generation.
    index_generation: str
        Host-provided index generation digest, including configuration.

    Returns
    -------
    SourceInventory
        Immutable physical snapshot; new selected files without index
        identities remain visible but unavailable for verified reads.

    Raises
    ------
    SourceViewConflict
        If the index has files that are not selected.
    ValueError
        If the saved index state or a path is invalid.

    """
    files = index_state.get("files")
    if not isinstance(files, Mapping):
        raise ValueError("Index source state requires a files mapping.")
    selected = tuple(Path(canonical_path(name))
                     for name in inspection.selected)
    _paths(selected, "Selected inventory")
    selected_names = {path.as_posix() for path in selected}
    indexed_paths = tuple(indexed)
    _paths(indexed_paths, "Indexed paths")
    indexed_names = {path.as_posix() for path in indexed_paths}
    if not indexed_names <= selected_names:
        raise SourceViewConflict("Index contains unselected sources.")
    states = {}
    for name, entry in files.items():
        name = canonical_path(name)
        if name not in selected_names:
            raise SourceViewConflict("Index state contains unselected files.")
        if not isinstance(entry, Mapping):
            raise ValueError("Invalid index source state entry.")
        digest = entry.get("sha256")
        _digest(digest, "Index source state")
        states[name] = digest
    return SourceInventory(tuple(SourceFileState(
        path, states.get(path.as_posix()), path.as_posix() in indexed_names,
    ) for path in selected), index_generation)



def validate_source_policy(
    policy: SourcePolicy, organization: SourceOrganization,
) -> None:
    """Check a policy against the supplied accepted vocabulary.

    Parameters
    ----------
    policy: SourcePolicy
        Syntax-validated operation declaration.
    organization: SourceOrganization
        Vocabulary accepted by a project or declared by its type.

    Raises
    ------
    ValueError
        If a role or relation is not declared by the organization.

    """
    declaration = organization
    for name in ("target_roles", "candidate_roles", "evidence_roles",
                 "lookup_roles"):
        values = getattr(policy, name)
        unknown = set(values or ()) - set(declaration.roles)
        if unknown:
            raise ValueError(f"Policy {name} has unaccepted roles: "
                             f"{sorted(unknown)}. Adopt or revise settings.")
    unknown = set((*policy.related_evidence, *policy.related_lookup)) - set(
        declaration.relation_ids
    )
    if unknown:
        raise ValueError(f"Policy has unaccepted relations: {sorted(unknown)}."
                         " Adopt or revise settings.")

def _operation(
    inspection: SourceManifestInspection, inventory: SourceInventory,
    policy: SourcePolicy, scope: SourceScope,
) -> SourceOperation:
    """Validate one snapshot against selection and accepted declarations.

    Parameters
    ----------
    inspection: SourceManifestInspection
        Captured saved state and selected inventory.
    inventory: SourceInventory
        Physical state for exactly that selection.
    policy: SourcePolicy
        Requested role/relation policy.
    scope: SourceScope
        Explicit operation operands.

    Returns
    -------
    SourceOperation
        Consistent frozen generation, or an actionable conflict.

    Raises
    ------
    SourceViewConflict
        If the root or the selection has changed.
    ValueError
        If an argument is invalid, or the scope names files that are not
        selected.

    """
    if not inspection.binding_matches:
        raise SourceViewConflict(
            "Source root does not match the project sources directory."
        )
    if type(inventory) is not SourceInventory or type(policy) is not (
        SourcePolicy
    ) or type(scope) is not SourceScope:
        raise ValueError("Invalid inventory, policy or source scope.")
    selected = tuple(Path(canonical_path(name))
                     for name in inspection.selected)
    _paths(selected, "Selected inventory")
    selected_names = {p.as_posix() for p in selected}
    if selected_names != {p.as_posix() for p in inventory.selected}:
        raise SourceViewConflict(
            "Selected inventory changed; refresh sources."
        )
    if not {p.as_posix() for p in scope.paths} <= selected_names:
        raise ValueError("Source scope contains unselected operands.")
    manifest = inspection.snapshot.manifest
    declaration = manifest.organization.declaration
    validate_source_policy(policy, declaration)
    retained = tuple(Path(canonical_path(name))
                     for name in inspection.retained_versions)
    return SourceOperation(manifest.revision, inspection.snapshot.sha256,
                           manifest.source_root, inventory, policy, scope,
                           retained)


def _matches(role: str | None, roles: tuple[str, ...] | None) -> bool:
    """Match a role without deriving a default for an unresolved path.

    Parameters
    ----------
    role: str | None
        Accepted active role, if any.
    roles: tuple[str, ...] | None
        Explicit filter or None for unrestricted.

    Returns
    -------
    bool
        Whether the role satisfies the filter.

    """
    return roles is None or role in roles


def resolve_source_view(
    inspection: SourceManifestInspection, inventory: SourceInventory,
    policy: SourcePolicy = SourcePolicy(), scope: SourceScope = SourceScope(),
) -> SourceView:
    """Resolve one-hop anchor views without I/O or transitive merging.

    Parameters
    ----------
    inspection: SourceManifestInspection
        Read-only accepted semantic state and authorized selection.
    inventory: SourceInventory
        Captured physical generation for the exact selection.
    policy: SourcePolicy, optional
        Document discovery without related expansion by default.
    scope: SourceScope, optional
        Project-wide by default; explicit empty restriction stays empty.

    Returns
    -------
    SourceView
        Immutable targets, independent candidates and physical memberships.

    Raises
    ------
    SourceViewConflict
        If the root or the selection has changed.
    ValueError
        If the policy uses an undeclared role or relation, or a named file
        cannot be a target under it.

    Notes
    -----
    Directed dependencies expand from a parent to its immediate children;
    associations expand symmetrically only when explicitly permitted.
    Shared children do not combine their parents. Inactive stored links
    are diagnostic only, never authority to access an unselected file.

    """
    operation = _operation(inspection, inventory, policy, scope)
    manifest = inspection.snapshot.manifest
    selected = set(inventory.selected)
    names = {path.as_posix() for path in selected}
    roles = {Path(item.path): item.role
             for item in active_roles(manifest, names)}
    relations = active_relations(manifest, names)
    behaviors = {item.id: item.behavior for item in
                 manifest.organization.declaration.relation_types}
    dependent = {Path(item.key.source) for item in relations
                 if behaviors[item.key.type] == "dependency"}
    retained = set(operation.retained_versions)
    independent = tuple(path for path in inventory.selected
                        if path in roles and path not in dependent
                        and path not in retained and document_candidate(path))
    candidate_roles = (policy.target_roles if policy.candidate_roles is None
                       else policy.candidate_roles)
    candidates = tuple(path for path in independent
                       if _matches(roles[path], candidate_roles))
    eligible = (independent if policy.purpose == "document"
                else inventory.selected)
    eligible = tuple(path for path in eligible
                     if _matches(roles.get(path), policy.target_roles))
    if policy.purpose != "document":
        # A lookup operation does not discover independent publications.
        candidates = ()
    if scope.mode == "project":
        targets = eligible
    else:
        if not set(scope.paths) <= set(eligible):
            raise ValueError("Source operand is ineligible for this policy; "
                             "use explicit lookup/raw or resolve its role.")
        targets = scope.paths
        if scope.mode == "restricted":
            candidates = tuple(path for path in targets if path in candidates)
        elif policy.purpose != "document":
            # Preferred physical lookup also permits other eligible targets.
            targets = tuple(dict.fromkeys((*targets, *eligible)))

    states = {item.path: item for item in inventory.files}
    stored_roles = {Path(item.path): item.role for item in manifest.files}
    edges = {item.key for item in relations}
    allowed_types = set((*policy.related_evidence, *policy.related_lookup))
    # Build one adjacency map for the operation, not a scan for each anchor.
    adjacency = {}
    rules = {rule.id: rule.relation for rule in
             manifest.organization.declaration.automatic_rules}
    suppressed = set(manifest.suppressed_automatic)
    for relation in manifest.relations:
        key = relation.key
        if key.type not in allowed_types or (
            relation.origin != "user" and (key in suppressed
                or rules.get(relation.rule) != key.type)
        ):
            continue
        source, target = Path(key.source), Path(key.target)
        adjacency.setdefault(target, []).append((source, key, key in edges))
        if behaviors[key.type] == "association":
            adjacency.setdefault(source, []).append(
                (target, key, key in edges)
            )

    groups = []
    for anchor in dict.fromkeys((*targets, *candidates)):
        evidence = [anchor] if policy.purpose == "document" else []
        lookup = [] if policy.purpose == "document" else [anchor]
        unavailable = []
        for member, key, active in adjacency.get(anchor, ()):
            if anchor not in roles:
                continue
            # Inactive records can identify a missing member's prior role
            # for diagnostics, but never grant active membership.
            role = roles.get(member) if active else stored_roles.get(member)
            use_evidence = (
                key.type in policy.related_evidence
                and document_candidate(member)
                and _matches(role, policy.evidence_roles)
            )
            use_lookup = (
                key.type in policy.related_lookup
                and _matches(role, policy.lookup_roles)
            )
            if not (use_evidence or use_lookup):
                continue
            if not active:
                unavailable.append(UnavailableMember(
                    member,
                    "unresolved" if member in selected else "unselected",
                ))
                continue
            if use_evidence:
                evidence.append(member)
            if use_lookup:
                lookup.append(member)
        for member in dict.fromkeys((*evidence, *lookup)):
            state = states[member]
            if not state.indexed and policy.purpose != "raw":
                unavailable.append(UnavailableMember(member, "unindexed"))
            if state.sha256 is None:
                unavailable.append(UnavailableMember(
                    member, "raw_unavailable"
                ))
        groups.append(SourceGroup(
            anchor, tuple(dict.fromkeys(evidence)),
            tuple(dict.fromkeys(lookup)),
            tuple(dict.fromkeys(unavailable)),
        ))
    return SourceView(operation, targets, candidates, tuple(groups))


def validate_source_view(
    view: SourceView, inspection: SourceManifestInspection,
    inventory: SourceInventory, policy: SourcePolicy, scope: SourceScope,
) -> None:
    """Check that a service still uses the same captured operation state.

    Parameters
    ----------
    view: SourceView
        Previously resolved immutable view.
    inspection: SourceManifestInspection
        Current authoritative semantic inspection.
    inventory: SourceInventory
        Current physical generation and selection.
    policy: SourcePolicy
        Current effective operation policy.
    scope: SourceScope
        Current explicit scope declaration.

    Raises
    ------
    SourceViewConflict
        If the saved bytes, revision, root, generation or policy changed.

    """
    try:
        current = resolve_source_view(inspection, inventory, policy, scope)
    except ValueError as error:
        raise SourceViewConflict(
            f"Source operation is no longer valid; restart it: {error}"
        ) from error
    if current != view:
        raise SourceViewConflict("Source operation changed; restart it.")


def read_source_bytes(
    project_root: Path, source_root: Path, view: SourceView, path: Path,
) -> bytes:
    """Read selected source bytes only if they match the captured identity.

    Parameters
    ----------
    project_root: pathlib.Path
        Current workspace root.
    source_root: pathlib.Path
        Current configured source root, contained in the workspace.
    view: SourceView
        Frozen operation view authorizing this physical member.
    path: pathlib.Path
        Source-relative path to read.

    Returns
    -------
    bytes
        Original bytes verified against the captured content digest.

    Raises
    ------
    SourceViewConflict
        If membership, root, content identity or file availability fails.

    Notes
    -----
    The host must use the same operation for all services and check changes
    to the saved state with ``validate_source_view`` when needed. This is a
    best-effort containment check, not a sandbox or a race-free file opener.

    """
    _paths((path,), "Raw source")
    operation = view.operation
    members = {p.as_posix() for p in (*view.evidence, *view.lookup)}
    if path.as_posix() not in members:
        raise SourceViewConflict("Source is outside the operation view.")
    binding = operation.source_root
    if binding.base != "project":
        raise SourceViewConflict("Raw reads require a workspace source root.")
    try:
        expected = (project_root / binding.path).resolve(strict=True)
        if source_root.resolve(strict=True) != expected:
            raise SourceViewConflict("Source root changed; restart operation.")
        candidate = selected_source_file(
            project_root, source_root, path, operation.inventory.selected,
        )
        state = next(item for item in operation.inventory.files
                     if item.path.as_posix() == path.as_posix())
        if candidate is None or state.sha256 is None:
            raise SourceViewConflict("Source unavailable for a verified read.")
        data = candidate.read_bytes()
    except OSError as error:
        raise SourceViewConflict(
            "Source unavailable for a verified read."
        ) from error
    if sha256(data).hexdigest() != state.sha256:
        raise SourceViewConflict("Source bytes changed; refresh sources.")
    return data
