"""Reconcile deterministic relationships under accepted project settings.

Discovery is a pure semantic proposal over the selected inventory. It never
writes files, runs TeX, reads bibliography entries, infers primary roles,
or calls a model. Manual links and exact suppressions outrank detectors.

Key Features
------------
- Accepted detector identities and deterministic rule reconciliation.
- Manual precedence, suppression and unavailable-source diagnostics.
- Immutable applied deltas and nonpersistent proposals.

Module Structure
----------------
- ``DiscoveryDiagnostic`` and ``SourceDiscovery`` expose immutable deltas.
- ``detector_versions`` identifies the available implementations.
- ``reconcile_discovery`` reconciles active automatic relationships.

Examples
--------
>>> detector_versions(SourceOrganization(("document",), "document"))
()

"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from kilin._latex_sources import (
    bibliography_names, discovery_text, resolve_companion,
)
from kilin._source_access import selected_source_file
from kilin._source_manifest import (
    RelationKey, SourceManifest, SourceRelation, _MAX_LINKS,
    active_relations, active_roles, manifest_data, parse_manifest,
)
from kilin.source_organization import SourceOrganization

__all__ = []

# Increment when resolution semantics change, even within a prerelease.
_DETECTOR_VERSIONS: Final[dict[str, str]] = {"latex_bibliography": "1"}


@dataclass(frozen=True, slots=True, order=True)
class DiscoveryDiagnostic:
    """One deterministic discovery limitation or conflict.

    Attributes
    ----------
    rule: str
        Accepted rule identifier.
    target: str
        Referring source path, or an empty string for a rule-wide issue.
    reason: str
        Machine-readable diagnostic category.
    detail: str
        Human-readable explanation or unresolved declaration.

    """

    rule: str
    target: str
    reason: str
    detail: str


@dataclass(frozen=True, slots=True)
class SourceDiscovery:
    """Automatic changes and uncommitted proposals from one reconciliation.

    Attributes
    ----------
    added: tuple[SourceRelation, ...]
        Newly applied rule-owned edges.
    removed: tuple[SourceRelation, ...]
        Reconciled rule-owned edges no longer supported by the detector.
    proposed: tuple[SourceRelation, ...]
        Eligible edges from rules in propose mode, not saved as links.
    diagnostics: tuple[DiscoveryDiagnostic, ...]
        Unavailable inputs, unresolved names, or blocked relationships.

    """

    added: tuple[SourceRelation, ...] = ()
    removed: tuple[SourceRelation, ...] = ()
    proposed: tuple[SourceRelation, ...] = ()
    diagnostics: tuple[DiscoveryDiagnostic, ...] = ()


def detector_versions(
    declaration: SourceOrganization,
) -> tuple[tuple[str, str], ...]:
    """Return installed identities for exactly the declared detectors.

    Parameters
    ----------
    declaration: SourceOrganization
        Accepted or proposed discovery declarations.

    Returns
    -------
    tuple[tuple[str, str], ...]
        Sorted detector names and implementation versions.

    """
    return tuple(sorted((rule.detector, _DETECTOR_VERSIONS[rule.detector])
                        for rule in declaration.automatic_rules))


def _latex_links(
    project_root: Path, source_root: Path, paths: set[str],
    selected_paths: tuple[str, ...], rule_id: str, relation: str,
    max_file_bytes: int,
) -> tuple[set[SourceRelation], set[str], list[DiscoveryDiagnostic]]:
    """Detect literal bibliography dependencies among active source paths.

    Parameters
    ----------
    project_root: pathlib.Path
        Workspace root; external raw reads remain disallowed.
    source_root: pathlib.Path
        Configured source directory.
    paths: set[str]
        Active authorized source-relative paths.
    selected_paths: tuple[str, ...]
        Full selection, including unresolved paths. Name resolution must
        not substitute another file for an inactive local companion.
    rule_id: str
        Accepted rule that owns any inferred edges.
    relation: str
        Declared dependency relation.
    max_file_bytes: int
        Profile limit on bytes read from one source.

    Returns
    -------
    tuple
        Detected relationships, targets whose text could not be read, and
        diagnostics. A read failure is not evidence that a link vanished.

    Raises
    ------
    ValueError
        If the links exceed the limit of the manifest.

    """
    selected = {Path(name) for name in paths}
    bibliographies = {Path(name) for name in selected_paths
                      if Path(name).suffix.lower() in {".bib", ".bbl"}}
    compiled_by_paper = {path.with_suffix(".tex"): path
                         for path in bibliographies
                         if path.suffix.lower() == ".bbl"}
    links: set[SourceRelation] = set()
    unavailable: set[str] = set()
    diagnostics = []
    for paper in sorted(selected):
        if paper.suffix.lower() != ".tex":
            continue
        target = paper.as_posix()
        file = selected_source_file(project_root, source_root, paper,
                                    selected)
        try:
            if file is None:
                raise OSError("Source is not authorized for raw reading.")
            with file.open("rb") as stream:
                content = stream.read(max_file_bytes + 1)
            if len(content) > max_file_bytes:
                raise OSError("Source exceeds the configured size limit.")
            text = content.decode("utf-8", errors="strict")
        except (OSError, UnicodeError):
            unavailable.add(target)
            diagnostics.append(DiscoveryDiagnostic(
                rule_id, target, "source_unavailable",
                "Cannot read selected LaTeX source safely as UTF-8.",
            ))
            continue
        companions = set()
        # Compiled output is implicit, so require an exact local match;
        # a distant same-stem file alone is not enough to infer a link.
        compiled = compiled_by_paper.get(paper.with_suffix(".tex"))
        if compiled is not None and compiled in selected:
            companions.add(compiled)
        for name in bibliography_names(discovery_text(text),
                                       top_level_only=True):
            path, problem = resolve_companion(name, paper, bibliographies)
            if path is None:
                diagnostics.append(DiscoveryDiagnostic(
                    rule_id, target, "unresolved_bibliography", problem,
                ))
            elif path not in selected:
                diagnostics.append(DiscoveryDiagnostic(
                    rule_id, target, "inactive_bibliography", path.as_posix(),
                ))
            else:
                companions.add(path)
        for path in companions:
            links.add(SourceRelation(
                RelationKey(path.as_posix(), target, relation),
                "rule", rule_id,
            ))
        if len(links) > _MAX_LINKS or len(diagnostics) > _MAX_LINKS:
            raise ValueError("Source discovery exceeds the manifest limit.")
    return links, unavailable, diagnostics


def _reaches(outgoing: dict[str, set[str]], start: str, end: str) -> bool:
    """Check whether a proposed dependency would close a directed cycle.

    Parameters
    ----------
    outgoing: dict[str, set[str]]
        Accepted dependent-to-parent adjacency.
    start: str
        Proposed parent, where traversal starts.
    end: str
        Proposed dependent, which must not be reachable from the parent.

    Returns
    -------
    bool
        Whether a path exists from start to end.

    """
    pending = [start]
    seen = set()
    while pending:
        path = pending.pop()
        if path == end:
            return True
        if path not in seen:
            seen.add(path)
            pending.extend(outgoing.get(path, ()))
    return False


def reconcile_discovery(
    project_root: Path, source_root: Path, max_file_bytes: int,
    manifest: SourceManifest, selected: tuple[str, ...], *,
    retained_versions: tuple[str, ...] = (),
) -> tuple[SourceManifest, SourceDiscovery]:
    """Apply accepted discovery rules to a manually edited proposal.

    Parameters
    ----------
    project_root: pathlib.Path
        Workspace root.
    source_root: pathlib.Path
        Configured source directory.
    max_file_bytes: int
        Maximum bytes allowed per LaTeX source.
    manifest: SourceManifest
        Candidate state after selection reconciliation and explicit edits.
    selected: tuple[str, ...]
        Complete authorized source inventory.
    retained_versions: tuple[str, ...], optional
        Selected historical copies, not automatic current-document targets.

    Returns
    -------
    tuple[SourceManifest, SourceDiscovery]
        Validated semantic proposal and its automatic changes. Existing
        manual and inactive edges are retained. Unaccepted implementations
        do not reinterpret old automatic records.

    """
    organization = manifest.organization
    declaration = organization.declaration
    if not declaration.automatic_rules:
        return parse_manifest(manifest_data(manifest)), SourceDiscovery()
    retained = set(retained_versions)
    all_active = {role.path for role in active_roles(manifest, set(selected))}
    active = all_active - retained
    current = tuple(path for path in selected if path not in retained)
    links = {item.key: item for item in manifest.relations}
    original = dict(links)
    suppressed = set(manifest.suppressed_automatic)
    diagnostics = []
    candidates = []
    versions = dict(organization.detector_versions)
    for rule in declaration.automatic_rules:
        version = _DETECTOR_VERSIONS[rule.detector]
        if versions[rule.detector] != version:
            diagnostics.append(DiscoveryDiagnostic(
                rule.id, "", "detector_version_mismatch",
                f"Accepted {versions[rule.detector]!r}; installed "
                f"{version!r}. Preview explicit detector adoption.",
            ))
            continue
        found, unavailable, problems = _latex_links(
            project_root, source_root, active, current, rule.id,
            rule.relation, max_file_bytes,
        )
        diagnostics.extend(problems)
        # Re-evaluate only active edges owned by this rule. Retain inactive
        # and unreadable records for explicit resolution or a later scan.
        links = {key: item for key, item in links.items() if not (
            item.origin == "rule" and item.rule == rule.id
            and key.source in active and key.target in active
            and key.target not in unavailable
        )}
        candidates.extend((item, rule.mode) for item in found)
    base = parse_manifest(manifest_data(replace(
        manifest, relations=tuple(links.values()),
    )))
    # Manual dependencies are validated first. A detected edge may not
    # force a user to remove a valid manual decision just to reconcile.
    dependency = {r.id for r in declaration.relation_types
                  if r.behavior == "dependency"}
    outgoing: dict[str, set[str]] = {}
    for item in active_relations(base, all_active):
        key = item.key
        if key.type in dependency:
            outgoing.setdefault(key.source, set()).add(key.target)
    proposals = []
    for item, mode in sorted(candidates, key=lambda pair: pair[0].key):
        key = item.key
        if key in links or key in suppressed:
            continue
        if _reaches(outgoing, key.target, key.source):
            diagnostics.append(DiscoveryDiagnostic(
                item.rule, key.target, "dependency_cycle", key.source,
            ))
            continue
        if mode == "propose":
            proposals.append(item)
            continue
        links[key] = item
        outgoing.setdefault(key.source, set()).add(key.target)
    after = parse_manifest(manifest_data(replace(
        base, relations=tuple(links.values()),
    )))
    report = SourceDiscovery(
        tuple(links[key] for key in sorted(links.keys() - original.keys())),
        tuple(original[key] for key in sorted(original.keys() - links.keys())),
        tuple(proposals), tuple(sorted(set(diagnostics))),
    )
    return after, report
