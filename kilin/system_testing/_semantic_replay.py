"""Validate and compare chronological semantic source organization.

Key Features
------------
- Require correlated command outcomes and a complete revision/digest chain.
- Validate accepted state separately from physical source provenance.
- Compare recorded semantic snapshots without reusing live preview tokens.

Module Structure
----------------
- ``validate_semantic_history`` checks the current recording protocol.
- ``semantic_observations`` and ``compare_semantics`` describe differences.
- ``semantic_request`` isolates portable explicit command inputs.
- The other functions are steps of these.

Examples
--------
>>> from kilin.system_testing import Experiment
>>> # Experiment(workspace).validate() checks recorded semantic decisions.

"""

from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
from typing import TYPE_CHECKING

from kilin._source_manifest import (
    SourceManifest, canonical_path, parse_manifest,
)
from kilin.repository import _manifest_files
from kilin.source_manifest import (
    SOURCE_MANIFEST_FILE, SourceManifestSnapshot, _read_manifest_file,
    _serialize, _change_settings, _mapping, _propose,
)

from .timeline import (
    QUESTION_KINDS, _historical_directory, _opening_directory,
)
from .traces import safe_path

if TYPE_CHECKING:
    from .timeline import TimelineOperation
    from .traces import Recording

__all__ = []

PREFIX = "gui.source_organization."
OBSERVED = PREFIX + "observed"
COMMITTED = "source_organization.committed"
RECONCILED = "source_organization.reconciled"
PROJECT_TRACE = "logs/traces/project.json"
_OPERATIONS = {
    "inspect": set(), "initialize": set(), "reconcile": set(),
    "apply": {"preview_id"},
    "preview": {"revision", "sha256", "edits", "organization",
                "adopt_type_defaults", "role_mapping", "relation_mapping",
                "adopt_detector_versions"},
}


def _require(condition: bool, message: str) -> None:
    """Reject an incomplete or inconsistent semantic observation.

    Parameters
    ----------
    condition: bool
        Required invariant.
    message: str
        Diagnostic for a violated invariant.

    Raises
    ------
    ValueError
        If the condition is false.

    """
    if not condition:
        raise ValueError(message)


def _snapshot(data: dict) -> SourceManifestSnapshot:
    """Decode a canonical, byte-identified semantic state.

    Parameters
    ----------
    data: dict
        Recorded identity and complete manifest.

    Returns
    -------
    SourceManifestSnapshot
        Validated managed state and canonical SHA-256 digest.

    Raises
    ------
    ValueError
        If the state, its revision and its hash do not fit together, or if the
        sources are not those of the workspace.

    """
    state = parse_manifest(data["source_organization"])
    digest = sha256(_serialize(state).encode("utf-8")).hexdigest()
    _require(type(data.get("revision")) is int and
             data["revision"] == state.revision and
             data.get("sha256") == digest,
             "Semantic source identity does not match canonical state.")
    _require(state.source_root.base == "project" and
             state.source_root.path == "sources",
             "Semantic source root is not the managed directory.")
    return SourceManifestSnapshot(state, digest)


def _inspection(data: dict, state: SourceManifestSnapshot,
                indexed: set[str] | None = None) -> set[str]:
    """Check accepted identity and the separately observed inventory.

    Parameters
    ----------
    data: dict
        Recorded inspection or flattened lifecycle observation.
    state: SourceManifestSnapshot
        Accepted state at this chronological boundary.
    indexed: set[str] | None, optional
        Files of the last index checkpoint. Defaults to None, for no comparison
        with it.

    Returns
    -------
    set[str]
        Selected physical relative paths.

    Raises
    ------
    ValueError
        If the observation differs from the accepted state, or its selection
        from the index.

    """
    _require(_snapshot(data) == state and data.get("binding_matches") is True
             and data.get("source_root") == {
                 "base": "project", "path": "sources"},
             "Semantic observation differs from accepted state.")
    selected = data["selected"]
    _require(isinstance(selected, list) and
             all(isinstance(path, str) for path in selected) and
             len(selected) == len(set(selected)),
             "Invalid semantic selection.")
    selected = {canonical_path(path) for path in selected}
    if indexed is not None:
        _require(selected == indexed,
                 "Semantic selection differs from physical index checkpoint.")
    return selected


def _command(op: TimelineOperation, project: object) -> tuple[dict, dict]:
    """Validate the recorded command envelope and terminal correlation.

    Parameters
    ----------
    op: TimelineOperation
        Reconstructed semantic command interval.
    project: pathlib.PurePath
        Historical open project identity, not a local filesystem path.

    Returns
    -------
    tuple[dict, dict]
        Request marker and completed outcome.

    Raises
    ------
    ValueError
        If request and outcome do not belong together, or if the command
        failed.

    """
    start, end = op.events[0], op.events[-1]
    request = op.request
    operation = request.get("operation")
    _require(isinstance(operation, str) and operation in _OPERATIONS and
             start.event_type == PREFIX + operation + ".requested" and
             end.event_type == PREFIX + operation + ".completed" and
             end.details.get("request") == request and
             end.details.get("command_id") == start.details["command_id"]
             and type(request.get("request_id")) is int and
             request["request_id"] > 0 and
             _historical_directory(request.get("project")) == project and
             not set(request) - {"project", "request_id", "operation"} -
             _OPERATIONS[operation], "Invalid semantic command envelope.")
    _require(all(start.details.get(key) == end.details.get(key) for key in (
        "preview_request", "preview_command_id")),
        "Semantic preview linkage changed at completion.")
    _require(not any(end.details.get(key) for key in (
        "error", "trace_error", "refresh_error")),
        "Semantic command failed or has incomplete post-commit recording.")
    return start.details, end.details


def _validate_preview(request: dict, result: dict,
                      state: SourceManifestSnapshot) -> None:
    """Check a preview's accepted identity and proposed revision.

    Parameters
    ----------
    request: dict
        Explicit editor inputs.
    result: dict
        Recorded preview outcome.
    state: SourceManifestSnapshot
        State before the read-only preview.

    Raises
    ------
    ValueError
        If the preview does not belong to the accepted state.

    """
    _require(type(request.get("revision")) is int and
             request["revision"] == state.manifest.revision and
             request.get("sha256") == state.sha256,
             "Semantic preview was not bound to accepted identity.")
    proposed = parse_manifest(result["proposed_source_organization"])
    changed = proposed != state.manifest
    _require(type(result.get("changed")) is bool and
             result["changed"] == changed and proposed.revision ==
             state.manifest.revision + int(changed) and
             isinstance(result.get("preview_id"), str) and
             bool(result["preview_id"]), "Invalid semantic preview outcome.")
    _validate_transition(state.manifest, proposed,
                         result["inspection"]["selected"], request,
                         result["discovery"])


def _validate_transition(before: SourceManifest, after: SourceManifest,
                         selected: list[str], request: dict,
                         discovery: dict) -> None:
    """Prove explicit changes independently of historical detector code.

    Parameters
    ----------
    before: SourceManifest
        Previously accepted state.
    after: SourceManifest
        Candidate recorded result.
    selected: list[str]
        Historically selected physical paths, not current disk discovery.
    request: dict
        Explicit preview inputs, or an empty reconciliation request.
    discovery: dict
        Recorded automatic additions and removals after explicit edits.

    Raises
    ------
    ValueError
        If the new state has a change that nobody asked for.

    Notes
    -----
    Reuse the core's pure edit and vocabulary transformations. Historical
    automatic discovery cannot be inferred from today's detector version;
    check its recorded graph deltas without running a detector or reading
    external files. Actual replay re-executes discovery normally.

    """
    from kilin.gui._source_organization import _edits
    from kilin.source_organization import parse_source_organization

    for flag in ("adopt_type_defaults", "adopt_detector_versions"):
        _require(flag not in request or type(request[flag]) is bool,
                 "Invalid semantic preview flag.")
    adoption = request.get("adopt_type_defaults", False)
    local = "organization" in request
    detectors = request.get("adopt_detector_versions", False)
    _require(not (adoption and local), "Conflicting organization adoption.")
    roles = _mapping(request.get("role_mapping"))
    relations = _mapping(request.get("relation_mapping"))
    _require(not (roles or relations) or adoption or local,
             "Semantic mappings lack an explicit settings change.")
    old, new = before.organization, after.organization
    if adoption:
        _require(new.derived_from.project_type ==
                 old.derived_from.project_type,
                 "Semantic adoption refers to a different project type.")
    elif local:
        _require(new.derived_from == old.derived_from and
                 new.declaration == parse_source_organization(
                     request["organization"]),
                 "Recorded organization differs from explicit declaration.")
    else:
        _require(new.derived_from == old.derived_from and
                 new.declaration == old.declaration,
                 "Unrecorded source organization change.")
    if not adoption and not detectors:
        versions = dict(new.detector_versions)
        _require(all(versions[name] == version for name, version in
                     old.detector_versions if name in versions),
                 "Unrecorded detector version adoption.")
    if not (adoption or local or detectors):
        _require(new == old, "Unrecorded accepted organization change.")
    candidate = before
    if adoption or local:
        candidate = _change_settings(candidate, new, roles, relations)
    elif detectors:
        candidate = replace(candidate, organization=new)
    candidate = _propose(candidate, tuple(sorted(selected)),
                         before.source_root, _edits(request.get("edits", [])))
    _require(candidate.source_root == after.source_root and
             set(candidate.files) == set(after.files) and
             set(candidate.unresolved) == set(after.unresolved) and
             set(candidate.suppressed_automatic) ==
             set(after.suppressed_automatic) and
             {r for r in candidate.relations if r.origin == "user"} ==
             {r for r in after.relations if r.origin == "user"},
             "Semantic result does not implement recorded explicit edits.")
    original = {r.key: r for r in candidate.relations}
    actual = {r.key: r for r in after.relations}
    additions = [actual[k] for k in sorted(actual.keys() - original.keys())]
    removals = [original[k] for k in sorted(original.keys() - actual.keys())]
    rules = {r.id: r for r in new.declaration.automatic_rules}
    for edge in actual.values():
        if edge != original.get(edge.key) and edge.origin == "rule":
            rule = rules.get(edge.rule)
            _require(rule is not None and rule.mode == "apply" and
                     rule.relation == edge.key.type,
                     "Unrecognized automatic semantic relationship.")
    _require(discovery.get("added") == [asdict(r) for r in additions] and
             discovery.get("removed") == [asdict(r) for r in removals],
             "Recorded discovery deltas differ from semantic graph changes.")


def validate_semantic_history(recording: Recording,
                              operations: tuple[TimelineOperation, ...]
                              ) -> None:
    """Verify semantic commands, lifecycle and question checkpoints.

    Parameters
    ----------
    recording: Recording
        Offline, closed reference workspace.
    operations: tuple[TimelineOperation, ...]
        Reconstructed chronological command intervals.

    Notes
    -----
    The complete semantic history is required for every recording.
    Physical source history is validated separately. Missing, externally
    replaced or unrecorded semantic states are not reconstructed from the
    final file. The supported physical history remains additive.

    """
    state = None
    indexed = None
    selected = None
    pending = None
    project = None
    consumed = set()
    try:
        for op in operations:
            if op.kind in ("create_project", "open_project"):
                project = _opening_directory(op)
                pending = None
            if op.kind == "close_project":
                project = None
                pending = None
            command = None
            if op.kind == "source_organization":
                _require(project is not None,
                         "Semantic command without an open project.")
                command = _command(op, project)
            core = op.matching(COMMITTED, RECONCILED)
            if command is None:
                _require(not core or op.kind in (
                    "create_project", "open_project", "add_sources",
                    "sync_sources") and all(e.event_type == RECONCILED
                                            for e in core),
                    "Unrecorded semantic mutation.")
            else:
                operation = op.request["operation"]
                _require(len(core) == int(command[1].get("changed") is True
                         and operation in ("apply", "initialize", "reconcile"))
                         and all(e.event_type == (RECONCILED if operation ==
                                 "reconcile" else COMMITTED) for e in core),
                         "Semantic mutation lacks a correlated core commit.")
                if operation == "apply":
                    _require(pending is not None and
                             op.request.get("preview_id") == pending[1][
                                 "preview_id"] and
                             command[0].get("preview_command_id") ==
                             pending[0]["command_id"] and
                             command[0].get("preview_request") ==
                             pending[0]["request"],
                             "Missing, stale or unrelated semantic preview.")
            before = state
            lifecycle_before = None
            observations = op.matching(OBSERVED)
            for event in op.events:
                kind, data = event.event_type, event.details
                if kind in (COMMITTED, RECONCILED, OBSERVED) or (
                        kind.startswith(PREFIX)):
                    consumed.add(event.sequence)
                    _require(event.path == PROJECT_TRACE,
                             "Semantic event in wrong trace.")
                if kind in (COMMITTED, RECONCILED):
                    new = _snapshot(data)
                    _require(state is not None and
                             type(data.get("previous_revision")) is int and
                             data.get("previous_revision") ==
                             state.manifest.revision and
                             data.get("previous_sha256") == state.sha256 and
                             new.manifest.revision ==
                             state.manifest.revision + 1,
                             "Broken semantic revision/digest chain.")
                    if kind == RECONCILED and command is None:
                        _require(lifecycle_before is None,
                                 "Missing lifecycle commit observation.")
                        lifecycle_before = state
                    state = new
                elif kind == OBSERVED:
                    _require(project is not None and
                             _historical_directory(data.get("project")) ==
                             project and not data.get("error") and
                             not data.get("trace_error"),
                             "Invalid semantic lifecycle observation.")
                    if state is None:
                        state = _snapshot(data)
                        _require(op.kind == "create_project" and
                                 data.get("reason") == "create" and
                                 state.manifest.revision == 0 and
                                 not state.manifest.suppressed_automatic and
                                 not state.manifest.unresolved and all(
                                     item.origin == "default" for item in
                                     state.manifest.files) and all(
                                     r.origin == "rule" for r in
                                     state.manifest.relations),
                                 "Missing initial semantic creation state.")
                    selected = _inspection(data, state)
                    reason = data.get("reason")
                    allowed = {
                        "create": ("create_project",),
                        "opened": ("create_project", "open_project",
                                   "add_sources", "sync_sources"),
                        "add": ("add_sources",),
                        "sync": ("add_sources", "sync_sources"),
                        "refresh": ("add_sources", "sync_sources"),
                    }
                    _require(op.kind in allowed.get(reason, ()),
                             "Unsupported semantic lifecycle reason.")
                    if reason == "create":
                        _require(op.kind == "create_project" and
                                 state.manifest.revision == 0 and
                                 {r.path for r in state.manifest.files} ==
                                 selected and state.manifest.organization.
                                 derived_from.project_type == op.request[
                                     "source_batch"]["type_id"],
                                 "Invalid initial semantic assignments.")
                        initial = replace(state.manifest, files=(),
                                          relations=())
                        _validate_transition(initial, state.manifest,
                                             data["selected"], {},
                                             data["discovery"])
                    elif reason != "opened":
                        _require(type(data.get("changed")) is bool and
                                 data["changed"] ==
                                 (lifecycle_before is not None),
                                 "Lifecycle change lacks correlated commit.")
                        _validate_transition(
                            (lifecycle_before or state).manifest,
                            state.manifest, data["selected"], {},
                            data["discovery"],
                        )
                        lifecycle_before = None
                    if reason != "opened":
                        pending = None
                elif kind in ("index.check.completed", "index.empty"):
                    indexed = set(_manifest_files(data["source_manifest"]))
                    _require(state is not None,
                             "Missing initial semantic creation state.")
                    _require(selected == indexed,
                             "Semantic state has no matching physical index "
                             "checkpoint.")
            _require(lifecycle_before is None,
                     "Missing semantic lifecycle commit observation.")
            if op.kind in ("create_project", "open_project"):
                _require(observations and observations[-1].details.get(
                    "reason") == "opened" and indexed == selected,
                    "Missing semantic opening observation.")
            if op.kind in ("add_sources", "sync_sources"):
                _require(observations and observations[-1].details.get(
                    "reason") == "opened" and indexed == selected,
                    "Missing semantic source lifecycle observation.")
            if command is not None:
                operation = op.request["operation"]
                result = command[1]
                _require(state is not None and before is not None,
                         "Semantic command without accepted state.")
                _inspection(result["inspection"], state, indexed)
                if operation == "preview":
                    _validate_preview(op.request, result, state)
                    pending = command
                elif operation != "inspect":
                    _require(_snapshot(result) == state and
                             type(result.get("changed")) is bool and
                             result["changed"] == (before != state),
                             "Semantic outcome differs from committed state.")
                    if operation == "reconcile":
                        _validate_transition(before.manifest, state.manifest,
                                             result["inspection"]["selected"],
                                             {}, result["discovery"])
                    elif operation == "initialize":
                        _require(before == state,
                                 "Unrecorded missing semantic state.")
                    if operation == "apply":
                        _require(parse_manifest(pending[1][
                            "proposed_source_organization"]) ==
                            state.manifest and result.get("discovery") ==
                            pending[1].get("discovery"),
                            "Apply differs from preview.")
                    pending = None
            if op.kind in QUESTION_KINDS:
                _require(state is not None and not op.request.get(
                    "source_organization_error") and
                    type(op.request.get("source_organization_revision"))
                    is int and op.request["source_organization_revision"] ==
                    state.manifest.revision and op.request.get(
                        "source_organization_sha256") == state.sha256,
                    "Question semantic identity differs from accepted state.")
                for event in op.events:
                    view = event.details.get("source_operation")
                    if event.event_type == "tool.source_view.resolved":
                        view = dict(event.details, semantic_revision=
                                    event.details.get("revision"))
                    if isinstance(view, dict):
                        _require(type(view.get("semantic_revision")) is int and
                                 view.get("semantic_revision") ==
                                 state.manifest.revision and
                                 view.get("manifest_sha256") == state.sha256,
                                 "Tool view has stale semantic identity.")
        for event in recording.events:
            if (event.event_type in (COMMITTED, RECONCILED, OBSERVED) or
                    event.event_type.startswith(PREFIX)):
                _require(event.sequence in consumed,
                         "Unrecorded semantic mutation; no final physical "
                         "index checkpoint or command boundary.")
        _require(state is not None and selected == indexed,
                 "Semantic history has no final physical index checkpoint.")
        saved = _read_manifest_file(safe_path(recording.root,
                                              SOURCE_MANIFEST_FILE))
        _require(saved == state,
                 "Saved source organization differs from recorded history.")
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
        recording.issue("source.organization.unsupported", str(error),
                        SOURCE_MANIFEST_FILE)


def semantic_request(request: dict) -> dict:
    """Return explicit portable inputs, excluding live command identities.

    Parameters
    ----------
    request: dict
        Recorded semantic command request.

    Returns
    -------
    dict
        User's original edit choices and operation, without replay-local
        project, request, revision, digest and preview identifiers.

    """
    return {key: value for key, value in request.items() if key not in (
        "project", "request_id", "revision", "sha256", "preview_id")}


def _portable_view(data: dict) -> dict:
    """Normalize only source-relative native Path fields in view records.

    Parameters
    ----------
    data: dict
        Bound tool view or one group serialized from native Path objects.

    Returns
    -------
    dict
        Portable observation. Semantic identifiers, policy and order are
        unchanged; historical absolute project paths are never interpreted.

    """
    result = dict(data)
    for field in ("targets", "candidates", "evidence", "lookup",
                  "scope_operands"):
        if isinstance(result.get(field), list):
            result[field] = [p.replace("\\", "/") if isinstance(p, str)
                             else p for p in result[field]]
    for field in ("anchor", "path"):
        if isinstance(result.get(field), str):
            result[field] = result[field].replace("\\", "/")
    for field in ("groups", "unavailable"):
        if isinstance(result.get(field), list):
            result[field] = [_portable_view(row) if isinstance(row, dict)
                             else row for row in result[field]]
    return result


def semantic_observations(op: TimelineOperation) -> list[dict]:
    """Collect semantic state and bound source-view observations.

    Parameters
    ----------
    op: TimelineOperation
        Recorded command including its own diagnostics.

    Returns
    -------
    list[dict]
        Ordered observations with event identity and portable state.

    """
    rows = []
    for event in op.events:
        kind, data = event.event_type, event.details
        value = None
        if kind == OBSERVED or kind in (COMMITTED, RECONCILED):
            value = {k: data[k] for k in (
                "reason", "revision", "sha256", "source_organization",
                "selected", "pending", "pending_roles", "retained_versions",
                "discovery", "changed", "error") if k in data}
        elif kind.startswith(PREFIX) and kind.endswith(".completed"):
            value = {k: data[k] for k in (
                "inspection", "proposed_source_organization", "revision",
                "sha256", "source_organization", "changed", "discovery")
                     if k in data}
        elif kind in ("gui.question.request.started",
                      "gui.answer.regenerate.started"):
            if "source_organization_revision" in data:
                value = {k: data[k] for k in (
                    "source_organization_revision",
                    "source_organization_sha256") if k in data}
        elif kind == "tool.source_view.resolved":
            value = _portable_view(data)
        elif isinstance(data.get("source_operation"), dict):
            value = {k: data[k] for k in (
                "source_operation", "groups", "requested_groups",
                "selected_groups", "represented_groups", "represented_anchors",
                "missing_groups", "missing_anchors", "unselected_groups",
                "unselected_group_details", "physical_complete", "complete",
                "requested_sources", "represented_sources", "missing_sources",
                "unindexed_sources", "passage_count", "limits_hit")
                     if k in data}
        if value is not None:
            if kind == "retrieval.sources.ranked" and "groups" in value:
                value = _portable_view(value)
            rows.append({"event_type": kind, "sequence": event.sequence,
                         "value": value})
    return rows


def compare_semantics(original: TimelineOperation,
                      replayed: TimelineOperation) -> list[dict]:
    """Compare semantic observations by event type and occurrence.

    Parameters
    ----------
    original: TimelineOperation
        Reference operation.
    replayed: TimelineOperation
        Corresponding replay operation.

    Returns
    -------
    list[dict]
        Paired observations, explicitly unknown if one is unavailable.

    """
    def group(op):
        """Assign occurrence numbers within each semantic event type.

        Parameters
        ----------
        op: TimelineOperation
            Recorded command containing semantic observations.

        Returns
        -------
        dict
            Observations keyed by event type and occurrence.

        """
        counts, rows = {}, {}
        for row in semantic_observations(op):
            kind = row["event_type"]
            counts[kind] = counts.get(kind, 0) + 1
            rows[kind, counts[kind]] = row
        return rows

    left, right = group(original), group(replayed)
    pairs = []
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key), right.get(key)
        equal = (a["value"] == b["value"] if a is not None and b is not None
                 else None)
        pairs.append({"event_type": key[0], "occurrence": key[1],
                      "original": a, "replayed": b, "equal": equal})
    return pairs
