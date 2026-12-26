"""Adapt accepted source organization to the headless engine protocol.

The engine holds one server-side preview, never trusts a client-supplied
manifest, and delegates validation and publication to the core. Semantic
command recording is separate from physical index provenance.

Key Features
------------
- Read-only inspection and transactional, single-use previews.
- Correlated command outcomes and separate post-commit diagnostics.
- Explicit semantic identities for lifecycle observations.

Module Structure
----------------
- ``SourceOrganizationCommands`` handles the active project's commands.
- Payload helpers serialize validated core records.
- ``record`` emits diagnostics without retrying durable mutations.

Examples
--------
>>> from kilin.gui._source_organization import SourceOrganizationCommands
>>> commands = SourceOrganizationCommands()
>>> commands.clear()

"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING
from uuid import uuid4

from kilin._source_manifest import manifest_data
from kilin.source_manifest import (
    _current_project,
    RelationEdit,
    ResolveSourceEdit,
    RoleEdit,
    SourceLifecycleResult,
    SourceManifestConflict,
    SourceManifestInspection,
    SourceManifestPreview,
    SourceManifestSnapshot,
    apply_source_manifest,
    initialize_source_manifest,
    inspect_source_manifest,
    preview_source_manifest,
    refresh_source_manifest,
)
from kilin.source_organization import parse_source_organization

if TYPE_CHECKING:
    from kilin.gui.engine import ChatEngine
    from kilin.project import QAProject
    from kilin.trace_logging import TraceSink

__all__ = []


def snapshot_payload(snapshot: SourceManifestSnapshot) -> dict:
    """Serialize the exact saved identity and canonical semantic state.

    Parameters
    ----------
    snapshot: SourceManifestSnapshot
        Validated saved state and original-byte digest.

    Returns
    -------
    dict
        Revision, digest and canonical organization.

    """
    return {
        "revision": snapshot.manifest.revision,
        "sha256": snapshot.sha256,
        "source_organization": manifest_data(snapshot.manifest),
    }


def inspection_payload(inspection: SourceManifestInspection) -> dict:
    """Serialize a read-only inspection, including unresolved selection.

    Parameters
    ----------
    inspection: SourceManifestInspection
        Saved state and current selected inventory.

    Returns
    -------
    dict
        Semantic identity and active, inactive and pending records.

    """
    return {
        **snapshot_payload(inspection.snapshot),
        "source_root": asdict(inspection.source_root),
        "binding_matches": inspection.binding_matches,
        "selected": list(inspection.selected),
        "active_files": [asdict(item) for item in inspection.active_files],
        "current_files": [asdict(item) for item in inspection.current_files],
        "active_relations": [asdict(r) for r in inspection.active_relations],
        "inactive_files": [asdict(r) for r in inspection.inactive_files],
        "inactive_relations": [asdict(r)
                               for r in inspection.inactive_relations],
        "pending": list(inspection.pending),
        "pending_roles": list(inspection.pending_roles),
        "retained_versions": list(inspection.retained_versions),
    }


def inspect_payload(project: QAProject) -> dict:
    """Expose inspection failures without repairing or blocking activation.

    Parameters
    ----------
    project: QAProject
        Active workspace to inspect.

    Returns
    -------
    dict
        Inspection or diagnostic; neither writes metadata.

    """
    try:
        return {"inspection": inspection_payload(
            inspect_source_manifest(project)), "error": None}
    except (OSError, ValueError) as error:
        return {"inspection": None, "error": str(error),
                "error_type": type(error).__name__}


def lifecycle_payload(result: SourceLifecycleResult) -> dict:
    """Keep semantic errors distinct from completed physical operations.

    Parameters
    ----------
    result: SourceLifecycleResult
        Outcome of reconciliation after a physical source operation.

    Returns
    -------
    dict
        Current inspection, additions, discovery and independent errors.

    """
    inspection = result.inspection
    added = [asdict(item) for item in result.added_files]
    pending = set(inspection.pending_roles) if inspection else set()
    return {
        "inspection": inspection_payload(inspection) if inspection else None,
        "changed": result.changed,
        "added_files": added,
        "new_pending_roles": [item["path"] for item in added
                              if item["path"] in pending],
        "discovery": asdict(result.discovery),
        "error": result.error,
        "trace_error": result.trace_error,
    }


def record(trace: TraceSink, event: str, data: dict, *,
           status: str = "completed") -> str | None:
    """Report recording failures without reclassifying a durable mutation.

    Parameters
    ----------
    trace: TraceSink
        Caller-owned project trace.
    event: str
        Machine-readable event name.
    data: dict
        JSON-compatible event details.
    status: str, optional
        Event status, defaulting to completed.

    Returns
    -------
    str | None
        Recording failure, if any.

    """
    try:
        trace.emit(event, component="gui_engine", data=data, status=status)
        if (getattr(trace, "_closed", False) is True or
                getattr(trace, "_failed", False) is True):
            return "Trace logger is closed or incomplete."
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None


def _edits(data: object) -> tuple:
    """Decode explicit edit discriminators without accepting extra fields.

    Parameters
    ----------
    data: object
        JSON list of ordered edit records.

    Returns
    -------
    tuple
        Core role, relation and resolution edit records.

    Raises
    ------
    ValueError
        If an edit is unknown, lacks a field, or has another one.

    """
    if not isinstance(data, list):
        raise ValueError("Source edits must be a list.")
    edits = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each source edit must be an object.")
        kind = item.get("kind")
        if kind == "role" and set(item) == {"kind", "path", "role"}:
            if (not isinstance(item["path"], str) or
                    item["role"] is not None and
                    not isinstance(item["role"], str)):
                raise ValueError("Invalid role edit.")
            edits.append(RoleEdit(item["path"], item["role"]))
        elif kind == "relation" and set(item) == {
            "kind", "source", "target", "relation", "action",
        }:
            if not all(isinstance(item[key], str) for key in (
                "source", "target", "relation", "action",
            )):
                raise ValueError("Invalid relation edit.")
            edits.append(RelationEdit(item["source"], item["target"],
                                      item["relation"], item["action"]))
        elif kind == "resolve" and set(item) == {"kind", "path", "restore"}:
            if (not isinstance(item["path"], str) or
                    type(item["restore"]) is not bool):
                raise ValueError("Invalid source resolution edit.")
            edits.append(ResolveSourceEdit(item["path"], item["restore"]))
        else:
            raise ValueError("Unknown or malformed source edit.")
    return tuple(edits)


def _preview(project: QAProject, request: dict) -> SourceManifestPreview:
    """Bind a core preview to the revision and digest shown to the editor.

    Parameters
    ----------
    project: QAProject
        Active project, not a client-selected destination.
    request: dict
        Validated envelope with revision, digest and proposed edits.

    Returns
    -------
    SourceManifestPreview
        Core proposal bound to the inspected state.

    Raises
    ------
    ValueError
        If revision, digest or an edit is invalid.
    SourceManifestConflict
        If the organization was changed since the page read it.

    """
    revision, digest = request.get("revision"), request.get("sha256")
    if (type(revision) is not int or revision < 0 or
            not isinstance(digest, str) or
            re.fullmatch(r"[0-9a-f]{64}", digest) is None):
        raise ValueError("Expected source revision and SHA-256 digest.")
    edits = _edits(request.get("edits", []))
    options = {key: request[key] for key in (
        "adopt_type_defaults", "role_mapping", "relation_mapping",
        "adopt_detector_versions",
    ) if key in request}
    if "organization" in request:
        options["organization"] = parse_source_organization(
            request["organization"])
    result = preview_source_manifest(project, edits, **options)
    before = result.before.snapshot
    if (before.manifest.revision != revision or before.sha256 != digest):
        raise SourceManifestConflict("Source manifest changed; inspect again.")
    return result


class SourceOrganizationCommands:
    """Own one opaque, single-use preview for the active engine project.

    Preview state is private to the engine process. The core revalidates
    the saved bytes, inventory, binding and discovery before publication.
    The adapter neither implements a second graph validator nor accepts
    an arbitrary destination workspace from the frontend.

    """

    def __init__(self) -> None:
        """Start without a pending preview."""
        self.pending: tuple[
            str, SourceManifestPreview, dict, str,
        ] | None = None

    def clear(self) -> None:
        """Discard the pending preview on project or inventory changes."""
        self.pending = None

    def execute(self, engine: ChatEngine, request: object) -> None:
        """Dispatch a correlated JSON command to the active core project.

        Parameters
        ----------
        engine: ChatEngine
            Owner of the active session, trace and event sink.
        request: object
            JSON request containing project, operation and request ID.

        Notes
        -----
        Validation and mutation failures emit a failed command outcome.
        A committed mutation is never retried or rolled back because a
        subsequent metadata refresh or trace notification failed.

        """
        fields = request if isinstance(request, dict) else {}
        operation = fields.get("operation")
        response = {key: fields.get(key) for key in (
            "operation", "project", "request_id",
        )}
        trace = engine.project_trace
        command = None
        name = "gui.source_organization"
        trace_error = None
        try:
            if (engine.session is None or engine._answering or
                    getattr(engine.session, "_closed", False) is True):
                raise RuntimeError("Open an idle project first.")
            project = engine.session.project
            path = fields.get("project")
            if (not isinstance(path, str) or not path or
                    not Path(path).is_absolute() or
                    Path(path).resolve() != project.root):
                raise ValueError("A different project is now open.")
            request_id = fields.get("request_id")
            if type(request_id) is not int or request_id < 1:
                raise ValueError("Invalid source organization request ID.")
            allowed = {"inspect": set(), "initialize": set(),
                       "reconcile": set(), "apply": {"preview_id"},
                       "preview": {
                           "revision", "sha256", "edits", "organization",
                           "adopt_type_defaults", "role_mapping",
                           "relation_mapping",
                           "adopt_detector_versions",
                       }}
            if (not isinstance(operation, str) or operation not in allowed
                    or set(fields) - set(response) - allowed[operation]):
                raise ValueError("Unknown or malformed organization command.")
            # Keep replay inputs independent of mutable caller dictionaries.
            fields = json.loads(json.dumps(fields, allow_nan=False))
            response["project"] = str(project.root)
            name += f".{operation}"
            project = _current_project(project)
            command = {"command_id": uuid4().hex, "request": fields}
            if (operation == "apply" and self.pending is not None and
                    fields.get("preview_id") == self.pending[0]):
                command["preview_request"] = self.pending[2]
                command["preview_command_id"] = self.pending[3]
            trace_error = record(trace, name + ".requested", command,
                                 status="started")
            if operation == "inspect":
                data = {"inspection": inspection_payload(
                    inspect_source_manifest(project))}
            elif operation == "preview":
                self.clear()
                preview = _preview(project, fields)
                token = uuid4().hex
                self.pending = (token, preview, fields,
                                command["command_id"])
                data = {
                    "preview_id": token,
                    "inspection": inspection_payload(preview.before),
                    "proposed_source_organization": manifest_data(
                        preview.after),
                    "changed": preview.changed,
                    "discovery": asdict(preview.discovery),
                }
            else:
                data = self._mutate(engine, project, operation, fields)
        except Exception as error:
            data = {"error": str(error), "error_type": type(error).__name__,
                    "conflict": isinstance(error, SourceManifestConflict)}
            if command is not None:
                trace_error = record(trace, name + ".failed", {
                    **command, **data,
                }, status="failed") or trace_error
        else:
            failed = bool(data.get("error"))
            trace_error = record(
                trace, name + (".failed" if failed else ".completed"),
                {**command, **data}, status="failed" if failed else
                "completed",
            ) or trace_error
        if trace_error:
            data["trace_error"] = data.get("trace_error") or trace_error
        engine._send("source_organization", **response, **data)

    def _mutate(self, engine: ChatEngine, project: QAProject,
                operation: str, request: dict) -> dict:
        """Run a core mutation, then refresh metadata without indexing.

        Parameters
        ----------
        engine: ChatEngine
            Active engine and its project trace.
        project: QAProject
            Verified active workspace.
        operation: str
            Apply, initialize or reconcile.
        request: dict
            Validated command envelope.

        Returns
        -------
        dict
            Durable outcome and independent refresh diagnostics.

        Raises
        ------
        SourceManifestConflict
            If there is no preview, or another one than the page names.

        """
        pending = self.pending
        self.clear()
        if operation == "apply":
            if (pending is None or request.get("preview_id") != pending[0]
                    or pending[1].project_root != project.root):
                raise SourceManifestConflict("Preview expired; preview again.")
            result = apply_source_manifest(project, pending[1],
                                           trace=engine.project_trace)
        elif operation == "initialize":
            result = initialize_source_manifest(project,
                                                trace=engine.project_trace)
        else:
            lifecycle = refresh_source_manifest(project,
                                                trace=engine.project_trace)
            data = lifecycle_payload(lifecycle)
            if lifecycle.error:
                return data
            if lifecycle.inspection is not None:
                data.update(snapshot_payload(lifecycle.inspection.snapshot))
            self._refresh(engine, data)
            return data
        data = {**snapshot_payload(result.snapshot), "changed": result.changed,
                "discovery": asdict(result.discovery),
                "trace_error": result.trace_error}
        self._refresh(engine, data)
        return data

    @staticmethod
    def _refresh(engine: ChatEngine, data: dict) -> None:
        """Report post-publication refresh failure separately from commit.

        Parameters
        ----------
        engine: ChatEngine
            Active engine and loaded session.
        data: dict
            Durable outcome, augmented in place with current inspection
            and any post-commit refresh error.

        """
        try:
            result = engine.session.refresh_source_metadata()
            data["inspection"] = inspection_payload(result.inspection)
            engine._send(
                "question_suggestions",
                project=str(engine.session.project.root),
                questions=[asdict(item) for item in result.suggestions],
                welcome=list(result.welcome_prompts),
            )
        except Exception as error:
            data["refresh_error"] = f"{type(error).__name__}: {error}"
            # Keep the committed identity distinct from current inspection.
            # Never downgrade a successful commit to a failed command.
            if "inspection" not in data:
                try:
                    current = inspect_payload(engine.session.project)
                    data["inspection"] = current["inspection"]
                    if current.get("error"):
                        data["refresh_error"] += f"; {current['error']}"
                except Exception as failure:
                    data["inspection"] = None
                    data["refresh_error"] += f"; {failure}"
