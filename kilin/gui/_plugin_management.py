"""Translate application-level plugin management into GUI protocol data.

The core owns all installation paths, validation and lifecycle decisions.
This adapter only validates command envelopes, serializes public records,
and correlates replies. It does not open a project or initialize models.

Key Features
------------
- Separate installed, runtime, and pending inventories.
- Explicit trust for candidate Python execution.
- Independent diagnostics when one inventory cannot be read.

Module Structure
----------------
- ``plugin_inventory`` describes current and pending installations.
- ``plugin_command`` dispatches one correlated management request.

Examples
--------
>>> from kilin.gui._plugin_management import plugin_command
>>> reply = plugin_command({"request_id": "1", "operation": "list"})
>>> reply["request_id"]
'1'

"""

from __future__ import annotations

from pathlib import Path

from kilin import plugins
from kilin.versioning import _plugin_inventory, _plugin_record as _record

__all__ = []

_KINDS = ("tool", "project_type")
_PATH_OPERATIONS = ("structure", "validate", "install", "update")


def plugin_inventory() -> dict:
    """Describe installed entries, runtime registrations and pending work.

    Returns
    -------
    dict
        Independent arrays of public core records plus per-inventory
        errors. Installed entries remain manageable if registration fails.

    """

    return _plugin_inventory()


def _candidate(request: dict, kind: str, operation: str) -> Path:
    """Extract the selected source and guard row-specific updates.

    Parameters
    ----------
    request: dict
        Decoded management command.
    kind: str
        Validated plugin category.
    operation: str
        Requested candidate operation.

    Returns
    -------
    pathlib.Path
        Absolute candidate selected by the native file chooser.

    Raises
    ------
    ValueError
        If no absolute path was chosen, or if a replacement has another ID.

    """

    value = request.get("path")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Choose a plugin source first.")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("Choose an absolute plugin source path.")
    if operation == "update":
        name = path.name if kind == "tool" else path.stem
        if request.get("name") != name:
            raise ValueError("The replacement must have the same plugin ID.")
    return path


def _apply(request: dict, operation: str) -> dict:
    """Call the public management API for one validated operation.

    Parameters
    ----------
    request: dict
        Decoded request including kind, source or name and explicit trust.
    operation: str
        Requested operation, other than listing.

    Returns
    -------
    dict
        Validation result or published pending-operation record.

    Raises
    ------
    ValueError
        If the category, the operation or the name is invalid, or if Python
        would run without the user's trust.

    """

    kind = request.get("kind")
    if kind not in _KINDS:
        raise ValueError("Unknown plugin category.")
    if operation in _PATH_OPERATIONS:
        path = _candidate(request, kind, operation)
        if kind == "tool":
            trusted = request.get("trusted", False)
            if operation != "structure" and trusted is not True:
                raise ValueError("Confirm trust before executing Python.")
            if operation in ("structure", "validate"):
                info = plugins.validate_tool(
                    path, trusted=operation == "validate",
                )
                return {"validation": _record(info)}
            method = (plugins.install_tool if operation == "install"
                      else plugins.update_tool)
            change = method(path, trusted=True)
        elif operation in ("structure", "validate"):
            info = plugins.validate_project_type(
                path, bind_tools=operation == "validate",
            )
            return {"validation": _record(info)}
        else:
            method = (plugins.install_project_type if operation == "install"
                      else plugins.update_project_type)
            change = method(path)
        return {"change": _record(change)}
    if operation in ("remove", "cancel"):
        name = request.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("A plugin ID is required.")
        if operation == "cancel":
            plugins.cancel_pending_change(kind, name)
            return {"canceled": True}
        method = (plugins.uninstall_tool if kind == "tool"
                  else plugins.uninstall_project_type)
        return {"change": _record(method(name))}
    raise ValueError("Unknown plugin management operation.")


def plugin_command(request: object) -> dict:
    """Return a correlated reply without touching any open workspace.

    Parameters
    ----------
    request: object
        JSON-decoded frontend request with a string request_id, operation
        and operation-specific fields.

    Returns
    -------
    dict
        Reply envelope. Mutations refresh the inventory even on failure;
        validation reports only on the candidate and never stages it.

    """

    reply = {"request_id": "", "operation": ""}
    try:
        if not isinstance(request, dict):
            raise ValueError("Expected a plugin management request object.")
        for field in ("request_id", "operation"):
            value = request.get(field)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Invalid plugin request {field}.")
            reply[field] = value
        if reply["operation"] != "list":
            reply.update(_apply(request, reply["operation"]))
    except Exception as error:
        reply["error"] = str(error)
    if reply["operation"] in (
        "list", "install", "update", "remove", "cancel",
    ):
        reply["inventory"] = plugin_inventory()
    return reply
