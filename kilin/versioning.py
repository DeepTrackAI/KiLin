"""Collect the authoritative versions of the executing KíLín runtime.

The application, extension contracts, registered plugins and persistent
formats have independent version authorities. This module assembles their
values without maintaining a second set of version declarations.

Key Features
------------

- **One structured inventory**

    Supply JSON-compatible records to Python, the CLI and the desktop.

- **Runtime and pending identities**

    Distinguish active registrations, installed entries and queued changes.
    Preserve unavailable candidates and independent inventory diagnostics.

Module Structure
----------------

- ``version_info``

    Inspect the current runtime's application and component versions.

Examples
--------
>>> import kilin
>>> info = kilin.version_info()
>>> info["application"]["version"] == kilin.__version__
True

"""

from __future__ import annotations

from dataclasses import asdict

__all__ = ["version_info"]


def _plugin_record(info: object) -> dict:
    """Convert a plugin catalog or management record into plain data.

    Parameters
    ----------
    info: object
        Public plugin information, installation or pending-change dataclass.

    Returns
    -------
    dict
        Independent JSON-compatible fields, including computed availability.

    """

    data = asdict(info)
    if "path" in data:
        data["path"] = str(data["path"])
    if hasattr(info, "available"):
        data["available"] = info.available
    for name in ("warnings", "required_tools"):
        if name in data:
            data[name] = list(data[name])
    return data


def _plugin_inventory() -> dict:
    """Inspect runtime, installed and pending plugin identities.

    Returns
    -------
    dict
        Independent inventories, directory and per-inventory diagnostics.

    Notes
    -----
    Initialize the runtime before reading its installed and queued state.
    Initial discovery may activate pending changes through the normal
    lifecycle. Reading the durable queue does not import staged Python.

    """

    from kilin import plugins

    data = {"directory": "", "errors": {}}
    try:
        data["directory"] = str(plugins.plugin_directory())
    except Exception as error:
        data["errors"]["directory"] = str(error)
    for key, reader in (
        ("tools", plugins.list_tools),
        ("project_types", plugins.list_project_types),
        ("installed", plugins.list_installed_plugins),
        ("pending", plugins.pending_changes),
    ):
        try:
            data[key] = [_plugin_record(info) for info in reader()]
        except Exception as error:
            data[key] = []
            data["errors"][key] = str(error)
    return data


def _persistent_formats() -> dict[str, int | str]:
    """Collect the existing format identifiers from their owning modules.

    Returns
    -------
    dict[str, int | str]
        Named format generations and descriptive identifiers. Unnumbered
        formats retain their descriptive markers, not invented generations.

    """

    from kilin import project_behavior, question_suggestions, rag
    from kilin import repository, settings_info, source_card_policy
    from kilin._trace_project import OPERATION_RECORDING_VERSION
    from kilin.conversation_memory import feedback, persistence, remembered
    from kilin.plugins._management import PENDING_OPERATION_FORMAT_VERSION
    from kilin.retrievals.document_headers import DOCUMENT_HEADER_FORMAT
    from kilin.retrievals.source_cards import persistence as cards
    from kilin.retrievals.source_cards.registry import SOURCE_CARD_KINDS
    from kilin.sources.extensions.sources_json import JSON_SOURCE_UNITS_FORMAT
    from kilin.system_testing.comparison import COMPARISON_FORMAT_VERSION
    from kilin.system_testing.reference import REFERENCE_RECEIPT_FORMAT_VERSION
    from kilin.system_testing.replay_management import (
        REPLAY_RECEIPT_FORMAT_VERSION,
    )
    from kilin.system_testing import sweep
    from kilin.workspace import SOURCE_MANIFEST_VERSION
    from kilin.source_manifest import SOURCE_ORGANIZATION_FORMAT

    formats = {
        "operation_recording": OPERATION_RECORDING_VERSION,
        "repository_manifest": repository._MANIFEST_VERSION,
        "managed_source_manifest": SOURCE_MANIFEST_VERSION,
        "source_organization": SOURCE_ORGANIZATION_FORMAT,
        "pending_plugin_operation": PENDING_OPERATION_FORMAT_VERSION,
        "comparison_report": COMPARISON_FORMAT_VERSION,
        "reference_receipt": REFERENCE_RECEIPT_FORMAT_VERSION,
        "replay_receipt": REPLAY_RECEIPT_FORMAT_VERSION,
        "generation_sweep": sweep._FORMAT,
        "source_cards": cards._CARD_FORMAT,
        "source_card_vectors": cards._VECTOR_FORMAT,
        "document_headers": DOCUMENT_HEADER_FORMAT,
        "retrieval_text": rag.RETRIEVAL_TEXT_FORMAT,
        "code_graph": rag.CODE_GRAPH_FORMAT,
        "json_source_units": JSON_SOURCE_UNITS_FORMAT,
        "source_card_source_settings": source_card_policy._OVERRIDES_FORMAT,
        "settings_info": settings_info._FORMAT,
        "question_suggestions": question_suggestions._FORMAT,
        "project_behavior": project_behavior._FORMAT,
        "conversation_memory_feedback": feedback._FORMAT,
        "conversation_memory_index": persistence._FORMAT,
        "conversation_memory_remembered": remembered._FORMAT,
    }
    for identifier in SOURCE_CARD_KINDS.identifiers():
        kind = SOURCE_CARD_KINDS.get(identifier)
        formats[f"source_card.{identifier}.schema"] = kind.schema_version
        formats[f"source_card.{identifier}.validation"] = (
            kind.validation_version
        )
    return dict(sorted(formats.items()))


def version_info() -> dict:
    """Report versions and plugin status for the current runtime.

    Returns
    -------
    dict
        JSON-compatible snapshot with ``application``, ``contracts``,
        ``persistent_formats``, ``directory``, ``tools``, ``project_types``,
        ``installed``, ``pending`` and ``errors``. Catalog records preserve
        their origins, declared versions, fingerprints and diagnostics.
        Installed entries are filesystem observations, not declarations of
        validated versions. Unknown values are None.

    Notes
    -----
    Catalog initialization can import trusted installed plugins and may
    activate queued changes before acquiring a runtime lease. Reporting does
    not initialize models, run tools, or import staged replacement code for
    inspection. Returned records are independent of the captured catalogs.

    """

    import kilin
    from kilin.tools import PLUGIN_API_VERSION

    return {
        "application": {"version": kilin.__version__},
        "contracts": {
            "tool_api": PLUGIN_API_VERSION,
            "project_type_schema": kilin.PROJECT_TYPE_SCHEMA_VERSION,
            "trace_format": kilin.TRACE_FORMAT_VERSION,
        },
        "persistent_formats": _persistent_formats(),
        **_plugin_inventory(),
    }
