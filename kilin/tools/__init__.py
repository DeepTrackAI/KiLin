"""Tools that intents in a project type can use.

An intent normally retrieves evidence and asks the answering model. An
intent may instead name a tool in ``kilin/project_types/<type>.json``:
``"tool": {"name": "scan_and_list", ...settings}``. The router still
selects the intent; the tool then produces the answer.

Every tool is a package with a ``PLUGIN`` descriptor, a settings dataclass,
``parse_settings`` and ``run``; it owns its ``defaults.json``, its words and
its templates. ``_registry`` finds the tools of KíLín and of the user,
``_contract`` defines what a tool receives and returns, and ``_shared`` has
what several tools need.

This package exposes the public tool API and planning vocabulary without
constructing the registry. Catalog queries load definitions on demand.
The plugin API version is independent of the application version.

Key Features
------------

- **project_inventory**

    Count and list the project's files by type and folder, and which have
    searchable text.

- **scan_and_list**

    List and count every exact mention of a term across the indexed text,
    with source-linked matches and no language-model analysis.

- **batch_classify**

    Sort every exact mention into categories with the answering model in
    batches, validate the labels, and count in Python.

- **batch_review**

    Read one whole document in parts with notes, then answer from them.

- **filter_results**

    Judge each item an earlier answer listed and keep those that match a
    follow-up.

- **find_fact**

    Find a fact, or a complete list, by reading every passage of one paper
    or of every paper.

- **find_passages**

    List every sentence in scope about a topic, copied word for word.

- **paper_overview**

    Summarize one paper in the chat, asking which paper when it is
    unclear.

- **generate_paper_summary**

    Summarize one paper with a report template (for example a research
    briefing), check its structure, and save it to ``outputs/``.

- **project_summary**

    Write one report on all the documents of the project with a template,
    and save it to ``outputs/``.

- **reference_check**

    Match a paper's references to project files, locate its in-text
    citations, and assess citing claims against the cited papers.

- **suggest_reference**

    Suggest papers for a statement from model-assessed passages,
    including confirmed quotations when available.

- **writing_check**

    Check the grammar and style of a document paragraph by paragraph, and
    suggest changes without making them.

- **show_source**

    Show the sentence an earlier answer cited, with its neighbours, and
    explain it without searching again.

- **assistant_guide**

    Say what KíLín can do, with example questions about the project's own
    files.

Module Structure
----------------

- ``Tool``, ``ToolRouting``, ``ToolName`` and ``PLUGIN_API_VERSION``

    The descriptor of a tool, its words for the router, its identifier, and
    the generation of this contract.

- ``ToolRequest``, ``EarlierTurn``, ``ToolContext``, ``ToolTrace``,
  ``ToolSourceServices`` and ``ToolResult``

    What a tool receives and returns.

- ``registered_tools`` and ``tool_choices``

    The tools of this process, and their identifiers.

- ``parse_tool``, ``ToolUse`` and ``run_tool``

    Validate an intent's ``tool`` object, keep the result, and run it.

- ``check_bool``, ``check_choice``, ``check_int``, ``check_source_ids`` and
  ``reject_unknown``

    Checks for the settings of a tool.

- ``ToolPlan``, ``confirm_plan``, ``needs_confirmation`` and ``ask_choice``

    The work that a tool would do, and questions to the user, which are
    recorded.

- ``ConfirmationPolicy``, ``CONFIRMATION_ALWAYS``,
  ``CONFIRMATION_WHEN_LARGE``, ``CONFIRMATION_NEVER`` and
  ``CONFIRMATION_CHOICES``

    When a tool asks the user before running.

- ``PlanChoice``, ``PLAN_CHOICE_CONTINUE``, ``PLAN_CHOICE_QUICK``,
  ``PLAN_CHOICE_CANCEL`` and ``PLAN_CHOICE_CHOICES``

    The user's answer to a plan.

- ``partial_result``, ``IncompleteModelResponse`` and
  ``GenerationCancelled``

    Results of which a part failed, and the two ways in which a model call
    ends without a usable reply.

- ``require_source_services``, ``SourcePolicy``, ``SourceScope``,
  ``SourcePurpose`` and ``ScopeMode``

    Ask for the files that a tool may read, by their roles, relations and
    paths.

- ``SourceView``, ``SourceGroup``, ``SourceOperation``,
  ``UnavailableMember``, ``SourceInventory``, ``SourceFileState``,
  ``SourceGroupCoverage`` and ``group_coverage``

    The files of such a request, grouped by document, the state in which
    they were found, and how much of each document was read.

- ``capture_source_inventory``, ``resolve_source_view``,
  ``validate_source_policy``, ``validate_source_view``,
  ``read_source_bytes`` and ``SourceViewConflict``

    The services of KíLín behind it, and the error when files have changed
    in the meantime.

- ``selected_paths``, ``selected_source_file`` and ``save_output_file``

    The selected files, the path of one of them on the disk, and a new file
    in ``outputs/`` that replaces no other.

- ``WorkspaceResource``, ``template_resource`` and ``templates_folder``

    Files that a tool installs in a new project, and its templates there.

- ``Chunk``, ``CodeEntity``, ``CodeGraph``, ``CodeRelation``,
  ``HybridResult``, ``EvidenceLimits``, ``RetrievalRequest``,
  ``RetrievalResult`` and ``Suggestion``

    Records that the context of a tool has or returns.

Examples
--------
>>> from kilin.tools import registered_tools
>>> print(registered_tools()["scan_and_list"].summary)
List and count every exact mention of the question's terms.

"""

from importlib import import_module

from kilin._model_completion import (
    GenerationCancelled,
    IncompleteModelResponse,
)
from kilin.chunking import Chunk
from kilin.retrievals import CodeEntity, CodeGraph, CodeRelation, HybridResult
from kilin.retrievals.evidence_budget import EvidenceLimits
from kilin.retrievals.requests import (
    RetrievalRequest, RetrievalResult, SourceGroupCoverage, group_coverage,
)
from kilin.source_views import (
    ScopeMode,
    SourcePurpose,
    SourceScope,
    SourcePolicy,
    SourceFileState,
    SourceInventory,
    SourceOperation,
    SourceView,
    SourceGroup,
    UnavailableMember,
    SourceViewConflict,
    capture_source_inventory,
    resolve_source_view,
    validate_source_view,
    validate_source_policy,
    read_source_bytes,
)
from kilin.workspace_resources import (
    WorkspaceResource,
    template_resource,
    templates_folder,
)
from kilin.tools._contract import (
    PLUGIN_API_VERSION,
    EarlierTurn,
    Tool,
    ToolContext,
    ToolSourceServices,
    require_source_services,
    check_source_ids,
    ToolName,
    ToolRequest,
    ToolTrace,
    ToolResult,
    ToolRouting,
    ToolUse,
    check_bool,
    check_choice,
    check_int,
    reject_unknown,
)
from kilin.tools._shared.model_results import partial_result
from kilin.tools._shared.source_access import (
    selected_paths,
    selected_source_file,
)
from kilin.tools._shared.planning import (
    CONFIRMATION_ALWAYS,
    CONFIRMATION_CHOICES,
    CONFIRMATION_NEVER,
    CONFIRMATION_WHEN_LARGE,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_CHOICES,
    PLAN_CHOICE_CONTINUE,
    PLAN_CHOICE_QUICK,
    ConfirmationPolicy,
    PlanChoice,
    ToolPlan,
    ask_choice,
    confirm_plan,
    needs_confirmation,
)
from kilin.tools._registry import (
    parse_tool,
    registered_tools,
    run_tool,
    tool_choices,
)

__all__ = [
    "PLUGIN_API_VERSION",
    "Chunk",
    "CodeEntity",
    "CodeGraph",
    "CodeRelation",
    "EvidenceLimits",
    "GenerationCancelled",
    "HybridResult",
    "IncompleteModelResponse",
    "RetrievalRequest",
    "RetrievalResult",
    "ScopeMode",
    "SourcePurpose",
    "SourceScope",
    "SourcePolicy",
    "SourceFileState",
    "SourceInventory",
    "SourceOperation",
    "SourceView",
    "SourceGroup",
    "UnavailableMember",
    "SourceViewConflict",
    "capture_source_inventory",
    "resolve_source_view",
    "validate_source_view",
    "validate_source_policy",
    "read_source_bytes",
    "SourceGroupCoverage",
    "group_coverage",
    "Suggestion",
    "ToolRouting",
    "WorkspaceResource",
    "template_resource",
    "templates_folder",
    "ask_choice",
    "check_bool",
    "check_choice",
    "check_int",
    "confirm_plan",
    "registered_tools",
    "partial_result",
    "selected_paths",
    "selected_source_file",
    "save_output_file",
    "reject_unknown",
    "tool_choices",
    "CONFIRMATION_ALWAYS",
    "CONFIRMATION_CHOICES",
    "CONFIRMATION_NEVER",
    "CONFIRMATION_WHEN_LARGE",
    "PLAN_CHOICE_CANCEL",
    "PLAN_CHOICE_CHOICES",
    "PLAN_CHOICE_CONTINUE",
    "PLAN_CHOICE_QUICK",
    "ConfirmationPolicy",
    "EarlierTurn",
    "PlanChoice",
    "Tool",
    "ToolContext",
    "ToolSourceServices",
    "require_source_services",
    "check_source_ids",
    "ToolName",
    "ToolPlan",
    "ToolRequest",
    "ToolTrace",
    "ToolResult",
    "ToolUse",
    "needs_confirmation",
    "parse_tool",
    "run_tool",
]


def __getattr__(name: str) -> object:
    """Resolve shared public helpers only on demand.

    Parameters
    ----------
    name: str
        Requested module attribute.

    Returns
    -------
    object
        The requested deferred export.

    Raises
    ------
    AttributeError
        If the module does not provide the requested attribute.

    """

    if name == "Suggestion":
        return getattr(import_module("kilin.question_suggestions"), name)
    if name == "save_output_file":
        return getattr(
            import_module("kilin.tools._shared.outputs"), name
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
