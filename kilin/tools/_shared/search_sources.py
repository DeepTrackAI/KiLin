"""Resolve physical or documentary scope for exhaustive search tools.

Use the accepted source generation before any passage ranking or scan.
Physical requests retain file-level counts; paper requests enumerate only
independent current document targets. Explicit restrictions never widen.

Key Features
------------
- Bound source selection and pre-fusion ranking.
- Physical membership for literal file searches and bibliography lookup.
- Explicit coverage of selected members without indexed text.

Module Structure
----------------
- ``search_sources``: choose a project-wide or named source view.
- ``search_policies``: policies that read permitted linked files too.
- ``linked_parents``: name the files that linked members belong to.
- ``restrict_sources``: bind a narrower view without changing its policy.
- ``unindexed_sources``: list selected members lacking original passages.

Examples
--------
>>> from kilin.tools._shared.search_sources import restrict_sources
>>> callable(restrict_sources)
True

"""

from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping, Sequence

from kilin._document_resolution import DocumentResolution, resolve_documents
from kilin.source_eligibility import paper_request
from kilin.source_views import SourcePolicy, SourceScope, SourceView
from kilin.tools._contract import (
    ToolContext, ToolRequest, ToolSourceServices, require_source_services,
)

__all__ = [
    "linked_parents", "restrict_sources", "search_policies",
    "search_sources", "unindexed_sources",
]


def discover_documents(
    context: ToolContext, policy: SourcePolicy,
    services: ToolSourceServices | None = None,
) -> tuple[SourceView, tuple[Path, ...], Mapping[Path, Mapping[str, str]]]:
    """Discover identities before opening any data-bearing source service.

    Compatibility hosts may expose only the existing bound-service API.
    They still apply the same resolution before ranking or model use.

    Parameters
    ----------
    context: ToolContext
        Host supporting accepted source-discovery or binding services.
    policy: SourcePolicy
        Purpose and role restrictions of the requested operation.
    services: ToolSourceServices | None, optional
        Previously bound compatibility-host view, if supplied.

    Returns
    -------
    tuple
        Policy view, known physical identities and identifying metadata.

    """
    if getattr(context, "source_discovery", None) is not None:
        return context.source_discovery(policy)
    services = services or require_source_services(context, policy)
    view = services.view
    cards = {}
    if getattr(context, "card", None) is not None:
        for path in view.candidates:
            fields = context.card(path)
            if isinstance(fields, Mapping):
                cards[path] = fields
    return view, view.operation.inventory.selected, cards


def record_resolution(
    context: ToolContext, decision: DocumentResolution,
) -> None:
    """Publish a decision to the host's accepted-generation trace.

    Parameters
    ----------
    context: ToolContext
        Host that may expose the diagnostic recording callback.
    decision: DocumentResolution
        Positive or negative documentary interpretation.

    """
    if getattr(context, "record_source_resolution", None) is not None:
        context.record_source_resolution(decision)


def resolve_tool_documents(
    request: ToolRequest, context: ToolContext, policy: SourcePolicy,
    *, services: ToolSourceServices | None = None,
    allow_revision: bool = False, route: bool = True,
) -> DocumentResolution:
    """Apply the shared documentary resolver under the tool's policy.

    Parameters
    ----------
    request: ToolRequest
        Original request and eligible earlier turns.
    context: ToolContext
        Host owning the accepted workspace and index generation.
    policy: SourcePolicy
        Restrictions on the documentary operands to resolve.
    services: ToolSourceServices | None, optional
        Previously bound compatibility-host view.
    allow_revision: bool, optional
        Recognize output-only revisions; defaults to False for tools.
    route: bool, optional
        Enable the existing topical follow-up router fallback.

    Returns
    -------
    DocumentResolution
        Positive scope or a reason to stop before ranking.

    """
    view, known, cards = discover_documents(context, policy, services)
    return resolve_documents(
        request, context.ask_router, known,
        selected=view.operation.inventory.selected, eligible=view.targets,
        cards=cards, allow_revision=allow_revision, route=route,
    )


def search_policies(
    related: tuple[str, ...] = (),
) -> tuple[SourcePolicy, SourcePolicy]:
    """Return the policies of a paper request and of a physical lookup.

    A documentary view reads its evidence members and a lookup view its
    lookup members, so each policy declares the relations for its purpose.

    Parameters
    ----------
    related: tuple[str, ...], optional
        Relations whose directly linked files belong to the operation.

    Returns
    -------
    tuple[SourcePolicy, SourcePolicy]
        The document policy and the lookup policy.

    """
    return (
        SourcePolicy(purpose="document", related_evidence=related),
        SourcePolicy(purpose="lookup", related_lookup=related),
    )


def linked_parents(
    services: ToolSourceServices,
) -> dict[Path, tuple[Path, ...]]:
    """Map each linked member of a view to the files it is linked to.

    Parameters
    ----------
    services: ToolSourceServices
        Bound view, whose groups already follow only permitted relations.

    Returns
    -------
    dict[pathlib.Path, tuple[pathlib.Path, ...]]
        Linked files with their anchors, in view order.

    """
    parents: dict[Path, list[Path]] = {}
    for group in services.view.groups:
        for member in dict.fromkeys((*group.evidence, *group.lookup)):
            if member != group.anchor:
                parents.setdefault(member, []).append(group.anchor)
    return {path: tuple(anchors) for path, anchors in parents.items()}


def resolved_search_sources(
    request: ToolRequest, context: ToolContext,
    *, policy: SourcePolicy | None = None,
    related: tuple[str, ...] = (),
) -> tuple[ToolSourceServices, DocumentResolution]:
    """Resolve first, then bind only the authorized physical scope.

    Parameters
    ----------
    request: ToolRequest
        Actual request, with source operands distinct from search text.
    context: ToolContext
        Accepted operation host.
    policy: SourcePolicy | None, optional
        Explicit scope policy. By default, distinguish paper requests
        from physical lookups.
    related: tuple[str, ...], optional
        Relations whose directly linked files are read with the documents
        in scope. Ignored with an explicit policy. Defaults to none.

    Returns
    -------
    tuple[ToolSourceServices, DocumentResolution]
        Authorized services and the decision that selected their scope.

    Notes
    -----
    Named files are treated as in an ordinary search. Naming documents
    also reads the files linked to them, whatever the question's wording.
    Naming a dependent file or a bibliography reads exactly the named
    files. Bibliographies are never read as linked files of a document.

    """
    documents, lookup = search_policies(related)
    by_wording = policy is None
    if by_wording:
        policy = documents if paper_request(request.question) else lookup
    decision = resolve_tool_documents(request, context, policy)
    record_resolution(context, decision)
    scope = decision.scope()
    if (by_wording and policy is lookup and related
            and scope.mode == "restricted" and scope.paths):
        view, _, _ = discover_documents(context, documents)
        independent = {path.as_posix() for path in view.targets}
        policy = (
            documents if all(path.as_posix() in independent
                             for path in scope.paths)
            else SourcePolicy(purpose="lookup")
        )
    return require_source_services(context, policy, scope), decision


def search_sources(
    request: ToolRequest, context: ToolContext,
) -> ToolSourceServices:
    """Bind the resolved scope or raise a typed resolution conflict.

    Parameters
    ----------
    request: ToolRequest
        Original documentary or physical-search request.
    context: ToolContext
        Host owning accepted source metadata and binding services.

    Returns
    -------
    ToolSourceServices
        Services constrained to the positive resolution.

    """
    return resolved_search_sources(request, context)[0]


def restrict_sources(
    context: ToolContext, services: ToolSourceServices,
    paths: Sequence[Path],
) -> ToolSourceServices:
    """Bind exact physical operands under the already accepted policy.

    Parameters
    ----------
    context: ToolContext
        Host for the same operation.
    services: ToolSourceServices
        Existing project or restricted selection.
    paths: Sequence[pathlib.Path]
        Selected operands, including an intentional empty restriction.

    Returns
    -------
    ToolSourceServices
        A restricted view, without ranking excluded members.

    """
    allowed = {path.as_posix() for path in services.view.targets}
    if any(path.as_posix() not in allowed for path in paths):
        raise ValueError("Source scope contains an ineligible operand.")
    return require_source_services(
        context, services.view.operation.policy,
        SourceScope("restricted", tuple(paths)),
    )


def unindexed_sources(services: ToolSourceServices) -> tuple[Path, ...]:
    """List selected physical files without searchable passages.

    Parameters
    ----------
    services: ToolSourceServices
        Final view; excluded files are not coverage omissions.

    Returns
    -------
    tuple[pathlib.Path, ...]
        Selected members lacking indexed text.

    """
    return tuple(item.path for item in services.files if not item.indexed)
