"""Resolve physical or documentary scope for exhaustive search tools.

A request about papers searches the documents of their own; one about files
searches every selected file, with supplements and bibliographies. A request
that names files searches these, or if it needs others too, such as "Which
papers give a higher temperature than A?", all of them, the named ones first.
The files are determined before any passage is ranked or scanned. A file that
the request names and that cannot be used stops the search. A document that it
only points back to ("Who paid for it?") can be enough: a tool that answers a
question asks the answering model first, with its best passages.

Key Features
------------
- Bound source selection and pre-fusion ranking.
- Physical membership for literal file searches and bibliography lookup.
- Explicit coverage of selected members without indexed text.

Module Structure
----------------
- ``discover_documents``: the files that a policy permits, with what is
  known about them, before any passage is read.
- ``resolve_tool_documents`` and ``record_resolution``: which documents a
  request means, and the record of this decision.
- ``resolved_search_sources``: resolve a request, then bind its scope.
- ``searched_files``: name the files of a search in its plan.
- ``search_policies``: policies that read permitted linked files too.
- ``linked_parents``: name the files that linked members belong to.
- ``unindexed_sources``: list selected members lacking original passages.

Examples
--------
>>> from kilin.tools._shared.search_sources import search_policies
>>> [policy.purpose for policy in search_policies()]
['document', 'lookup']

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path

from kilin._document_resolution import (
    DocumentResolution, resolve_documents, with_documents_by_kind,
)
from kilin._evidence_provenance import _located_text
from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.source_eligibility import paper_request
from kilin.source_views import SourcePolicy, SourceView
from kilin.tools._contract import (
    ToolContext, ToolRequest, ToolSourceServices, require_source_services,
)
from .enough_evidence import passages_answer
from .planning import all_of

__all__ = [
    "discover_documents",
    "linked_parents",
    "record_resolution",
    "resolve_tool_documents",
    "resolved_search_sources",
    "search_policies",
    "searched_files",
    "unindexed_sources",
]


def discover_documents(
    context: ToolContext, policy: SourcePolicy,
) -> tuple[SourceView, tuple[Path, ...], Mapping[Path, Mapping[str, str]]]:
    """Discover identities before opening any data-bearing source service.

    Parameters
    ----------
    context: ToolContext
        KíLín's services. A host without ``source_discovery`` gives the
        view and the cards of its bound sources instead.
    policy: SourcePolicy
        Purpose and role restrictions of the requested operation.

    Returns
    -------
    tuple[SourceView, tuple[Path, ...], Mapping[Path, Mapping[str, str]]]
        The view under the policy, all selected files, and per file the
        card fields that identify it.

    """

    if context.source_discovery is not None:
        return context.source_discovery(policy)
    view = require_source_services(context, policy).view
    cards = {}
    if context.card is not None:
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

    if context.record_source_resolution is not None:
        context.record_source_resolution(decision)


def resolve_tool_documents(
    request: ToolRequest, context: ToolContext, policy: SourcePolicy,
    *, route: bool = True, widen: bool = False,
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
    route: bool, optional
        Whether the router model may decide if a follow-up is about the
        documents of an earlier turn. Defaults to ``True``.
    widen: bool, optional
        Whether a request that names documents and needs others too means the
        whole project, the named ones first. Defaults to ``False``, for tools
        that read the named documents themselves.

    Returns
    -------
    DocumentResolution
        Positive scope or a reason to stop before ranking.

    """

    view, known, cards = discover_documents(context, policy)
    # A policy for all files has supplements and bibliographies too.
    documents, _, _ = discover_documents(context, SourcePolicy())
    decision = resolve_documents(
        request, context.ask_router, known,
        selected=view.operation.inventory.selected, eligible=view.targets,
        cards=cards, documents=documents.targets, allow_revision=False,
        route=route, widen=widen, chunks=context.chunks,
    )
    if not widen:
        return decision
    return with_documents_by_kind(
        decision, request.question, known, cards=cards,
        documents=documents.targets)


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
    related: tuple[str, ...] = (), answers: bool = False,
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
        from physical lookups, and search the whole project if the request
        needs more than the documents that it names.
    related: tuple[str, ...], optional
        Relations whose directly linked files are read with the documents
        in scope. Ignored with an explicit policy. Defaults to none.
    answers: bool, optional
        Whether the tool answers a question. Then the document of an earlier
        answer that the question points back to is searched alone, if the
        larger model finds the answer in it. Not if the user wants another
        answer than the last one. Defaults to ``False``, for a tool that
        lists or counts something.

    Returns
    -------
    tuple[ToolSourceServices, DocumentResolution]
        Authorized services and the decision that selected their scope. If
        the whole project is searched, the passages of the named documents
        come first.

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
    decision = resolve_tool_documents(
        request, context, policy, widen=by_wording,
    )

    def services_for(decision: DocumentResolution) -> ToolSourceServices:
        """Bind the files of a decision.

        Parameters
        ----------
        decision: DocumentResolution
            Which documents are searched.

        Returns
        -------
        ToolSourceServices
            Their services.

        """

        scope, chosen = decision.scope(), policy
        if (by_wording and policy is lookup and related
                and scope.mode == "restricted" and scope.paths):
            view, _, _ = discover_documents(context, documents)
            independent = {path.as_posix() for path in view.targets}
            chosen = (
                documents if all(path.as_posix() in independent
                                 for path in scope.paths)
                else SourcePolicy(purpose="lookup")
            )
        services = require_source_services(context, chosen, scope)
        if by_wording and scope.mode == "preferred":
            services = _named_first(services, scope.paths)
        return services

    if answers and decision.alone and not request.another_way:
        names = ", ".join(path.name for path in decision.alone.paths)
        context.progress(f"Looking in {names} first")
        ranking = services_for(decision.alone).rank(request.text)
        decision = replace(decision, enough=passages_answer(
            request.question,
            [_located_text(item.chunk) for item in ranking],
            context.ask_judge or context.ask_check or context.ask_router,
            ranked=True,
        ))
    record_resolution(context, decision)
    decision = decision.used()
    return services_for(decision), decision


def _named_first(
    services: ToolSourceServices, paths: Sequence[Path],
) -> ToolSourceServices:
    """Put the passages of the named documents in front of all others.

    Reading in parts begins with them, so they are read even if a limit does
    not allow to read everything. In a ranking, the best passage of each named
    document comes first, and then one of the others and one of theirs in
    turns, so a quick answer from the first ones has both.

    Parameters
    ----------
    services: ToolSourceServices
        Services for the whole project.
    paths: Sequence[pathlib.Path]
        The named documents.

    Returns
    -------
    ToolSourceServices
        The same services with their passages in this order.

    """

    named = {path.as_posix() for path in paths}

    def rank(text: str) -> list[HybridResult]:
        """Rank all passages for a text, and mix them in this way.

        Parameters
        ----------
        text: str
            The text.

        Returns
        -------
        list[HybridResult]
            The passages.

        """

        own: list[HybridResult] = []
        others: list[HybridResult] = []
        for item in services.rank(text):
            (own if item.chunk.path.as_posix() in named
             else others).append(item)
        best = {item.chunk.path: item for item in reversed(own)}
        own.sort(key=lambda item: item is not best[item.chunk.path])
        first = len(best)
        return own[:first] + [
            item for pair in zip_longest(others, own[first:]) for item in pair
            if item is not None
        ]

    return replace(services, rank=rank, chunks=tuple(sorted(
        services.chunks,
        key=lambda chunk: chunk.path.as_posix() not in named,
    )))


def searched_files(number: int, decision: DocumentResolution) -> str:
    """Name the files of a search in its plan, if it is not only for some.

    Parameters
    ----------
    number: int
        How many files are searched.
    decision: DocumentResolution
        The decision about the documents that the request means.

    Returns
    -------
    str
        "All 15 indexed files", or "All 15 indexed files, paper.pdf first".

    """

    text = all_of(number, "indexed file").capitalize()
    if decision.status == "preferred":
        text += f", {', '.join(path.name for path in decision.paths)} first"
    return text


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
