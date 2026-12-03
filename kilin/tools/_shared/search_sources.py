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
from collections.abc import Sequence

from kilin.retrievals.document_reading import named_paths
from kilin.source_eligibility import paper_request
from kilin.source_views import SourcePolicy, SourceScope
from kilin.tools._contract import (
    ToolContext, ToolRequest, ToolSourceServices, require_source_services,
)

__all__ = ["search_sources", "restrict_sources", "unindexed_sources"]


def search_sources(
    request: ToolRequest, context: ToolContext,
) -> ToolSourceServices:
    """Bind the project scope for a paper or physical-file search.

    Parameters
    ----------
    request: ToolRequest
        User wording determines documentary versus literal physical scope.
    context: ToolContext
        Host that owns the accepted semantic and indexed generation.

    Returns
    -------
    ToolSourceServices
        Bound project selection. Named ineligible documentary files produce
        an empty restriction rather than silently searching other files.

    """
    policy = SourcePolicy(
        purpose="document" if paper_request(request.question) else "lookup",
    )
    services = require_source_services(context, policy)
    # A named physical file must not disappear from the document operands
    # just because it cannot be treated as an independent publication.
    selected = services.view.operation.inventory.selected
    named = named_paths(request.question, selected, authors=True)
    eligible = {path.as_posix() for path in services.view.targets}
    if any(path.as_posix() not in eligible for path in named):
        return restrict_sources(context, services, ())
    return services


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
