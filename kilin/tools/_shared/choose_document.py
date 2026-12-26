"""Choose a single current documentary operand without guessing.

Use the shared typed resolver before asking the user to select among
eligible alternatives. Only an unambiguous or explicitly confirmed
operand authorizes the subsequent reading operation.

Key Features
------------
- Shared documentary interpretation and accepted source discovery.
- Explicit user choices for ambiguous single-document operations.
- Clarification rather than an arbitrary ranked-file guess.

Module Structure
----------------
- ``choose_document``: select one source or return a clarification.
- ``earlier_file``: resolve the linked documentary antecedent.
- ``document_scope``: return a typed documentary resolution.

Examples
--------
>>> from kilin.tools._shared.choose_document import document_scope
>>> callable(document_scope)
True

"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
import re
from typing import Final

from kilin._document_resolution import (
    DocumentResolution, _antecedent, resolve_documents,
)
from kilin.source_views import SourcePolicy
from kilin.tools._shared.search_sources import (
    discover_documents, record_resolution,
)
from kilin.source_eligibility import (
    bibliography_lookup, document_candidate,
)
from kilin.tools._contract import ToolContext, ToolRequest, ToolSourceServices
from kilin.tools._shared.planning import ask_choice

__all__ = [
    "choose_document",
    "document_scope",
    "earlier_file",
]

# One matched paper is not a complete scope for a comparison whose other
# target may be unresolved. Do not spend an additional router model call.
_COMPARISON: Final[re.Pattern[str]] = re.compile(
    r"\b(?:compar(?:e|es|ed|ing|ison|isons)|contrast(?:s|ed)?"
    r"|differ(?:s|ent|ences)?|versus|vs\.?|between)\b",
    re.IGNORECASE,
)
_MULTIPLE_TARGETS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:all|each|every|both|these|those|other|several|multiple)\b"
    r"(?:\W+\w+){0,2}\W+(?:papers?|articles?|studies|documents?"
    r"|sources?|pdfs?)\b",
    re.IGNORECASE,
)


def choose_document(
    request: ToolRequest,
    context: ToolContext,
    *,
    question: str,
    example: str,
    prefer: tuple[str, ...] = (),
    avoid: frozenset[Path] = frozenset(),
    paper_only: bool = False,
    services: ToolSourceServices | None = None,
    allow_unindexed: bool = False,
    policy: SourcePolicy | None = None,
    decision: DocumentResolution | None = None,
) -> tuple[Path, str, bool] | str:
    """Choose one indexed source file for a request.

    Parameters
    ----------
    request: ToolRequest
        The question, with the earlier turns it points back to.
    context: ToolContext
        KíLín's services.
    question: str
        What to ask when the file is unclear, such as "Which paper should
        I turn into a research briefing?".
    example: str
        A request that names a file, for the answer after a cancel, such as
        "turn smith2020.pdf into a research briefing".
    prefer: tuple[str, ...], optional
        File suffixes offered first, such as ``(".pdf",)``. Defaults to
        ``()``.
    avoid: frozenset[pathlib.Path], optional
        Files not to choose or offer unless the question names them, such
        as the papers already discussed when the user asks for "another
        paper". Defaults to an empty set.
    paper_only: bool, optional
        Require independent documents even for an explicit bibliography
        operand. Defaults to False (explicit file lookup is permitted).
    services: ToolSourceServices | None, optional
        Bound target view and ranking service. Defaults to None for
        existing physical-document consumers.
    allow_unindexed: bool, optional
        Include eligible anchors without indexed passages for group reading.
    policy: SourcePolicy | None, optional
        Accepted role and purpose restrictions.
    decision: DocumentResolution | None, optional
        Previously resolved operands for this operation.

    Returns
    -------
    tuple[pathlib.Path, str, bool] | str
        The file, reason and False (selection is never a guess), or a
        clarification when no precise operand was selected.

    """

    policy = policy or SourcePolicy(
        purpose="lookup" if bibliography_lookup(request.question)
        and not paper_only else "document",
    )
    if (services is not None or getattr(context, "source_view", None)
            or getattr(context, "source_discovery", None)):
        view, known, cards = discover_documents(context, policy, services)
        selected = view.operation.inventory.selected
        sources = list(view.targets)
        if not allow_unindexed:
            indexed = {item.path for item in view.operation.inventory.files
                       if item.indexed}
            sources = [path for path in sources if path in indexed]
    else:
        selected = known = tuple(dict.fromkeys(
            chunk.path for chunk in context.chunks
        ))
        sources = list(selected)
        cards = {}
    if paper_only or policy.purpose == "document":
        sources = [path for path in sources if document_candidate(path)]
    resolution = decision or resolve_documents(
        request, context.ask_router, known, selected=selected,
        eligible=sources, cards=cards, allow_revision=False,
    )
    if (paper_only and resolution.paths and any(
        not document_candidate(path) for path in resolution.paths
    )):
        record_resolution(context, resolution)
        return "A bibliography is not an independent paper."
    if resolution.status == "restricted" and len(resolution.paths) == 1:
        record_resolution(context, resolution)
        return resolution.paths[0], resolution.reason, False
    if resolution.status == "project":
        options = [path for path in sources if path not in avoid]
        options.sort(key=lambda path: (
            path.suffix.lower() not in prefer, path.as_posix().casefold(),
        ))
        why = "in this project"
    elif resolution.status == "ambiguous" or resolution.resolved:
        options = list(resolution.paths)
        if any(path not in sources for path in options):
            record_resolution(context, resolution)
            return resolution.message()
        why = resolution.reason
    else:
        record_resolution(context, resolution)
        return resolution.message()

    if not options:
        record_resolution(context, DocumentResolution(
            "unavailable", reason="No eligible documents to select.",
        ))
        return "The project has no eligible indexed document to select."
    if resolution.status == "project" and len(options) == 1:
        path = options[0]
        record_resolution(context, DocumentResolution(
            "restricted", (path,), "only eligible document",
        ))
        return path, "only eligible document", False

    # Ask rather than choosing an arbitrary document by passage dominance.
    if context.choose is not None:
        index = ask_choice(
            question, tuple(f"{path.as_posix()} ({why})" for path in options),
            context,
        )
        if index is not None:
            path = options[index]
            reason = f"chosen by you ({why})"
            record_resolution(context, DocumentResolution(
                "restricted", (path,), reason,
            ))
            return path, reason, False
    negative = DocumentResolution(
        "ambiguous", tuple(options),
        "No single document was chosen.",
    )
    record_resolution(context, negative)
    return negative.message() + f" For example: {example}."


def earlier_file(
    request: ToolRequest, sources: list[Path], known: set[Path],
    *, authors: bool = True,
) -> tuple[Path, str] | None:
    """Return the file the newest earlier turn names or clearly discusses.

    Parameters
    ----------
    request: ToolRequest
        The question, with the earlier turns it points back to.
    sources: list[pathlib.Path]
        Indexed files.
    known: set[pathlib.Path]
        The same files, as a set.
    authors: bool, optional
        Allow author-prefix inference in earlier questions. Defaults to
        ``True``. Explicit filenames and evidence-based focus are
        considered independently of this setting.

    Returns
    -------
    tuple[pathlib.Path, str] | None
        The file and why, or None when no earlier turn settles one.

    """

    decision = _antecedent(request, sources, {}, authors)
    if decision.resolved and decision.paths[0] in known:
        return decision.paths[0], decision.reason
    return None


def document_scope(
    request: ToolRequest,
    ask_router: Callable[[str, str, int], str],
    sources: list[Path],
    cards: Mapping[Path, Mapping[str, str]] | None = None,
    *, authors: bool = True,
) -> DocumentResolution:
    """Return a typed decision for the original documentary request.

    Parameters
    ----------
    request: ToolRequest
        Original request and eligible earlier turns.
    ask_router: callable
        Existing router fallback for ambiguous topical follow-ups.
    sources: list[pathlib.Path]
        Source identities considered by this caller.
    cards: mapping | None, optional
        Accepted identifying metadata.
    authors: bool, optional
        Permit author-prefix inference for documentary requests.

    Returns
    -------
    DocumentResolution
        Interpretation that distinguishes project-wide requests from
        unsuccessful operand resolution.

    """

    return resolve_documents(
        request, ask_router, sources, cards=cards, authors=authors,
    )
