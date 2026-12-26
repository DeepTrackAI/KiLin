"""Choose a single current documentary operand without guessing.

Use the shared typed resolver before asking the user to select among
eligible alternatives. Only an unambiguous or explicitly confirmed
operand authorizes the subsequent reading operation.

When nothing names or points back to a document, the user chooses from at
most four eligible files, the likeliest first, each with why it is offered:
the files of the earlier turns ("used in turn 2"), the file whose passages
rank highest for the question ("best match for the question"), the other
files among those passages ("matches the question"), then other files
("in this project"), preferred file types first. Ranking orders the list;
it never chooses. Where nobody can be asked, or the user cancels, the
answer names the best matches and asks for a file.

Key Features
------------
- Shared documentary interpretation and accepted source discovery.
- Explicit user choices for ambiguous single-document operations.
- A short ranked choice list, never a ranked-file guess.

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

from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
import re
from typing import TYPE_CHECKING, Final

from kilin._document_resolution import (
    DocumentResolution, _antecedent, resolve_documents,
)
from kilin.retrievals.document_reading import dominant_path
from kilin.source_views import SourcePolicy
from kilin.tools._shared.search_sources import (
    discover_documents, record_resolution,
)
from kilin.source_eligibility import (
    bibliography_lookup, document_candidate,
)
from kilin.tools._contract import (
    ToolContext, ToolRequest, ToolSourceServices, require_source_services,
)
from kilin.tools._shared.planning import ask_choice

if TYPE_CHECKING:
    from kilin.retrievals.strategies.retrieval_hybrid import HybridResult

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
# Most files offered in a choice list. The list is ranked, so the likeliest
# files are shown; any other file can still be named in the question.
_MAX_CHOICES: Final[int] = 4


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
        File suffixes preferred as the best match and offered first among
        the other files, such as ``(".pdf",)``. Defaults to ``()``.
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
    ranked = resolution.status == "project"
    if ranked:
        eligible = [path for path in sources if path not in avoid]
        eligible.sort(key=lambda path: (
            path.suffix.lower() not in prefer, path.as_posix().casefold(),
        ))
        options = [(path, "in this project") for path in eligible]
    elif resolution.status == "ambiguous" or resolution.resolved:
        if any(path not in sources for path in resolution.paths):
            record_resolution(context, resolution)
            return resolution.message()
        options = [(path, resolution.reason) for path in resolution.paths]
    else:
        record_resolution(context, resolution)
        return resolution.message()

    if not options:
        record_resolution(context, DocumentResolution(
            "unavailable", reason="No eligible documents to select.",
        ))
        return "The project has no eligible indexed document to select."
    if ranked and len(options) == 1:
        path = options[0][0]
        record_resolution(context, DocumentResolution(
            "restricted", (path,), "only eligible document",
        ))
        return path, "only eligible document", False
    if ranked:
        options = _ranked_options(
            request, context, eligible, prefer,
            _ranking(context, policy, services),
        )

    # Ask rather than choosing an arbitrary document by passage dominance:
    # the ranking only orders and explains the options.
    if context.choose is not None:
        index = ask_choice(
            question,
            tuple(f"{path.as_posix()} ({why})" for path, why in options),
            context,
        )
        if index is not None:
            path, why = options[index]
            reason = f"chosen by you ({why})"
            record_resolution(context, DocumentResolution(
                "restricted", (path,), reason,
            ))
            return path, reason, False
    negative = DocumentResolution(
        "ambiguous", tuple(path for path, _ in options),
        "No single document was chosen.",
    )
    record_resolution(context, negative)
    if ranked:
        names = ", ".join(path.as_posix() for path in negative.paths)
        return (f"No single document was chosen. Name one, for example: "
                f"{example}. Best matches: {names}.")
    return negative.message() + f" For example: {example}."


def _ranking(
    context: ToolContext, policy: SourcePolicy,
    services: ToolSourceServices | None,
) -> Callable[[str], list[HybridResult]] | None:
    """Return the ranking service for a choice list.

    Scoped hosts rank within the operation's view, bound only now that a
    list is needed. A host with only the physical inventory ranks every
    chunk; the caller keeps only eligible files.

    Parameters
    ----------
    context: ToolContext
        KíLín's services.
    policy: SourcePolicy
        Accepted role and purpose restrictions of the operation.
    services: ToolSourceServices | None
        Services already bound by the caller, if any.

    Returns
    -------
    callable | None
        ``rank(text)``, or None when a scoped host offers no source view:
        the list is then not ranked.

    """
    if services is not None:
        return services.rank
    if callable(getattr(context, "source_view", None)):
        return require_source_services(context, policy).rank
    if getattr(context, "source_discovery", None) is not None:
        return None
    return getattr(context, "rank", None)


def _ranked_options(
    request: ToolRequest, context: ToolContext, eligible: list[Path],
    prefer: tuple[str, ...],
    rank: Callable[[str], list[HybridResult]] | None,
) -> list[tuple[Path, str]]:
    """Return at most four eligible files, the likeliest first.

    Parameters
    ----------
    request: ToolRequest
        The question, with the earlier turns it points back to.
    context: ToolContext
        KíLín's services (``retrieval_count``).
    eligible: list[pathlib.Path]
        Files that may be offered, preferred types first, then by path.
    prefer: tuple[str, ...]
        Preferred file suffixes.
    rank: callable | None
        Ranking service, or None to offer files without ranking.

    Returns
    -------
    list[tuple[pathlib.Path, str]]
        Files with why each is offered: "used in turn N", "best match for
        the question", "matches the question" or "in this project".

    """
    known = set(eligible)
    candidates: list[tuple[Path, str]] = []
    for turn in request.earlier:
        counts = Counter(path for path in turn.paths if path in known)
        candidates += [(path, f"used in turn {turn.number}")
                       for path, _ in counts.most_common(2)]
    top = [result for result in (rank(request.text) if rank else ())
           if result.chunk.path in known][:context.retrieval_count]
    preferred = [path for path in eligible if path.suffix.lower() in prefer]
    best = dominant_path(top, preferred or None) or dominant_path(top)
    if best is not None:
        candidates.append((best, "best match for the question"))
    matches = [result.chunk.path for result in top]
    matches.sort(key=lambda path: path.suffix.lower() not in prefer)
    candidates += [(path, "matches the question") for path in matches]
    candidates += [(path, "in this project") for path in eligible]
    options: dict[Path, str] = {}
    for path, why in candidates:
        options.setdefault(path, why)
    return list(options.items())[:_MAX_CHOICES]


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
