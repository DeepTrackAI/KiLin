"""Choose the source document a request is about, or ask the user.

``document_scope`` serves tools that may work on the whole project or on
one document (listing mentions, finding passages): it returns the one
document a request is limited to, or none. ``choose_document`` serves tools
that always need one document (a briefing, reading a paper in full).

Tools that work on one document (reading a whole paper, turning a paper
into a briefing) must not guess which one is meant. ``choose_document``
uses, in order:

1. a file the question names, by path, name, stem, or author ("Smith's
   paper", "smith20" for ``smith2020.pdf``);
2. the earlier turns the question points back to, newest first: a file
   named in that turn's question, or the file its evidence comes from
   (all of it, or at least three passages and 60% of them). The router model
   confirms that the request means that same file; when it asks for a
   different one ("another paper", "a different study", "the next one"),
   the files of the earlier turns are left out;
3. otherwise the user is asked, with up to four candidates: the files of
   the earlier turns and the best matches for the question. When the user
   cancels, the answer asks them to name the file. Where nobody can be
   asked (notebooks), the best match is used and marked as a guess.

``document_scope`` uses the same first two steps, but the router model
chooses between the whole project (ALL), the earlier file (SAME), and a
different file (DIFFERENT); anything but a clear SAME means the whole
project, and it never asks the user. Ordinary RAG callers can disable
author-prefix inference in both the current and earlier questions via
``authors=False``; explicit file names and earlier evidence still apply.

The router model only confirms or rejects a file found by these rules; it
never names a file itself. When the router call fails, ``choose_document``
keeps the earlier file and ``document_scope`` searches the whole project.

Key Features
------------

- **Named files first**

    A file the question names settles the choice without a model call.

- **Earlier turns**

    "That paper" means the file an earlier turn named or clearly
    discussed, when the router model agrees.

- **Asking instead of guessing**

    When the file is unclear, the user picks from a short list; only
    callers that cannot ask receive a marked guess.

Module Structure
----------------

- ``choose_document``

    Choose one indexed source file for a request.

- ``earlier_file``

    Return the file the newest earlier turn names or clearly discusses.

- ``means_same_file``

    Ask the router model whether a request means an earlier file.

- ``document_scope``

    Return the documents a request is limited to, if any.

Examples
--------
>>> from kilin.tools._shared.choose_document import choose_document
>>> chosen = choose_document(
...     request,
...     context,
...     question="Which paper should I turn into a research briefing?",
...     example="turn smith2020.pdf into a research briefing",
...     prefer=(".pdf",),
... )
>>> if isinstance(chosen, str):
...     answer = chosen
... else:
...     path, reason, guessed = chosen

``request`` and ``context`` are the ``ToolRequest`` and ``ToolContext`` a
tool's ``run`` receives.

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
import re
from typing import Final

from kilin.source_eligibility import (
    bibliography_lookup, document_candidate, paper_request,
)
from kilin.retrievals.document_reading import dominant_path, named_paths
from kilin.retrievals.source_descriptions import described_sources
from kilin.tools._contract import ToolContext, ToolRequest, ToolSourceServices
from kilin.tools._shared.planning import ask_choice

__all__ = [
    "choose_document",
    "document_scope",
    "earlier_file",
    "means_same_file",
]

# A file "dominates" an earlier turn's evidence with at least this many
# passages and this share of them.
_DOMINANT_PASSAGES: Final[int] = 3
_DOMINANT_SHARE: Final[float] = 0.6
# Most files offered when the user is asked to choose.
_MAX_CHOICES: Final[int] = 4
# Reason for a file the question names; options with it are never left out.
_NAMED_IN_QUESTION: Final[str] = "named in the question"
_DESCRIBED_IN_QUESTION: Final[str] = "described in the question"
# A pronoun for the document the earlier turns were about.
_POINTS_BACK: Final[re.Pattern[str]] = re.compile(
    r"\b(?:it|its|itself)\b", re.IGNORECASE
)
# Router reply words. The prompts below ask for exactly these words, so
# change both together.
_REPLY_ALL: Final[str] = "ALL"
_REPLY_SAME: Final[str] = "SAME"
_REPLY_DIFFERENT: Final[str] = "DIFFERENT"
# Longest router reply; one word is expected.
_ROUTER_REPLY_TOKENS: Final[int] = 8
# Wording that clearly means one document ("its limitations", "that
# study") or several ("these articles", "the other papers"). Clear wording
# decides without the router model, which tends to answer ALL.
_ONE_DOCUMENT: Final[re.Pattern[str]] = re.compile(
    r"\b(?:it|its|itself)\b"
    r"|\b(?:this|that|the same|the) (?:paper|study|article|work|document"
    r"|pdf|manuscript|preprint|publication)\b",
    re.IGNORECASE,
)
_SEVERAL_DOCUMENTS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:all|each|every|both|these|those|other|others|another"
    r"|different|papers|articles|studies|documents|sources|pdfs"
    r"|collection|project)\b",
    re.IGNORECASE,
)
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

    Returns
    -------
    tuple[pathlib.Path, str, bool] | str
        The file, why it was chosen, and whether it is a guess (only where
        nobody can be asked); or a message to answer with when no file
        fits or the user cancelled.

    """

    chunks = context.chunks if services is None else services.chunks
    sources = list(dict.fromkeys(chunk.path for chunk in chunks))
    if services is not None:
        names = {path.as_posix() for path in services.view.targets}
        sources = (list(services.view.targets) if allow_unindexed else
                   [path for path in sources if path.as_posix() in names])
        selected = services.view.operation.inventory.selected
        named = named_paths(request.question, list(selected))
        allowed = {path.as_posix() for path in sources}
        if named and any(path.as_posix() not in allowed for path in named):
            return "The named file is not an eligible indexed paper."

    explicit_lookup = bibliography_lookup(request.question)
    if paper_only and explicit_lookup:
        named = named_paths(request.question, sources)
    else:
        named = []
    if named and not any(document_candidate(path) for path in named):
        return (
            "A bibliography is not an independent paper. Name the paper "
            "instead, or ask to inspect the bibliography entries."
        )
    if paper_only or not explicit_lookup:
        sources = [path for path in sources if document_candidate(path)]
    if (chunks or services is not None) and not sources:
        return "The project has no eligible indexed document to select."
    known = set(sources)
    hits = named_paths(request.question, sources, authors=True)
    if len(hits) == 1:
        return hits[0], _NAMED_IN_QUESTION, False

    candidates: list[tuple[Path, str]] = [
        (path, _NAMED_IN_QUESTION) for path in hits
    ]
    if not hits:
        earlier = earlier_file(request, sources, known)
        if earlier is not None and earlier[0] not in avoid:
            if means_same_file(context, request.question, earlier[0]):
                return earlier[0], earlier[1], False
            # A different file: leave out every file of the earlier turns.
            avoid = avoid | {
                path for turn in request.earlier for path in turn.paths
            }

        for turn in request.earlier:
            counts = Counter(path for path in turn.paths if path in known)
            candidates += [
                (path, f"used in turn {turn.number}")
                for path, _ in counts.most_common(2)
            ]

        ranked = []
        if sources:
            rank = context.rank if services is None else services.rank
            ranked = rank(request.text)
        top = [result for result in ranked if result.chunk.path in known]
        top = top[: context.retrieval_count]
        preferred = [
            path for path in sources if path.suffix.lower() in prefer
        ]
        best = dominant_path(top, preferred or None) or dominant_path(top)
        if best is not None:
            candidates.append((best, "best match for the question"))
        matches = [result.chunk.path for result in top]
        matches.sort(key=lambda path: path.suffix.lower() not in prefer)
        candidates += [(path, "matches the question") for path in matches]

    options: list[tuple[Path, str]] = []
    for path, why in candidates:
        if path in avoid and why != _NAMED_IN_QUESTION:
            continue
        if path not in {chosen for chosen, _ in options}:
            options.append((path, why))

    if len(options) < _MAX_CHOICES and not hits:
        # Fill the list with other files of the preferred types, so the
        # user always has something to pick from.
        listed = {path for path, _ in options}
        options += [
            (path, "in this project")
            for path in sorted(
                sources, key=lambda source: (
                    source.suffix.lower() not in prefer if allow_unindexed
                    else False, source.as_posix().casefold()
                    if allow_unindexed else source.name.casefold(),
                )
            )
            if path not in listed
            and path not in avoid
            and (allow_unindexed or not prefer
                 or path.suffix.lower() in prefer)
        ]

    options = options[:_MAX_CHOICES]
    names = ", ".join(
        path.as_posix() if allow_unindexed else path.name
        for path, _ in options
    )
    if not options:
        return (
            f"I couldn't tell which file you mean. Name it, for example: "
            f"{example}."
        )

    if allow_unindexed and len(hits) > 1 and context.choose is None:
        return f"Name one document to read. Matching files: {names}."

    if context.choose is not None:
        index = ask_choice(
            question,
            tuple(
                f"{path.as_posix() if allow_unindexed else path.name} ({why})"
                for path, why in options
            ),
            context,
        )
        if index is None:
            return (
                f"No file was chosen, so I stopped. Tell me which one you "
                f"mean, for example: {example}. Files that match your "
                f"question: {names}."
            )
        path, why = options[index]
        return path, f"chosen by you ({why})", False

    path, why = options[0]
    return path, why, True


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

    for turn in request.earlier:
        named = named_paths(turn.question, sources, authors=authors)
        if len(named) == 1:
            return named[0], f"named in turn {turn.number}"

        counts = Counter(path for path in turn.paths if path in known)
        if not counts:
            continue
        path, count = counts.most_common(1)[0]
        # All of a turn's evidence from one file, or most of plenty of it.
        if len(counts) == 1 or (
            count >= _DOMINANT_PASSAGES
            and count >= _DOMINANT_SHARE * sum(counts.values())
        ):
            return path, f"the file discussed in turn {turn.number}"

    return None


def means_same_file(
    context: ToolContext, question: str, path: Path
) -> bool:
    """Ask the router model whether a request means an earlier file.

    Parameters
    ----------
    context: ToolContext
        KíLín's services (``ask_router``).
    question: str
        The request.
    path: pathlib.Path
        The file the conversation was about.

    Returns
    -------
    bool
        False when the request asks for a different file ("another
        paper", "a different study"); a failed or unclear reply keeps the
        earlier file.

    """

    system = (
        "You decide which document a request is about. You reply with "
        "SAME or DIFFERENT only."
    )
    prompt = f"""The conversation was just about {path.name}.

New request: {question}

Does the new request mean {path.name} (SAME), or ask for a different
document (DIFFERENT)?"""
    try:
        reply = context.ask_router(system, prompt, _ROUTER_REPLY_TOKENS)
    except Exception:  # Keep the earlier file when the router fails.
        return True

    return _REPLY_DIFFERENT not in reply.upper()


def document_scope(
    request: ToolRequest,
    ask_router: Callable[[str, str, int], str],
    sources: list[Path],
    cards: Mapping[Path, Mapping[str, str]] | None = None,
    *, authors: bool = True,
) -> tuple[list[Path], str | None]:
    """Return the documents a request is limited to, if any.

    Parameters
    ----------
    request: ToolRequest
        The question, with the earlier turns it points back to.
    ask_router: Callable[[str, str, int], str]
        Asks the router model (``ToolContext.ask_router``); the answering
        session passes its own, so answers and tools decide alike.
    sources: list[pathlib.Path]
        Indexed files.
    cards: Mapping[pathlib.Path, Mapping[str, str]] | None, optional
        Source-card metadata (``title``, ``year``) by file, for documents
        the question describes ("the 2017 paper", "the earlier BRAPH
        framework"). Defaults to None: descriptions are not resolved.
    authors: bool, optional
        Allow author-prefix inference in both the current and earlier
        questions. Defaults to ``True``. Code-oriented callers can disable
        this inference while retaining explicit filenames, described
        documents and evidence-based focus.

    Returns
    -------
    tuple[list[pathlib.Path], str | None]
        Files the question names or describes (``described_sources``),
        including the earlier file when the question says "it". If a
        comparison leaves another target unresolved, no narrow scope is
        selected. Otherwise, a file referred to in earlier turns can be
        selected, or no scope is returned (the whole project). The second
        value records why a scope was chosen.

    Notes
    -----
    Clear wording decides without the router model: words for several
    documents ("these articles", "the other papers", "all") mean the whole
    project, and words for one document ("its limitations", "that study")
    mean the earlier file. The router model judges only the remaining
    requests.

    """

    if paper_request(request.question):
        sources = [path for path in sources if document_candidate(path)]
    named = named_paths(request.question, sources, authors=authors)
    indexed = set(sources)
    described = described_sources(
        request.question,
        {path: card for path, card in (cards or {}).items()
         if path in indexed},
    )
    targets = list(dict.fromkeys((*named, *described)))
    if targets:
        # An explicit filename wins for an ordinary one-document request;
        # "it" also names an earlier paper only in a comparison.
        if _POINTS_BACK.search(request.question) and (
            not named or _COMPARISON.search(request.question)
            or _MULTIPLE_TARGETS.search(request.question)
        ):
            earlier = earlier_file(
                request, sources, indexed, authors=authors
            )
            if earlier is not None and earlier[0] not in targets:
                targets.insert(0, earlier[0])
        # An unresolved comparison target must not disappear merely
        # because one of the documents was recognized deterministically.
        if len(targets) < 2 and (
            _COMPARISON.search(request.question)
            or _MULTIPLE_TARGETS.search(request.question)
        ):
            return [], None
        reason = (
            _NAMED_IN_QUESTION if named else _DESCRIBED_IN_QUESTION
        )
        return targets, reason

    earlier = earlier_file(
        request, sources, indexed, authors=authors
    )
    if earlier is None:
        return [], None

    path, why = earlier
    if _SEVERAL_DOCUMENTS.search(request.question):
        return [], None
    if _ONE_DOCUMENT.search(request.question):
        return [path], why
    system = (
        "You decide which documents a request is about. You reply with "
        "ALL, SAME, or DIFFERENT only."
    )
    prompt = f"""The conversation was just about {path.name}.

New request: {request.question}

Is the request about all documents in the project (ALL), about
{path.name} (SAME), or about a different particular document
(DIFFERENT)? Answer ALL when it asks about the project, all papers, or
does not point at one document; SAME only when it points at that document,
for example with "that paper", "this paper", or "it"."""
    try:
        reply = ask_router(system, prompt, _ROUTER_REPLY_TOKENS).upper()
    except Exception:  # Without an answer, search the whole project.
        return [], None

    if _REPLY_SAME in reply and _REPLY_ALL not in reply:
        return [path], why

    return [], None
