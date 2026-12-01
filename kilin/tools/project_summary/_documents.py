"""Choose a project's documents and the excerpt read from each.

Private to ``project_summary``. A project report needs every document to
contribute, so it does not search: it reads a short excerpt of each one.
An excerpt holds what the document's source card says (title, aim,
methods, findings), its opening passages (title, abstract), and the
passages that best match what the template asks for, within a token
budget.

Key Features
------------

- **Every document**

    Logical documents are independent anchors with authorized members.
    Physical evidence IDs are allocated independently of row numbers.

- **Focused excerpts**

    Passages are chosen by the words of the template's sections and
    per-document conditions, so a "Datasets" section reads the passages
    about data.

Module Structure
----------------

- ``ProjectDocument``

    A logical anchor and its original evidence members.

- ``DocumentExcerpt``, ``group_documents``, ``physical_citations``

    Bound logical inventory, physical IDs and actual excerpt membership.

- ``project_documents``

    The project's documents, optionally limited to some paths.

- ``document_excerpt``

    The text read from one physical document; ``prepare_excerpt`` also
    retains the actual original passages of a logical group.

Examples
--------
>>> from kilin.tools.project_summary._documents import query_words
>>> sorted(query_words(["Datasets used", "the public datasets"]))
['datasets', 'public', 'used']

"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Final

from kilin.source_eligibility import document_candidate
from kilin.chunking import Chunk
from kilin.source_views import UnavailableMember
from kilin.tools import ToolSourceServices
from kilin.retrievals.document_reading import estimate_tokens

__all__ = [
    "ProjectDocument",
    "DocumentExcerpt",
    "group_documents",
    "physical_citations",
    "prepare_excerpt",
    "document_excerpt",
    "project_documents",
    "query_words",
]

# Card fields read into an excerpt, in this order, when the card has them.
_CARD_FIELDS: Final[tuple[str, ...]] = (
    "title", "venue", "year", "aim", "methods", "findings", "summary",
)
# Opening passages always read (title, authors, abstract).
_OPENING_PASSAGES: Final[int] = 2
# PDF extractor coordinates restart on each numbered page.
_PDF_PAGE = re.compile(r"Page (\d+)", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]{4,}")
# Words of a template's instructions that say nothing about a topic.
_COMMON: Final[frozenset[str]] = frozenset({
    "this", "that", "with", "from", "their", "they", "what", "which",
    "when", "where", "each", "every", "document", "documents", "paper",
    "papers", "write", "name", "about", "into", "than", "them", "there",
    "these", "those", "have", "does", "only", "also", "more", "most",
})


@dataclass(frozen=True, slots=True)
class ProjectDocument:
    """One document of the project, as a project report reads it.

    Attributes
    ----------
    number: int
        Its logical group number, from 1. Not a physical citation ID.
    path: pathlib.Path
        Its source path, as indexed.
    title: str
        The card's title, or the file name.
    passages: tuple[Chunk, ...]
        Its indexed passages, in order.
    card: Mapping[str, str] | None
        Its anchor card fields, or None without a card.
    members: tuple[Path, ...]
        Authorized evidence paths, anchor first.
    unavailable: tuple[UnavailableMember, ...]
        Unavailable evidence members, without granting access.

    """

    number: int
    path: Path
    title: str
    passages: tuple[Chunk, ...]
    card: Mapping[str, str] | None = None
    members: tuple[Path, ...] = ()
    unavailable: tuple[UnavailableMember, ...] = ()

    @property
    def paths(self) -> tuple[Path, ...]:
        """Return the group's physical evidence identities."""
        return self.members or (self.path,)


def _passage_order(chunk: Chunk) -> tuple[int, int, int]:
    """Sort indexed passages by their source-unit location.

    Parameters
    ----------
    chunk: Chunk
        A passage with line ranges and optional notebook/PDF provenance.

    Returns
    -------
    tuple[int, int, int]
        Notebook cell or PDF page, then local line bounds. Other formats
        use line bounds without a preceding unit index.

    """

    unit = chunk.cell or 0
    if chunk.cell is None and chunk.path.suffix.casefold() == ".pdf":
        page = _PDF_PAGE.fullmatch(chunk.section or "")
        unit = int(page.group(1)) if page else 0
    return unit, chunk.start_line, chunk.end_line


def project_documents(
    chunks: Sequence[Chunk],
    card: Callable[[Path], Mapping[str, str] | None] | None,
    paths: Sequence[Path] | None = None,
) -> list[ProjectDocument]:
    """Return the project's documents, numbered in path order.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        The project's indexed passages.
    card: Callable[[pathlib.Path], Mapping[str, str] | None] | None
        ``ToolContext.card``, or None when cards cannot be read.
    paths: Sequence[pathlib.Path] | None, optional
        Only these documents, when given. Defaults to all.

    Returns
    -------
    list[ProjectDocument]
        One per eligible document path with passages, sorted by path, with its
        passages in document order (notebook cells or PDF pages before
        their local lines) and its card, if any.

    """

    by_path: dict[Path, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        if document_candidate(chunk.path):
            by_path[chunk.path].append(chunk)
    wanted = set(paths) if paths is not None else None
    documents: list[ProjectDocument] = []
    for path in sorted(by_path, key=lambda item: item.as_posix().casefold()):
        if wanted is not None and path not in wanted:
            continue
        fields = card(path) if card is not None else None
        title = (fields or {}).get("title", "").strip() or path.name
        # PDF pages and notebook cells have local line ranges, so the
        # enclosing unit must precede the line number in sort order.
        passages = tuple(sorted(by_path[path], key=_passage_order))
        documents.append(ProjectDocument(
            len(documents) + 1, path, title, passages, fields or None,
        ))
    return documents


def group_documents(
    services: ToolSourceServices, *, card_limit: int,
) -> list[ProjectDocument]:
    """Enumerate independent anchors using a bound project-wide view.

    Parameters
    ----------
    services: ToolSourceServices
        Document-purpose source services; no unrestricted rank or inventory
        callback is used.
    card_limit: int
        Read cards only for the anchors inside the report limit.

    Returns
    -------
    list[ProjectDocument]
        Logical documents in deterministic anchor order. Unindexed anchors
        and unavailable related members remain visible for coverage.

    """
    by_path: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in services.chunks:
        by_path[chunk.path.as_posix()].append(chunk)
    ordered = {
        path: tuple(sorted(chunks, key=_passage_order))
        for path, chunks in by_path.items()
    }
    targets = {path.as_posix() for path in services.view.targets}
    groups = sorted(services.view.groups, key=lambda group: (
        group.anchor.as_posix().casefold(), group.anchor.as_posix(),
    ))
    documents = []
    for group in groups:
        anchor = group.anchor
        if anchor.as_posix() not in targets:
            continue
        paths = (anchor, *sorted(
            (path for path in group.evidence if path != anchor),
            key=Path.as_posix,
        ))
        fields = (services.card(anchor)
                  if len(documents) < card_limit
                  and anchor in services.view.candidates else None)
        title = (fields or {}).get("title", "").strip() or anchor.name
        passages = tuple(chunk for path in paths for chunk in
                         ordered.get(path.as_posix(), ()))
        documents.append(ProjectDocument(
            len(documents) + 1, anchor, title, passages, fields or None,
            paths, tuple(item for item in group.unavailable
                         if item.reason != "raw_unavailable"),
        ))
    return documents


def physical_citations(
    documents: Sequence[ProjectDocument],
) -> dict[str, int]:
    """Allocate stable physical IDs, independently of logical row IDs.

    Parameters
    ----------
    documents: Sequence[ProjectDocument]
        Selected logical groups. Shared members receive one ID. Anchor
        identities precede supporting paths to retain single-file numbering.

    """
    paths = dict.fromkeys(doc.path.as_posix() for doc in documents)
    for document in documents:
        paths.update(dict.fromkeys(path.as_posix() for path in document.paths))
    return {path: number for number, path in enumerate(paths, 1)}


@dataclass(frozen=True, slots=True)
class DocumentExcerpt:
    """A bounded group excerpt and the original passages it actually holds.

    Attributes
    ----------
    text: str
        Model input, including explicitly labelled physical sources.
    passages: tuple[Chunk, ...]
        Only original passages supplied to the model, in source order.

    """

    text: str
    passages: tuple[Chunk, ...]


def query_words(texts: Sequence[str]) -> set[str]:
    """Return the words a template asks about, for choosing passages.

    Parameters
    ----------
    texts: Sequence[str]
        Section names, instructions and per-document conditions.

    Returns
    -------
    set[str]
        Their words of four or more letters, in lower case, without words
        that name no topic ("document", "write").

    """

    return {
        word.casefold()
        for text in texts
        for word in _WORD.findall(text)
        if word.casefold() not in _COMMON
    }


def prepare_excerpt(
    document: ProjectDocument, words: set[str], tokens: int,
    citations: Mapping[str, int] | None = None,
) -> DocumentExcerpt:
    """Return the text read from one document.

    Parameters
    ----------
    document: ProjectDocument
        The document.
    words: set[str]
        What the template asks about (``query_words``).
    tokens: int
        Approximate aggregate excerpt budget.
    citations: Mapping[str, int] | None
        Physical source IDs for labelled group excerpts.

    Returns
    -------
    DocumentExcerpt
        The card's fields ("Aim: ..."), then the opening passages, then
        the passages sharing most of ``words``, in document order, within
        ``tokens``; passages are separated by blank lines. For a physical
        document, the first passage is always read. Grouped excerpts skip
        every passage that does not fit. Passages are never cut.

    """

    parts: list[str] = []
    used = 0
    grouped = citations is not None and len(document.paths) > 1
    if document.card:
        lines = [
            f"{field.capitalize()}: {document.card[field].strip()}"
            for field in _CARD_FIELDS
            if document.card.get(field, "").strip()
        ]
        if lines:
            card_text = "From the document's card:\n" + "\n".join(lines)
            if not grouped or estimate_tokens(card_text) < tokens:
                parts.append(card_text)
                used += estimate_tokens(card_text)

    def score(chunk: Chunk) -> int:
        """Return how many of the asked-about words a passage holds.

        Parameters
        ----------
        chunk: Chunk
            A passage.

        Returns
        -------
        int
            The number of distinct ``words`` in it.

        """

        return len(words & {w.casefold() for w in _WORD.findall(chunk.text)})

    if grouped:
        # Offer one opening from each physical member before spending the
        # remaining budget on further anchor or topical passages.
        by_path: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in document.passages:
            by_path[chunk.path.as_posix()].append(chunk)
        opening = [chunks[0] for chunks in by_path.values() if chunks]
        reserved = {id(chunk) for chunk in opening}
        rest = sorted((chunk for chunk in document.passages
                       if id(chunk) not in reserved), key=score, reverse=True)
    else:
        opening = list(document.passages[:_OPENING_PASSAGES])
        rest = sorted(
            document.passages[_OPENING_PASSAGES:], key=score, reverse=True
        )
    chosen: list[Chunk] = []
    for chunk in [*opening, *(c for c in rest if score(c))]:
        label = (f"Source [{citations[chunk.path.as_posix()]}] "
                 f"{chunk.path.as_posix()}\n" if grouped else "")
        cost = estimate_tokens(label + chunk.text)
        if used + cost > tokens and (chosen or grouped):
            continue
        chosen.append(chunk)
        used += cost
    order = {id(chunk): index for index, chunk in
             enumerate(document.passages)}
    chosen.sort(key=lambda chunk: order[id(chunk)])
    for chunk in chosen:
        label = (f"Source [{citations[chunk.path.as_posix()]}] "
                 f"{chunk.path.as_posix()}\n" if grouped else "")
        parts.append(label + chunk.text.strip())
    return DocumentExcerpt("\n\n".join(part for part in parts if part),
                           tuple(chosen))


def document_excerpt(
    document: ProjectDocument, words: set[str], tokens: int,
) -> str:
    """Return the legacy physical-document excerpt text.

    Parameters
    ----------
    document: ProjectDocument
        A physical document.
    words: set[str]
        Template topic words.
    tokens: int
        Approximate excerpt token budget.

    """
    return prepare_excerpt(document, words, tokens).text
