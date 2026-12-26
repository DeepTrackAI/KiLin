"""Choose a project's documents and the excerpt read from each.

Private to ``project_summary``. A project report needs every document to
contribute, so it does not search: it reads a short excerpt of each one.
An excerpt holds what the document's source card says (title, aim,
methods, findings), its opening passages (title, abstract), and the
passages that best match what the template asks for, within a token
budget.

A document is a file with the files that are linked to it, as far as the
settings permit them. Documents and files are numbered on their own: a file
that two documents share has one citation number.

Key Features
------------

- **Every document**

    Also one without indexed text is listed, so that the report can say
    that it was not read.

- **Focused excerpts**

    Passages are chosen by the words of the template's sections and
    per-document conditions, so a "Datasets" section reads the passages
    about data.

Module Structure
----------------

- ``ProjectDocument`` and ``group_documents``

    A document with its files and passages, and all of the project.

- ``physical_citations``

    The citation number of each file.

- ``query_words``

    The words of a template that choose the passages.

- ``DocumentExcerpt`` and ``prepare_excerpt``

    What is read of a document: the text for the model, and its passages.

Examples
--------
>>> from kilin.tools.project_summary._documents import query_words
>>> sorted(query_words(["Datasets used", "the public datasets"]))
['datasets', 'public', 'used']

"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Final

from kilin._evidence_provenance import _located_text, _source_location
from kilin.chunking import Chunk
from kilin.retrievals.document_reading import estimate_tokens
from kilin.source_views import UnavailableMember
from kilin.tools import ToolSourceServices
from .languages import DOCUMENTS as _PAPER

__all__ = [
    "ProjectDocument",
    "DocumentExcerpt",
    "group_documents",
    "physical_citations",
    "prepare_excerpt",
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


@dataclass(frozen=True, slots=True)
class ProjectDocument:
    """One document of the project, as a project report reads it.

    Attributes
    ----------
    number: int
        Its number in the report, from 1; not a citation number.
    path: pathlib.Path
        Its main file.
    title: str
        The title on the source card, or the name of the main file.
    passages: tuple[Chunk, ...]
        The indexed passages of all its files, in order.
    card: Mapping[str, str] | None
        The fields of the main file's source card, or None without one.
    members: tuple[Path, ...]
        All its files, the main file first; empty for this one only.
    unavailable: tuple[UnavailableMember, ...]
        Linked files that cannot be read, with the reason.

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
        """Return the files of the document.

        Returns
        -------
        tuple[Path, ...]
            The main file first.

        """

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


def group_documents(
    services: ToolSourceServices, *, card_limit: int,
) -> list[ProjectDocument]:
    """Return the documents of the project with their files and passages.

    Parameters
    ----------
    services: ToolSourceServices
        The files that the report may read.
    card_limit: int
        Number of documents in the report; the source cards of the others
        are not read.

    Returns
    -------
    list[ProjectDocument]
        The documents in alphabetical order of their main files, also those
        without indexed text.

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
    """Number the files for citations.

    Parameters
    ----------
    documents: Sequence[ProjectDocument]
        The documents of the report.

    Returns
    -------
    dict[str, int]
        Numbers by path, from 1. The main files come first, in the order of
        the documents, so that in a project of single files each document
        and its file have the same number. A file that documents share has
        one number.

    """

    paths = dict.fromkeys(doc.path.as_posix() for doc in documents)
    for document in documents:
        paths.update(dict.fromkeys(path.as_posix() for path in document.paths))
    return {path: number for number, path in enumerate(paths, 1)}


@dataclass(frozen=True, slots=True)
class DocumentExcerpt:
    """What is read of one document.

    Attributes
    ----------
    text: str
        The text for the model, with the place of each passage.
    passages: tuple[Chunk, ...]
        The passages in it, in the order of the document.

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
        if word.casefold() not in _PAPER.IGNORED_IN_TEMPLATES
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
        Most estimated tokens of the excerpt.
    citations: Mapping[str, int] | None, optional
        The citation numbers of the files, which stand in front of the
        passages when a document has several files. Defaults to ``None``.

    Returns
    -------
    DocumentExcerpt
        The card's fields ("Aim: ..."), then the opening passages and the
        passages sharing most of ``words``, in document order, within
        ``tokens``; passages are separated by blank lines and never cut.
        Of a single file, the first passage is always read, however long.
        Of several files, the first passage of each is offered first, and
        every passage that does not fit is left out.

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
        # Every file gets a chance before the first one uses up the tokens.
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

    def rendered(chunk: Chunk) -> str:
        """Return a passage as the model reads it.

        Parameters
        ----------
        chunk: Chunk
            The passage.

        Returns
        -------
        str
            Its text with its place, and with the number of its file when
            the document has several.

        """

        if grouped:
            number = citations[chunk.path.as_posix()]
            return f"Source [{number}] {_source_location(chunk)}\n{chunk.text}"
        return _located_text(chunk)

    chosen: list[Chunk] = []
    for chunk in [*opening, *(c for c in rest if score(c))]:
        cost = estimate_tokens(rendered(chunk))
        if used + cost > tokens and (chosen or grouped):
            continue
        chosen.append(chunk)
        used += cost
    order = {id(chunk): index for index, chunk in
             enumerate(document.passages)}
    chosen.sort(key=lambda chunk: order[id(chunk)])
    for chunk in chosen:
        parts.append(rendered(chunk).strip())
    return DocumentExcerpt("\n\n".join(part for part in parts if part),
                           tuple(chosen))
