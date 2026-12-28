"""Project existing retrieval indexes onto an operation's physical members.

A source view authorizes original physical passages. Apply that membership
before scoring and rank fusion, not just to the resulting evidence. The
projection borrows existing vectors, term statistics, and chunk identities;
it does not build a new index, change document frequency, or embed text.

Key Features
------------
- Restrict all passage channels and the code graph to one membership set.
- Preserve independent lookup and documentary evidence purposes.
- Keep the evidence membership independent of logical-group quotas.

Module Structure
----------------
- ``rank_members``: interpret the resolved operation's ranking membership.
- ``scoped_indexes``: project physical chunks, vectors and code graph.
- ``scoped_graph``: project the code graph alone.

Examples
--------
>>> from kilin.retrievals._scope import scoped_indexes
>>> from kilin.retrievals import CodeGraph, LexicalIndex, SemanticIndex
>>> empty = scoped_indexes([], SemanticIndex((), ()),
...                        LexicalIndex((), (), {}), CodeGraph((), ()),
...                        frozenset())
>>> len(empty.chunks)
0

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kilin.chunking import Chunk
from kilin.retrievals.code_graph import CodeGraph
from kilin.retrievals.strategies.retrieval_lexical import LexicalIndex
from kilin.retrievals.strategies.retrieval_semantic import SemanticIndex
from kilin.source_views import SourceView

__all__ = ["rank_members", "scoped_graph", "scoped_indexes"]


@dataclass(frozen=True, slots=True)
class _ScopedIndexes:
    """Borrow the original physical index components for one operation.

    Attributes
    ----------
    chunks: Sequence[Chunk]
        Authorized chunks in the order of the index.
    semantic: SemanticIndex
        These chunks with their vectors.
    lexical: LexicalIndex
        These chunks with their term weights and the weights of the corpus.
    code_graph: CodeGraph
        Entities of authorized files and the relations between them.

    """

    chunks: Sequence[Chunk]
    semantic: SemanticIndex
    lexical: LexicalIndex
    code_graph: CodeGraph


def rank_members(view: SourceView) -> tuple[Path, ...]:
    """Return members eligible for the operation's ranked passages.

    Parameters
    ----------
    view: SourceView
        Validated operation, independent of the ranking strategy.

    Returns
    -------
    tuple[pathlib.Path, ...]
        Documentary evidence, or lookup members for a lookup operation.

    Raises
    ------
    ValueError
        If the view is intended for raw-file access, not retrieval.

    """
    policy = view.operation.policy
    if policy.purpose == "raw":
        raise ValueError("Raw-file views cannot rank indexed evidence.")
    return view.evidence if policy.purpose == "document" else view.lookup


def scoped_indexes(
    chunks: Sequence[Chunk], semantic: SemanticIndex, lexical: LexicalIndex,
    graph: CodeGraph, allowed: frozenset[Path] | None,
) -> _ScopedIndexes:
    """Borrow only authorized index entries and graph endpoints.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        Original chunks in index order.
    semantic: SemanticIndex
        Existing semantic index and document vectors.
    lexical: LexicalIndex
        Existing lexical index, including corpus-wide IDF weights.
    graph: CodeGraph
        Original code-entity graph, separate from the semantic manifest.
    allowed: frozenset[pathlib.Path] | None
        Authorized physical paths. None is unrestricted; an empty set
        permits no passages or graph entities.

    Returns
    -------
    _ScopedIndexes
        Read-only operation projection, with unchanged chunk identities.

    Notes
    -----
    Excluded code entities cannot seed a graph search or bridge two
    allowed entities. The original document-frequency weights remain
    fixed; restriction changes ranking membership, not index generation.

    """
    if allowed is None:
        return _ScopedIndexes(chunks, semantic, lexical, graph)
    selected = [chunk for chunk in chunks if chunk.path in allowed]
    semantic_pairs = tuple(
        (chunk, vector) for chunk, vector in zip(
            semantic.chunks, semantic.embeddings, strict=True,
        ) if chunk.path in allowed
    )
    lexical_pairs = tuple(
        (chunk, vector) for chunk, vector in zip(
            lexical.chunks, lexical.vectors, strict=True,
        ) if chunk.path in allowed
    )
    return _ScopedIndexes(
        selected,
        SemanticIndex(tuple(pair[0] for pair in semantic_pairs),
                      tuple(pair[1] for pair in semantic_pairs)),
        LexicalIndex(tuple(pair[0] for pair in lexical_pairs),
                     tuple(pair[1] for pair in lexical_pairs),
                     lexical.inverse_document_frequency),
        scoped_graph(graph, allowed),
    )


def scoped_graph(graph: CodeGraph, allowed: frozenset[Path]) -> CodeGraph:
    """Restrict graph endpoints to selected physical membership.

    Parameters
    ----------
    graph: CodeGraph
        Original or already scoped code graph.
    allowed: frozenset[pathlib.Path]
        Physical evidence members eligible for context expansion.

    Returns
    -------
    CodeGraph
        Graph with excluded physical endpoints removed.

    """
    entities = tuple(entity for entity in graph.entities
                     if entity.path in allowed)
    # With no excluded graph entities, retain the original graph,
    # including references to external symbols without physical chunks.
    if len(entities) == len(graph.entities):
        projected_graph = graph
    else:
        names = {entity.name for entity in entities}
        relations = tuple(relation for relation in graph.relations
                          if relation.source in names
                          and relation.target in names)
        projected_graph = CodeGraph(entities, relations)
    return projected_graph
