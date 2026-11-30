"""Rank sources across four channels, then select original passages.

Unlike passage-first retrieval, source-first fusion gives each source one
position in each available channel. A relevant source card can therefore
identify a document even when none of its chunks is among the global top
passages. Cards influence source discovery, never answer evidence.

Key Features
------------

- **Independent source rankings**

    Convert semantic, lexical, graph, and card rankings to distinct source
    orders before Reciprocal Rank Fusion.

- **Deterministic fusion**

    Give each available channel equal weight, with path-based tie-breaking.

- **Source-backed evidence**

    Reserve a first original passage for each selected source, then fill
    remaining places using the complete passage ranking.

- **Relevant sources only**

    Fusion ranks every source, so a source is kept only when one of its
    passages is among the best passages, or its card is the best match.

Module Structure
----------------

- ``SourceResult``

    One source ranked across the contributing retrieval channels.

- ``source_first_search``

    Fuse the four supplied rankings at source level.

- ``relevant_sources``

    Keep the ranked sources that the question is about.

- ``select_source_passages``

    Select bounded original passages from previously ranked sources.

Examples
--------
>>> from kilin.retrievals.strategies.retrieval_sources import SourceResult
>>> from pathlib import Path
>>> SourceResult(Path("example.pdf"), 1.0, (("cards", 1),)).path.name
'example.pdf'

"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from kilin.defaults import load_defaults_section, require_default_int
from kilin.source_eligibility import document_candidate
from kilin.retrievals.strategies.retrieval_hybrid import (
    HybridResult,
    RankedResult,
)

__all__ = [
    "SourceResult",
    "relevant_sources",
    "select_source_passages",
    "source_first_search",
]

_RRF_RANK_CONSTANT = require_default_int(
    load_defaults_section("RETRIEVAL"), "RRF_RANK_CONSTANT", "RETRIEVAL"
)


class _CardRankedResult(Protocol):
    """Describe one ranked card's source path without a card import.

    Attributes
    ----------
    path: pathlib.Path
        Original source path associated with a ranked card.

    """

    path: Path


@dataclass(frozen=True, slots=True)
class SourceResult:
    """One source ranked by independent channel positions.

    Parameters
    ----------
    path: pathlib.Path
        Original source-relative path.
    score: float
        Sum of channel-specific reciprocal ranks.
    channel_ranks: tuple[tuple[str, int], ...]
        Channel name and one-based source rank, in channel-name order.

    """

    path: Path
    score: float
    channel_ranks: tuple[tuple[str, int], ...]

    @property
    def channels(self) -> tuple[str, ...]:
        """Return the channel names that found this source.

        Returns
        -------
        tuple[str, ...]
            Names in deterministic order.

        """

        return tuple(channel for channel, _ in self.channel_ranks)


def source_first_search(
    *,
    semantic: Sequence[RankedResult] = (),
    lexical: Sequence[RankedResult] = (),
    code: Sequence[RankedResult] = (),
    cards: Sequence[_CardRankedResult] = (),
    count: int = 5,
    rank_constant: int = _RRF_RANK_CONSTANT,
    include_bibliographies: bool = False,
) -> list[SourceResult]:
    """Fuse one rank per distinct source in each available channel.

    Parameters
    ----------
    semantic: Sequence[RankedResult], optional
        Best-first semantic chunk ranking. Defaults to ``()``.
    lexical: Sequence[RankedResult], optional
        Best-first lexical chunk ranking. Defaults to ``()``.
    code: Sequence[RankedResult], optional
        Best-first graph chunk ranking. Defaults to ``()``.
    cards: Sequence[_CardRankedResult], optional
        Best-first source-card ranking. Multiple kinds of the same source
        contribute only once. Defaults to ``()``.
    count: int, optional
        Maximum number of sources returned. Defaults to ``5``.
    rank_constant: int, optional
        RRF smoothing constant from retrieval defaults.
    include_bibliographies: bool, optional
        Include bibliography text for explicit lookup, not paper cards.
        Defaults to ``False``.

    Returns
    -------
    list[SourceResult]
        Highest-scoring sources first, ties broken by relative path.

    Raises
    ------
    ValueError
        If ``count`` or ``rank_constant`` is not a positive integer.

    Notes
    -----
    Repeated chunks and cards do not change a source's channel position.
    Source ranks are consecutive after deduplication, rather than the
    positions of the original chunks. Raw similarity scores are never
    compared between channels. No model or index is queried here.

    """

    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive whole number.")
    if type(rank_constant) is not int or rank_constant < 1:
        raise ValueError("rank_constant must be a positive whole number.")

    if type(include_bibliographies) is not bool:
        raise ValueError("include_bibliographies must be boolean.")

    positions: dict[Path, dict[str, int]] = {}
    rankings = (
        ("semantic", (item.chunk.path for item in semantic)),
        ("lexical", (item.chunk.path for item in lexical)),
        ("code", (item.chunk.path for item in code)),
        ("cards", (item.path for item in cards)),
    )
    for channel, paths in rankings:
        seen: set[Path] = set()
        for path in paths:
            if path in seen or (
                not document_candidate(path)
                and (channel == "cards" or not include_bibliographies)
            ):
                continue
            seen.add(path)
            positions.setdefault(path, {})[channel] = len(seen)

    results = []
    for path, ranks in positions.items():
        score = sum(
            1.0 / (rank_constant + rank) for rank in ranks.values()
        )
        results.append(SourceResult(
            path=path,
            score=score,
            channel_ranks=tuple(sorted(ranks.items())),
        ))
    results.sort(key=lambda item: (-item.score, item.path.as_posix()))
    return results[:count]


def relevant_sources(
    ranked: Sequence[SourceResult],
    passages: Sequence[HybridResult],
    *,
    depth: int,
    keep: Collection[Path] = (),
    minimum: int = 1,
) -> list[SourceResult]:
    """Keep the ranked sources that the question is about.

    Fusion gives every source a position in every channel, so in a small
    project each one is ranked, however unrelated. Positions alone cannot
    say how relevant a source is; where its best passage stands among all
    passages can.

    Parameters
    ----------
    ranked: Sequence[SourceResult]
        Sources in fused order (``source_first_search``).
    passages: Sequence[HybridResult]
        The complete, best-first fused passage ranking.
    depth: int
        How many of the best passages count: usually the evidence count.
    keep: Collection[pathlib.Path], optional
        Sources always kept, such as those the question names. Defaults to
        none.
    minimum: int, optional
        Fewest sources kept when that many are ranked (2 for a
        comparison). Defaults to ``1``.

    Returns
    -------
    list[SourceResult]
        In fused order: the sources in ``keep``, those with a passage among
        the first ``depth`` passages, and the source whose card ranks
        first (a card can find a source whose passages rank low); then,
        below ``minimum``, the next ranked sources.

    Raises
    ------
    ValueError
        If ``depth`` or ``minimum`` is not a positive integer.

    """

    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be a positive whole number.")
    if type(minimum) is not int or minimum < 1:
        raise ValueError("minimum must be a positive whole number.")

    best: dict[Path, int] = {}
    for position, result in enumerate(passages):
        best.setdefault(result.chunk.path, position)
    kept = [
        item for item in ranked
        if item.path in keep
        or best.get(item.path, depth) < depth
        or ("cards", 1) in item.channel_ranks
    ]
    for item in ranked:
        if len(kept) >= minimum:
            break
        if item not in kept:
            kept.append(item)
    order = {item.path: index for index, item in enumerate(ranked)}
    return sorted(kept, key=lambda item: order[item.path])


def select_source_passages(
    ranked: Sequence[HybridResult],
    sources: Sequence[Path],
    *,
    count: int = 5,
    per_source: int = 1,
) -> list[HybridResult]:
    """Choose original evidence from selected sources within a hard count.

    Parameters
    ----------
    ranked: Sequence[HybridResult]
        Complete, best-first fused ranking of original chunks.
    sources: Sequence[pathlib.Path]
        Chosen sources in source-relevance order.
    count: int, optional
        Maximum number of original chunks returned. Defaults to ``5``.
    per_source: int, optional
        Desired original passages per selected source, after each source
        receives one. A target subject to ``count``. Defaults to ``1``.

    Returns
    -------
    list[HybridResult]
        Each selected source's best passage, if present and space permits,
        followed by the best remaining passages from the selected sources.

    Raises
    ------
    ValueError
        If ``count`` is not a positive integer.

    Notes
    -----
    Selection does not expand passages or claim exhaustive coverage.
    The later context-expansion stage remains independently configurable.
    Repeated source paths or chunk identifiers are counted only once.

    """

    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive whole number.")
    if type(per_source) is not int or per_source < 1:
        raise ValueError("per_source must be a positive whole number.")

    chosen = tuple(dict.fromkeys(sources))[:count]
    allowed = set(chosen)
    first: dict[Path, HybridResult] = {}
    for result in ranked:
        if result.chunk.path in allowed:
            first.setdefault(result.chunk.path, result)

    selected: list[HybridResult] = []
    seen: set[str] = set()
    for path in chosen:
        result = first.get(path)
        if result is not None and result.chunk.identifier not in seen:
            selected.append(result)
            seen.add(result.chunk.identifier)
    # Fill additional per-source targets without taking the first passage
    # away from another selected source.
    for path in chosen:
        present = sum(result.chunk.path == path for result in selected)
        for result in ranked:
            if len(selected) >= count or present >= per_source:
                break
            if (
                result.chunk.path == path
                and result.chunk.identifier not in seen
            ):
                selected.append(result)
                seen.add(result.chunk.identifier)
                present += 1
    for result in ranked:
        if len(selected) >= count:
            break
        if (
            result.chunk.path in allowed
            and result.chunk.identifier not in seen
        ):
            selected.append(result)
            seen.add(result.chunk.identifier)
    return selected
