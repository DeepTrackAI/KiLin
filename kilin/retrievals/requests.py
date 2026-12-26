"""Define bounded retrieval requests and results for core and tools.

Tool-owned retrieval requests share the answering pipeline's source-first
search and evidence budgeting without inheriting an answering intent's
limits. The result supplies original indexed chunks, not card summaries;
source cards affect discovery but never replace citeable source passages.

Key Features
------------

- **Explicit retrieval policy**

    A validated strategy, source scope, card-kind filter, and hard budget.

- **Original evidence**

    Return indexed chunks, selected source paths, and coverage diagnostics.

Module Structure
----------------

- ``RetrievalRequest``

    A bounded, model-free retrieval request.

- ``RetrievalResult``

    Selected original chunks and source-representation report.

- ``SourceGroupCoverage`` and ``group_coverage``

    Which members of a logical group the returned passages represent.

Examples
--------
>>> from kilin.retrievals.requests import RetrievalRequest
>>> from kilin.retrievals.evidence_budget import EvidenceLimits
>>> limits = EvidenceLimits(3, 1, 8, 5000)
>>> request = RetrievalRequest("protein folding", limits)
>>> request.strategy
'source_first'

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from kilin.retrievals.evidence_budget import EvidenceLimits
from kilin.source_views import ScopeMode, SourceGroup, SourceScope, SourceView

if TYPE_CHECKING:
    from kilin.chunking import Chunk
    from kilin.retrievals.evidence_budget import _EvidenceItem

__all__ = [
    "RetrievalRequest",
    "RetrievalResult",
    "SourceGroupCoverage",
    "group_coverage",
]

RetrievalStrategy = Literal["hybrid", "source_first"]
_STRATEGIES: Final[tuple[RetrievalStrategy, ...]] = (
    "hybrid", "source_first",
)


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    """Request bounded evidence through the core retrieval coordinator.

    Parameters
    ----------
    query: str
        Nonempty query, independent of an answering intent.
    limits: EvidenceLimits
        Tool- or caller-owned hard evidence limits.
    strategy: "hybrid" | "source_first", optional
        Retrieval strategy, defaulting to ``source_first``.
    scope: tuple[pathlib.Path, ...] | None, optional
        Source-relative operands. Omission means project-wide; an explicit
        empty tuple means restricted empty. Stored as a tuple after validation.
    compare: bool, optional
        Comparison request, independent of logical grouping. Defaults to
        False. Without an explicit scope mode, a single comparison operand
        is preferred; other explicit operands are restricted.
    card_kinds: tuple[str, ...], optional
        Restrict card discovery to these registered kind identifiers.
        Empty means all kinds. Valid only for ``source_first``.
    include_bibliographies: bool | None, optional
        Include bibliography passages in source-first lookup. None resolves
        explicit lookup from the query/scope; False restricts discovery to
        independent documents. Defaults to None.
    scope_mode: ScopeMode | None, optional
        Explicit project, preferred or restricted mode. If omitted, resolve
        from scope and comparison as described above. Stored as a mode.
    view: SourceView | None, optional
        Frozen resolved operation. Its scope must match the request, or
        supplies the scope when both scope arguments are omitted. Hosts
        without view-aware retrieval must reject it, not widen the request.

    Raises
    ------
    ValueError
        If the query, strategy, source paths, or kind filter is invalid.
    TypeError
        If limits are not an ``EvidenceLimits`` instance.

    """

    query: str
    limits: EvidenceLimits
    strategy: RetrievalStrategy = "source_first"
    scope: tuple[Path, ...] | None = None
    compare: bool = False
    card_kinds: tuple[str, ...] = ()
    include_bibliographies: bool | None = None
    scope_mode: ScopeMode | None = None
    view: SourceView | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous requests before indexing or model operations.

        Raises
        ------
        ValueError
            If settings or paths do not satisfy the retrieval contract.
        TypeError
            If the hard evidence limits have the wrong type.

        """

        if not isinstance(self.limits, EvidenceLimits):
            raise TypeError("limits must be EvidenceLimits.")
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("Retrieval query must be nonempty text.")
        if self.strategy not in _STRATEGIES:
            raise ValueError("Unknown retrieval strategy.")
        if type(self.compare) is not bool:
            raise ValueError("compare must be boolean.")
        if self.view is not None and type(self.view) is not SourceView:
            raise ValueError("view must be a resolved SourceView.")
        if (self.view is not None and self.view.operation.policy.grouped
                and self.strategy != "source_first"):
            raise ValueError("Grouped retrieval requires source_first.")
        if self.scope is None and self.scope_mode is None and self.view:
            scope = self.view.operation.scope
        else:
            paths = () if self.scope is None else self.scope
            mode = self.scope_mode
            if mode is None:
                if self.scope is None:
                    mode = "project"
                elif (self.compare and type(paths) is tuple
                      and len(paths) == 1):
                    mode = "preferred"
                else:
                    mode = "restricted"
            scope = SourceScope(mode, paths)
        if self.view is not None and scope != self.view.operation.scope:
            raise ValueError("Request scope differs from the resolved view.")
        object.__setattr__(self, "scope", scope.paths)
        object.__setattr__(self, "scope_mode", scope.mode)
        if type(self.card_kinds) is not tuple or any(
            not isinstance(kind, str) or not kind.strip()
            for kind in self.card_kinds
        ):
            raise ValueError("card_kinds must contain nonempty names.")
        if (self.include_bibliographies is not None
                and type(self.include_bibliographies) is not bool):
            raise ValueError("include_bibliographies must be boolean.")
        if (self.include_bibliographies is not None
                and self.strategy != "source_first"):
            raise ValueError("Bibliography policy requires source_first.")
        if self.card_kinds and self.strategy != "source_first":
            raise ValueError("Card filters require source_first retrieval.")

    @property
    def source_scope(self) -> SourceScope:
        """Return the validated explicit scope for operation resolution."""
        return SourceScope(self.scope_mode, self.scope)


@dataclass(frozen=True, slots=True)
class SourceGroupCoverage:
    """Physical representation of one logical group in returned passages.

    Attributes
    ----------
    group: SourceGroup
        Frozen membership including unavailable members.
    represented: tuple[pathlib.Path, ...]
        Members having at least one original returned passage. This does
        not establish complete reading or scientific support.

    """

    group: SourceGroup
    represented: tuple[Path, ...]

    def __post_init__(self) -> None:
        """Reject representations that are not distinct group members."""
        if type(self.group) is not SourceGroup:
            raise ValueError("Coverage requires a SourceGroup.")
        SourceScope("restricted", self.represented)
        if not {p.as_posix() for p in self.represented} <= {
            p.as_posix() for p in (*self.group.evidence, *self.group.lookup)
        }:
            raise ValueError("Coverage contains nonmembers.")
        if any(item.path in self.represented and item.reason == "unindexed"
               for item in self.group.unavailable):
            raise ValueError("Unindexed members cannot be represented.")

    @property
    def anchor_represented(self) -> bool:
        """Return whether the anchor itself has a returned passage."""
        return self.group.anchor in self.represented

    @property
    def evidence_represented(self) -> tuple[Path, ...]:
        """Return represented evidence members, excluding lookup-only paths."""
        return tuple(p for p in self.group.evidence if p in self.represented)

    @property
    def omitted(self) -> tuple[Path, ...]:
        """Return available members not represented in returned passages."""
        unavailable = {item.path for item in self.group.unavailable
                       if item.reason != "raw_unavailable"}
        return tuple(path for path in dict.fromkeys(
            (*self.group.evidence, *self.group.lookup)
        ) if path not in unavailable and path not in self.represented)

    def data(self) -> dict[str, object]:
        """Return JSON-compatible representation, not content coverage."""
        return {
            "anchor": self.group.anchor.as_posix(),
            "anchor_represented": self.anchor_represented,
            "evidence_members": [p.as_posix() for p in self.group.evidence],
            "lookup_members": [p.as_posix() for p in self.group.lookup],
            "represented_members": [p.as_posix() for p in self.represented],
            "represented_evidence_members": [
                p.as_posix() for p in self.evidence_represented
            ],
            "omitted_members": [p.as_posix() for p in self.omitted],
            "unavailable_members": [
                {"path": item.path.as_posix(), "reason": item.reason}
                for item in self.group.unavailable
            ],
        }


def group_coverage(
    group: SourceGroup, passages: Sequence[Chunk | _EvidenceItem],
) -> SourceGroupCoverage:
    """Report which group members have actual returned original passages.

    Parameters
    ----------
    group: SourceGroup
        Resolved anchor and physical members.
    passages: Sequence[Chunk | _EvidenceItem]
        Final original indexed chunks or evidence with physical paths,
        shared passages included only once.

    Returns
    -------
    SourceGroupCoverage
        Representation of physical members of this group; a shared member
        can appear in the coverage of each of its parents.

    """
    represented = {item.path.as_posix() for item in passages}
    return SourceGroupCoverage(group, tuple(
        path for path in dict.fromkeys((*group.evidence, *group.lookup))
        if path.as_posix() in represented
    ))


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Original chunks selected through one bounded retrieval request.

    Parameters
    ----------
    passages: tuple[Chunk, ...]
        Original indexed chunks in final citation order; citation numbers
        are one-based positions. Card content is never returned as evidence.
    sources: tuple[pathlib.Path, ...]
        Sources chosen by the strategy, ordered by source relevance. A
        selected source can have no fitting evidence under the token budget.
        In grouped mode these are the distinct physical paths actually
        represented; selected anchors are recorded separately in groups.
    coverage: dict[str, object]
        JSON-compatible source-representation report. Coverage does not
        establish that the complete content of a source was examined.
        When a view is provided, group coverage is also serialized here.
    groups: tuple[SourceGroupCoverage, ...], optional
        Selected logical group representation, independent of physical paths.
    view: SourceView | None, optional
        Captured operation membership for scoped/grouped retrieval.

    """

    passages: tuple[Chunk, ...]
    sources: tuple[Path, ...]
    coverage: dict[str, object]
    groups: tuple[SourceGroupCoverage, ...] = ()
    view: SourceView | None = None

    def __post_init__(self) -> None:
        """Validate coverage without changing original chunk identity."""
        if type(self.groups) is not tuple or any(
            type(item) is not SourceGroupCoverage for item in self.groups
        ):
            raise ValueError("groups requires a tuple of SourceGroupCoverage.")
        if self.view is None:
            if self.groups or "groups" in self.coverage:
                raise ValueError("Group coverage requires a resolved view.")
            return
        if type(self.view) is not SourceView:
            raise ValueError("view must be a resolved SourceView.")
        members = {p.as_posix() for p in (*self.view.evidence,
                                         *self.view.lookup)}
        SourceScope("restricted", self.sources)
        if not {p.as_posix() for p in self.sources} <= members or any(
            item.path.as_posix() not in members for item in self.passages
        ):
            raise ValueError("Retrieval result exceeds the resolved view.")
        indexed = {item.path.as_posix()
                   for item in self.view.operation.inventory.files
                   if item.indexed}
        if type(self.passages) is not tuple or any(
            item.path.as_posix() not in indexed for item in self.passages
        ):
            raise ValueError("Passage is outside captured index generation.")
        keys = {(item.path.as_posix(), item.identifier)
                for item in self.passages}
        if len(keys) != len(self.passages):
            raise ValueError("Duplicate physical retrieval passages.")
        anchors = tuple(item.group.anchor for item in self.groups)
        if len(set(anchors)) != len(anchors):
            raise ValueError("Duplicate group coverage anchors.")
        by_anchor = {item.anchor: item for item in self.view.groups}
        for item in self.groups:
            if by_anchor.get(item.group.anchor) != item.group or (
                item != group_coverage(item.group, self.passages)
            ):
                raise ValueError("Group coverage disagrees with passages.")
        if self.view.operation.policy.grouped:
            grouped_members = {
                path.as_posix() for item in self.groups
                for path in item.group.evidence
            }
            if (not {p.as_posix() for p in self.sources} <= grouped_members
                    or any(item.path.as_posix() not in grouped_members
                           for item in self.passages)):
                raise ValueError("Grouped retrieval requires group coverage "
                                 "of eligible evidence members.")
            represented = tuple(dict.fromkeys(
                item.path for item in self.passages
            ))
            if self.sources != represented:
                raise ValueError("Grouped sources must match represented "
                                 "physical paths in citation order.")
        data = [item.data() for item in self.groups]
        if "groups" in self.coverage and self.coverage["groups"] != data:
            raise ValueError("Conflicting serialized group coverage.")
        object.__setattr__(self, "coverage", {**self.coverage, "groups": data})
