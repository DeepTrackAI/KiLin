"""Apply deterministic passage, source, and evidence-token budgets.

Evidence limits are shared retrieval primitives, not model settings. They
preserve original passages and citation provenance while reserving source
coverage before distributing additional passages. Tools may use the same
functions with their own validated settings; they do not inherit the limits
of an unrelated answering intent.

Key Features
------------

- **Hard evidence limits**

    Bound the number of sources, original passages, and estimated evidence
    tokens, including headers and source locations.

- **Source coverage**

    Prefer one original passage per selected source before allocating
    additional passages up to the configured per-source target.

- **Deterministic reporting**

    Record omitted passages and the limits that prevented their inclusion.

Module Structure
----------------

- ``EvidenceLimits``

    Validated per-intent or per-tool retrieval limits.

- ``EvidenceSelection``

    The selected original evidence and its estimated resource usage.

- ``allocate_evidence``

    Reserve source coverage and select whole evidence items within limits.

- ``allocate_group_evidence``

    Reserve anchors and share a physical evidence budget across groups.

- ``evidence_block``

    Render one numbered evidence block, also used in answer prompts.

- ``without_headers``

    Take headers that a model has copied out of its text.

- ``evidence_tokens``

    Estimate all displayed evidence text and headers.

- ``coverage_report``

    Say which requested sources the evidence represents.

Examples
--------
>>> from kilin.retrievals.evidence_budget import EvidenceLimits
>>> EvidenceLimits(3, 1, 8, 5000).max_passages
8

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Generic, Literal, Protocol, TypeVar

from kilin._evidence_provenance import (
    _exact_evidence_identity, _source_location,
)
from kilin.retrievals.document_reading import estimate_tokens
from kilin.source_views import SourceGroup

__all__ = [
    "COVERAGE_BOUNDED",
    "COVERAGE_EXHAUSTIVE",
    "COVERAGE_MODES",
    "EvidenceLimits",
    "EvidenceSelection",
    "allocate_evidence",
    "allocate_group_evidence",
    "coverage_report",
    "evidence_block",
    "evidence_tokens",
    "without_headers",
]

CoverageMode = Literal["bounded", "exhaustive"]
COVERAGE_BOUNDED: Final[CoverageMode] = "bounded"
COVERAGE_EXHAUSTIVE: Final[CoverageMode] = "exhaustive"
COVERAGE_MODES: Final[tuple[CoverageMode, ...]] = (
    COVERAGE_BOUNDED, COVERAGE_EXHAUSTIVE,
)


class _EvidenceItem(Protocol):
    """Fields required to budget a provenance-bearing evidence item.

    Attributes
    ----------
    path: pathlib.Path
        Relative source path.
    start_line: int
        Source start line.
    end_line: int
        Source end line.
    symbol: str | None
        Optional section or code symbol.
    cell: int | None
        Notebook cell, when known.
    page: int | None
        Physical PDF page, when known.
    kind: str | None
        Source-unit kind, when known.
    section: str | None
        Source-unit section, when known.
    context_role: str | None
        Role shown in the prompt when present.
    text: str
        Original passage text.

    """

    path: Path
    start_line: int
    end_line: int
    symbol: str | None
    context_role: str | None
    text: str
    cell: int | None
    page: int | None
    kind: str | None
    section: str | None


_EvidenceT = TypeVar("_EvidenceT", bound=_EvidenceItem)


@dataclass(frozen=True, slots=True)
class EvidenceLimits:
    """Limits for source-first evidence, independent of model calls.

    Parameters
    ----------
    max_sources: int
        Maximum selected logical anchors in grouped mode; otherwise the
        maximum number of represented physical sources.
    passages_per_source: int
        Desired passages per selected group or physical source; a target,
        not a guarantee.
    max_passages: int
        Hard number of evidence passages.
    max_tokens: int
        Hard estimated evidence tokens, including source headers.
    coverage: "bounded" | "exhaustive", optional
        Requested coverage mode. Defaults to ``"bounded"``.

    Raises
    ------
    ValueError
        If a limit is not a positive integer, or the coverage is unknown.

    """

    max_sources: int
    passages_per_source: int
    max_passages: int
    max_tokens: int
    coverage: CoverageMode = COVERAGE_BOUNDED

    def __post_init__(self) -> None:
        """Reject invalid limits before retrieval or model inference.

        Raises
        ------
        ValueError
            If a value is not a positive integer, or coverage is unknown.

        """

        values = (
            self.max_sources, self.passages_per_source,
            self.max_passages, self.max_tokens,
        )
        if any(type(value) is not int or value < 1 for value in values):
            raise ValueError("Evidence limits must be positive integers.")
        if self.coverage not in COVERAGE_MODES:
            raise ValueError("Unknown evidence coverage mode.")


@dataclass(frozen=True, slots=True)
class EvidenceSelection(Generic[_EvidenceT]):
    """Whole evidence items retained under a validated budget.

    Parameters
    ----------
    items: tuple[_EvidenceT, ...]
        Retained original evidence, in answer-citation order.
    estimated_tokens: int
        Estimated tokens of rendered evidence, including headers.
    omitted: int
        Number of considered evidence items not selected.
    limits_hit: tuple[str, ...]
        Applicable ``sources``, ``passages``, or ``tokens`` limits.

    """

    items: tuple[_EvidenceT, ...]
    estimated_tokens: int
    omitted: int
    limits_hit: tuple[str, ...]


def evidence_block(item: _EvidenceItem, citation: int | None) -> str:
    """Render exactly the evidence block used by the answer prompt.

    Parameters
    ----------
    item: _EvidenceItem
        One original evidence item.
    citation: int | None
        One-based citation number used in the prompt. None for an answer
        without citations.

    Returns
    -------
    str
        Citation header, source location, role, and original text.

    """

    location = _source_location(item)
    role = (
        f" [context: {item.context_role}]"
        if item.context_role else ""
    )
    number = "" if citation is None else f"[{citation}] "
    return f"{number}{location}{role}\n{item.text}"


def without_headers(
    text: str, items: Sequence[_EvidenceItem], question: str,
) -> tuple[str, int]:
    """Take the headers of the evidence out of a text without citations.

    A header says where a passage stands. Models copy it in front of a text
    that they edit, although they are told that it is no part of it.

    Parameters
    ----------
    text: str
        What the model has written.
    items: Sequence[_EvidenceItem]
        Evidence that it was shown without citation numbers.
    question: str
        Message of the user.

    Returns
    -------
    tuple[str, int]
        The text, and the number of lines that are gone. Only a whole line
        goes that is exactly such a header and has other text behind it. It
        stays if it is a line of the message or of a passage, too.

    """

    headers = {evidence_block(item, None).split("\n", 1)[0].strip()
               for item in items}
    headers.difference_update(
        line.strip() for given in (question, *(item.text for item in items))
        for line in given.splitlines())
    kept: list[str] = []
    removed = 0
    after_header = False
    lines = text.split("\n")
    for number, line in enumerate(lines):
        stripped = line.strip()
        behind = next(
            filter(None, map(str.strip, lines[number + 1:])), None
        ) if stripped in headers else None
        if behind and behind not in headers:
            removed += 1
            after_header = True
        # The empty lines around the header do not both stay.
        elif stripped or not after_header or kept and kept[-1].strip():
            kept.append(line)
            after_header = after_header and not stripped
    return "\n".join(kept), removed


def evidence_tokens(items: Sequence[_EvidenceItem]) -> int:
    """Estimate all evidence blocks as represented in the answer prompt.

    Parameters
    ----------
    items: Sequence[_EvidenceItem]
        Items in their final citation order.

    Returns
    -------
    int
        Upper bound under the established four-characters/token estimate.

    Notes
    -----
    Each block includes its separator. Separately rounded blocks never
    underestimate the token estimator applied to their concatenation.
    This is not an exact model-tokenizer count.

    """

    return sum(
        estimate_tokens("\n\n" + evidence_block(item, citation))
        for citation, item in enumerate(items, start=1)
    )


def allocate_evidence(
    items: Sequence[_EvidenceT],
    limits: EvidenceLimits,
    *,
    priority_sources: Sequence[Path] = (),
) -> EvidenceSelection[_EvidenceT]:
    """Reserve source coverage, then fill remaining evidence capacity.

    Parameters
    ----------
    items: Sequence[_EvidenceT]
        Original evidence items, in retrieval priority order.
    limits: EvidenceLimits
        Hard source, passage, and estimated-token limits.
    priority_sources: Sequence[pathlib.Path], optional
        Sources ranked by the source-first strategy. Sources not in this
        list can fill unused capacity, but cannot displace a priority
        source's first passage. Defaults to ``()``.

    Returns
    -------
    EvidenceSelection[_EvidenceT]
        Selected whole passages and applicable budget limits.

    Notes
    -----
    First reserve one fitting passage per priority source. Then approach
    the per-source target, and finally consider all remaining passages in
    retrieval order. Oversized passages are skipped without truncation.
    Citations can be numbered sequentially after selection. Every candidate
    is costed with the *maximum* possible citation-number width, so final
    renumbering cannot exceed the configured evidence-token limit.

    """

    ordered = tuple(items)
    sources = priority_sources or [item.path for item in ordered]
    return _allocate(
        ordered, limits, {path: (path,) for path in sources},
        max_files=limits.max_sources,
    )


def allocate_group_evidence(
    items: Sequence[_EvidenceT], limits: EvidenceLimits,
    groups: Sequence[SourceGroup],
) -> EvidenceSelection[_EvidenceT]:
    """Reserve anchor passages and allocate one shared physical budget.

    Parameters
    ----------
    items: Sequence[_EvidenceT]
        Original candidate passages in retrieval priority order. Evidence
        members of the selected groups only are eligible; lookup-only
        members never enter documentary context.
    limits: EvidenceLimits
        Hard logical-source, physical-passage and estimated-token limits.
    groups: Sequence[SourceGroup]
        Selected groups in ranking order, including unindexed anchors.

    Returns
    -------
    EvidenceSelection[_EvidenceT]
        Deduplicated original passages and applicable budget diagnostics.

    Raises
    ------
    ValueError
        If two groups have the same anchor, or there are more groups than
        ``max_sources``.

    Notes
    -----
    The anchor's best fitting passage is reserved for each selected group
    before attachments consume capacity. A shared passage counts toward
    each selected parent's desired quota but costs only one physical slot
    and one evidence block. After attempting each quota, remaining space
    can be filled in retrieval order, as in physical-source allocation.
    The token estimate includes headers and conservative citation widths.

    """

    members = {group.anchor: group.evidence for group in groups}
    if len(members) != len(groups):
        raise ValueError("Duplicate group anchor.")
    if len(groups) > limits.max_sources:
        raise ValueError("Selected groups exceed the logical source limit.")
    eligible = {path for paths in members.values() for path in paths}
    # A passage can come twice, also from a past turn with another citation
    # number or context label. Its place in the file and its text identify it.
    distinct: dict[tuple, _EvidenceT] = {}
    for item in items:
        if item.path in eligible:
            distinct.setdefault(_exact_evidence_identity(item), item)
    return _allocate(tuple(distinct.values()), limits, members)


def _allocate(
    items: tuple[_EvidenceT, ...],
    limits: EvidenceLimits,
    groups: Mapping[Path, Sequence[Path]],
    max_files: int | None = None,
) -> EvidenceSelection[_EvidenceT]:
    """Choose passages for each document, then fill the space that is left.

    Parameters
    ----------
    items: tuple[_EvidenceT, ...]
        Original passages in retrieval priority order.
    limits: EvidenceLimits
        Hard limits of passages and tokens, and passages wanted for each
        document.
    groups: Mapping[pathlib.Path, Sequence[pathlib.Path]]
        Documents in order of priority, each with the files that belong to
        it. A single file is a group of its own.
    max_files: int | None, optional
        Hard limit of files. Defaults to ``None``, no limit.

    Returns
    -------
    EvidenceSelection[_EvidenceT]
        Chosen passages and the limits that kept others out.

    """

    chosen: list[int] = []
    files: set[Path] = set()
    hit: set[str] = set()
    tokens = 0
    # Every passage is costed with the widest citation number that can occur,
    # since the final numbers are given later.
    citation = int("9" * len(str(limits.max_passages)))

    def add(index: int) -> bool:
        """Take a whole passage if the limits permit it.

        Parameters
        ----------
        index: int
            Position of the passage.

        Returns
        -------
        bool
            Whether the passage is new and was taken.

        """

        nonlocal tokens
        if index in chosen:
            return False
        item = items[index]
        cost = estimate_tokens("\n\n" + evidence_block(item, citation))
        if len(chosen) >= limits.max_passages:
            hit.add("passages")
        elif (max_files is not None and item.path not in files
                and len(files) >= max_files):
            hit.add("sources")
        elif tokens + cost > limits.max_tokens:
            hit.add("tokens")
        else:
            chosen.append(index)
            files.add(item.path)
            tokens += cost
            return True
        return False

    candidates = {
        anchor: [index for index, item in enumerate(items)
                 if item.path in paths]
        for anchor, paths in groups.items()
    }

    def taken(anchor: Path) -> int:
        """Count the chosen passages of a document and its other files.

        Parameters
        ----------
        anchor: pathlib.Path
            The document.

        Returns
        -------
        int
            Number of passages.

        """

        return sum(index in chosen for index in candidates[anchor])

    # The best passage that fits of each document itself comes first, so that
    # long attachments cannot take its place.
    for anchor in groups:
        for index, item in enumerate(items):
            if item.path == anchor and add(index):
                break
    # Without one, another file that belongs to the document stands for it.
    for anchor in groups:
        if taken(anchor):
            continue
        for index in candidates[anchor]:
            if items[index].path != anchor and add(index):
                break
    for anchor in groups:
        for index in candidates[anchor]:
            if taken(anchor) >= limits.passages_per_source:
                break
            add(index)
    # What is left goes to all passages in retrieval order.
    for index in range(len(items)):
        add(index)
    retained = tuple(items[index] for index in chosen)
    return EvidenceSelection(
        items=retained,
        estimated_tokens=evidence_tokens(retained),
        omitted=len(items) - len(retained),
        limits_hit=tuple(sorted(hit)),
    )


def coverage_report(
    requested: Sequence[Path],
    items: Sequence[_EvidenceItem],
    *,
    mode: CoverageMode = COVERAGE_BOUNDED,
    unavailable: Sequence[Path] = (),
    limits_hit: Sequence[str] = (),
) -> dict[str, object]:
    """Describe source representation without claiming content coverage.

    Parameters
    ----------
    requested: Sequence[pathlib.Path]
        Sources in the explicitly requested scope or selected source set.
    items: Sequence[_EvidenceItem]
        Final evidence passages actually shown to the answering model.
    mode: "bounded" | "exhaustive", optional
        Whether coverage of every requested source was attempted.
    unavailable: Sequence[pathlib.Path], optional
        Requested source files with no indexed passages.
    limits_hit: Sequence[str], optional
        Limits that excluded candidate evidence, including earlier stages.

    Returns
    -------
    dict[str, object]
        JSON-safe source coverage, missing paths and limiting reasons.

    Notes
    -----
    A represented source has at least one included original passage. This
    makes no claim that the whole source was reviewed or every finding was
    examined. Missing passages or unreadable files are not silently called
    verified absence of information.

    """

    expected = tuple(dict.fromkeys(requested))
    represented = {item.path for item in items}
    missing = tuple(path for path in expected if path not in represented)
    unreadable = set(unavailable)
    reasons = set(limits_hit)
    if missing and len(expected) > len(represented):
        reasons.add("source_coverage")
    if any(path in unreadable for path in missing):
        reasons.add("unindexed")
    return {
        "mode": mode,
        "requested_sources": len(expected),
        "represented_sources": len(represented.intersection(expected)),
        "missing_sources": [path.as_posix() for path in missing],
        "unindexed_sources": [
            path.as_posix() for path in missing if path in unreadable
        ],
        "complete": not missing,
        "passage_count": len(items),
        "estimated_evidence_tokens": evidence_tokens(items),
        "limits_hit": sorted(reasons),
        "meaning": "source representation, not full content review",
    }
