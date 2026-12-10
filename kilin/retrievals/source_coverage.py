"""Recognize questions requiring complete source coverage.

Explicit all-source requests change the source-first evidence policy to
exhaustive for that turn. Merely referring to a numbered subset of papers
must not imply that every source in the project was requested.

Key Features
------------

- **Generic source wording**

    Recognize papers, articles, studies, documents, sources and PDFs.

- **Explicit exhaustive intent**

    Require all, each, every or across, not just a mentioned source count.

Module Structure
----------------

- ``asks_for_all_sources``

    Decide whether a question explicitly requests full source coverage.

- ``requested_source_count``

    How many sources a question asks about ("the five articles").

- ``grouped_coverage_report`` and ``group_operation_data``

    Distinguish logical selection from physical evidence representation.

Examples
--------
>>> asks_for_all_sources("Compare all five papers")
True
>>> asks_for_all_sources("Compare two papers")
False

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
import re
from typing import Final

from kilin.retrievals.evidence_budget import (
    COVERAGE_BOUNDED, CoverageMode, _EvidenceItem, coverage_report,
)
from kilin.retrievals.requests import SourceGroupCoverage, group_coverage
from kilin.source_views import SourceGroup, SourceView

__all__ = [
    "asks_for_all_sources", "requested_source_count",
    "grouped_coverage_report", "group_operation_data",
]

_DOCUMENTS: Final[str] = (
    r"(?:papers?|articles?|stud(?:y|ies)|documents?|sources?|pdfs?|works?)"
)
_PLURAL_DOCUMENTS: Final[str] = (
    r"(?:papers|articles|studies|documents|sources|pdfs|works)"
)
# After "all", "each" or "every", "work" is usually the verb ("how each
# function works"), so it names documents only after "across".
_QUANTIFIED_DOCUMENTS: Final[str] = (
    r"(?:papers?|articles?|stud(?:y|ies)|documents?|sources?|pdfs?)"
)
_ALL_SOURCES: Final[re.Pattern[str]] = re.compile(
    # "each study", "every selected document", "each of the papers".
    r"\b(?:each|every)(?:\s+(?:single|one))?"
    r"(?:\s+of\s+(?:the|these|those|my|our))?\s+(?:[\w-]+\s+)?"
    rf"{_QUANTIFIED_DOCUMENTS}\b"
    # "all five project papers", "all indexed sources".
    r"|\ball\b(?:\W+\w+){0,3}?\W+"
    r"(?:papers|articles|studies|documents|sources|pdfs)\b"
    rf"|\bacross (?:the |these |those )?{_DOCUMENTS}\b"
    r"|\b(?:two|three|four|five|six|seven|eight|nine|ten|[1-9]\d?)\W+"
    rf"(?:\w+\W+)?{_PLURAL_DOCUMENTS}\b",
    re.IGNORECASE,
)
_ALL_OF_THEM: Final[re.Pattern[str]] = re.compile(
    r"\b(?:all|each|every one) of (?:them|these|those)\b", re.IGNORECASE
)
_ANY_DOCUMENT: Final[re.Pattern[str]] = re.compile(
    rf"\b{_QUANTIFIED_DOCUMENTS}\b", re.IGNORECASE
)
# Things a code question is about; "each of them" then means them (#217).
_CODE_THINGS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:functions?|methods?|class(?:es)?|callers?|callees?|modules?|"
    r"scripts?|variables?|parameters?|arguments?|tests?|fields?|"
    r"attributes?|commands?|objects?|cells?|notebooks?|calls?|"
    r"exceptions?|endpoints?|components?|packages?|librar(?:y|ies)|"
    r"dependenc(?:y|ies)|tools?|files?)\b",
    re.IGNORECASE,
)
_EXHAUSTIVE_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(?:all|each|every|across)\b", re.IGNORECASE
)


def asks_for_all_sources(question: str) -> bool:
    """Detect explicit requests for every source in a collection.

    Parameters
    ----------
    question: str
        Original question, before query expansion or reformulation.

    Returns
    -------
    bool
        Whether the question asks for complete source coverage: "each
        study", "every document", "all five papers", "across these works",
        or "all of them" when "them" can be the sources. Questions about a
        specific number of papers without an all-source modifier are not
        exhaustive. "Each of them" in a question about code ("which
        functions call x, and what each of them does") refers to the code,
        unless the question also names documents; "work" after "all",
        "each" or "every" is the verb ("how each function works").

    """

    if not _EXHAUSTIVE_WORDS.search(question):
        return False
    if _ALL_SOURCES.search(question):
        return True
    return bool(
        _ALL_OF_THEM.search(question)
        and (_ANY_DOCUMENT.search(question)
             or not _CODE_THINGS.search(question))
    )


# Number words of a source count ("the five articles").
_NUMBER_WORDS: Final[dict[str, int]] = {
    word: value for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven "
        "twelve thirteen fourteen fifteen sixteen seventeen eighteen "
        "nineteen twenty".split()
    )
}
_COUNT: Final[re.Pattern[str]] = re.compile(
    rf"\b(?P<count>{'|'.join(_NUMBER_WORDS)}|[1-9]\d?)\W+"
    rf"(?:\w+\W+)?{_PLURAL_DOCUMENTS}\b",
    re.IGNORECASE,
)


def requested_source_count(question: str) -> int:
    """Return how many sources a question asks about, if it says.

    Parameters
    ----------
    question: str
        Original question, before query expansion or reformulation.

    Returns
    -------
    int
        The largest count of sources the question names ("review the five
        articles" is 5, "compare two papers" is 2); 0 when it names none.

    Examples
    --------
    >>> requested_source_count("Review the five articles for relevance")
    5
    >>> requested_source_count("How does it compare with the 2017 paper?")
    0

    """

    counts = []
    for match in _COUNT.finditer(question):
        token = match.group("count").casefold()
        counts.append(
            _NUMBER_WORDS[token] if token in _NUMBER_WORDS else int(token)
        )
    return max(counts, default=0)


def group_operation_data(view: SourceView) -> dict[str, object]:
    """Describe a captured grouped operation without source contents.

    Parameters
    ----------
    view: SourceView
        Frozen source organization and policy used by the retrieval call.

    Returns
    -------
    dict[str, object]
        Semantic revision and digest, index/selection identity and policy.

    """
    operation = view.operation
    return {
        "semantic_revision": operation.revision,
        "manifest_sha256": operation.manifest_sha256,
        "selected_generation": operation.selected_generation,
        "index_generation": operation.inventory.index_generation,
        "policy": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in asdict(operation.policy).items()
        },
        "scope_mode": operation.scope.mode,
        "scope_operands": [p.as_posix() for p in operation.scope.paths],
    }


def grouped_coverage_report(
    view: SourceView, items: Sequence[_EvidenceItem],
    selected: Sequence[SourceGroup], requested: Sequence[Path], *,
    mode: CoverageMode = COVERAGE_BOUNDED,
    limits_hit: Sequence[str] = (),
) -> tuple[dict[str, object], tuple[SourceGroupCoverage, ...]]:
    """Report selected anchors and actual physical member representation.

    Parameters
    ----------
    view: SourceView
        Captured grouped operation, including inactive-member diagnostics.
    items: Sequence[_EvidenceItem]
        Final original evidence items (shared passages occur only once).
    selected: Sequence[SourceGroup]
        Chosen logical groups, in ranking order.
    requested: Sequence[pathlib.Path]
        Requested anchors, including unselected groups in exhaustive mode.
    mode: CoverageMode, optional
        Bounded or exhaustive coverage. Defaults to bounded.
    limits_hit: Sequence[str], optional
        Resource limits identified during selection and allocation.

    Returns
    -------
    tuple[dict[str, object], tuple[SourceGroupCoverage, ...]]
        JSON-safe physical and logical coverage and selected group rows.

    Notes
    -----
    A shared member can represent several selected groups, but it cannot
    make an unselected group selected or its absent anchor represented.
    Lookup-only members are reported separately, never required for
    scientific evidence completeness. Coverage is not full-file reading.

    """
    anchors = {group.anchor: group for group in view.groups}
    chosen = {group.anchor for group in selected}
    requested_groups = tuple(anchors[path] for path in dict.fromkeys(
        (*requested, *(group.anchor for group in selected))
    ))
    rows = tuple(group_coverage(group, items) for group in selected)
    represented = {row.group.anchor for row in rows
                   if row.evidence_represented}
    read_anchors = {row.group.anchor for row in rows
                    if row.anchor_represented}
    missing_groups = [group.anchor.as_posix() for group in requested_groups
                      if group.anchor not in represented]
    missing_anchors = [group.anchor.as_posix() for group in requested_groups
                       if group.anchor not in read_anchors]
    unselected = tuple(group for group in requested_groups
                       if group.anchor not in chosen)
    physical = tuple(dict.fromkeys(path for group in requested_groups
                                   for path in group.evidence))
    indexed = {state.path for state in view.operation.inventory.files
               if state.indexed}
    coverage = coverage_report(
        physical, items, mode=mode,
        unavailable=tuple(path for path in physical if path not in indexed),
        limits_hit=limits_hit,
    )
    reasons = set(coverage["limits_hit"])
    if missing_anchors:
        reasons.add("group_coverage")
    coverage.update({
        "grouped": True,
        "physical_complete": coverage["complete"],
        "complete": coverage["complete"] and not missing_anchors,
        "requested_groups": len(requested_groups),
        "selected_groups": len(selected),
        "represented_groups": len(represented),
        "represented_anchors": len(read_anchors),
        "missing_groups": missing_groups,
        "missing_anchors": missing_anchors,
        "unselected_groups": [group.anchor.as_posix() for group in unselected],
        "unselected_group_details": [group_coverage(group, items).data()
                                     for group in unselected],
        "groups": [row.data() for row in rows],
        "limits_hit": sorted(reasons),
        "source_operation": group_operation_data(view),
        "meaning": "logical and physical representation, not full review",
    })
    return coverage, rows
