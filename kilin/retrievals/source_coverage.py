"""Recognize questions requiring complete source coverage.

Explicit all-source requests change the source-first evidence policy to
exhaustive for that turn. Merely referring to a numbered subset of papers
must not imply that every source in the project was requested.

Key Features
------------

- **Generic source wording**

    Recognize papers, articles, studies, documents, sources and PDFs.

- **Explicit exhaustive intent**

    Distinguish quantified documents from quantified entities and numeric
    document subsets. Use the existing code preference to resolve otherwise
    ambiguous pronouns conservatively.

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

from kilin.languages import MESSAGES
from kilin.retrievals.evidence_budget import (
    COVERAGE_BOUNDED, CoverageMode, _EvidenceItem, coverage_report,
)
from kilin.retrievals.requests import SourceGroupCoverage, group_coverage
from kilin.source_eligibility import without_source_filenames
from kilin.source_views import SourceGroup, SourceView

__all__ = [
    "asks_for_all_sources", "requested_source_count",
    "grouped_coverage_report", "group_operation_data",
]

_NUMBERS: Final = MESSAGES.number_words
_WORDS: Final = MESSAGES.all_documents

_CODE_LITERAL: Final[re.Pattern[str]] = re.compile(r"`[^`\n]*`")


def _coverage_wording(question: str) -> str:
    """Exclude file names and literal code from natural-language cues.

    Parameters
    ----------
    question: str
        Original user question.

    Returns
    -------
    str
        Wording with filename tokens and backticked literals removed.

    """

    return without_source_filenames(_CODE_LITERAL.sub(" ", question))


def _document_antecedent(prefix: str, allow_implicit: bool) -> bool:
    """Estimate whether a plural pronoun refers to documents.

    Parameters
    ----------
    prefix: str
        Natural-language wording preceding the pronoun.
    allow_implicit: bool
        Whether to treat an otherwise unresolved pronoun as documentary.

    Returns
    -------
    bool
        True for an explicit document target or an unambiguous document
        mention. With no recognized antecedent, use the caller's policy.

    Notes
    -----
    Prefer the first question target in the latest sentence or clause
    with such a target ("which functions read documents"). Later verbs
    in the same clause may introduce incidental objects. Without a
    focused target, competing plural mentions remain ambiguous. Do not
    inspect words after the pronoun or attempt full coreference.

    """

    clauses = _WORDS.CLAUSES.split(prefix)
    for clause in reversed(clauses):
        focused = _WORDS.FOCUSED_REFERENT.search(clause)
        if focused is not None:
            return focused.group("documents") is not None
    kinds = {match.group("documents") is not None
             for match in _WORDS.REFERENTS.finditer(prefix)}
    return kinds == {True} if kinds else allow_implicit


def asks_for_all_sources(
    question: str, *, allow_implicit_documents: bool = True,
) -> bool:
    """Detect requests for complete source coverage.

    Parameters
    ----------
    question: str
        Original question, before query expansion or reformulation.
    allow_implicit_documents: bool, optional
        Assume documents for an unresolved "all of them" or "each of
        them". Defaults to ``True`` for documentary follow-ups. A
        code-oriented intent can disable this fallback without disabling
        explicit documentary requests.

    Returns
    -------
    bool
        Whether a quantifier applies to documents ("each relevant paper",
        "all five papers", "across the works") or a plural pronoun can
        refer to documents. Quantified entities and numeric subsets
        without a document quantifier do not request exhaustive coverage.

    Notes
    -----
    This deterministic English wording heuristic does not resolve
    arbitrary grammatical constructions or antecedents in earlier turns.

    """

    wording = _coverage_wording(question)
    if _WORDS.ALL_SOURCES.search(wording):
        return True
    return any(
        _document_antecedent(wording[:match.start()], allow_implicit_documents)
        for match in _WORDS.ALL_OF_THEM.finditer(wording)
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
        The largest count of documents the question names ("review the
        five articles" is 5, "compare two papers" is 2); 0 when it names
        none. Counts of compound entities and non-documentary sources
        ("two study participants", "two sources of error") do not count.

    Examples
    --------
    >>> requested_source_count("Review the five articles for relevance")
    5
    >>> requested_source_count("How does it compare with the 2017 paper?")
    0

    """

    counts = []
    for match in _WORDS.COUNT.finditer(_coverage_wording(question)):
        token = match.group("count").casefold()
        counts.append(
            _NUMBERS.UP_TO_TWENTY[token] if token in _NUMBERS.UP_TO_TWENTY
            else int(token)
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
