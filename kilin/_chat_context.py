"""Construct bounded, request-local excerpts of the current chat.

Compact context is historical data, not current documentary evidence,
behavioral instructions or retrieved conversation memory. Selection uses
the existing saved turn representations and history eligibility; it never
summarizes with a model or writes back to the conversation.

Key Features
------------
- **Policy and identity boundaries**

    The caller supplies authoritative history exclusions, the recent
    window, actually restored turns and exact remembered identities.

- **Deterministic bounded selection**

    Newest usable whole pairs take precedence and are rendered in
    chronological order. The aggregate estimate includes all formatting
    and optional prompt-composition overhead supplied by the caller.

Module Structure
----------------
- ``CompactChatContext``: immutable section and selection diagnostics.
- ``build_chat_context``: select and render eligible committed turns.

Examples
--------
Build a section after the direct-answer coordinator has resolved the
authoritative policy and deduplication identities::

    context = build_chat_context(
        turns, config, history_policy="relevant", enabled=True,
        max_tokens=512, restored_turn_ids=restored_ids,
        excluded_turn_ids=exclusions, memory_turn_uuids=memory_ids,
    )

The caller must still check actual template and context-window capacity.

"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from kilin._citation_text import remove_history_citations
from kilin._model_completion import strip_thinking
from kilin.answering import (
    _history_answer,
    _ignores_conversation,
    _stored_representation,
    turn_representation,
)
from kilin.project_type import (
    HISTORY_POLICY_CHOICES,
    HISTORY_POLICY_NONE,
    HISTORY_POLICY_RECENT,
    HistoryPolicy,
    ProjectType,
)
from kilin.retrievals.document_reading import estimate_tokens

__all__ = ["CompactChatContext", "build_chat_context"]

_Reason = Literal[
    "disabled",
    "zero_budget",
    "history_none",
    "no_candidates",
    "no_eligible_turns",
    "budget_exhausted",
    "selected",
]

_HEADER: Final[str] = (
    "EARLIER CHAT CONTEXT (compact excerpts; not source evidence)"
)


@dataclass(frozen=True, slots=True)
class CompactChatContext:
    """The rendered optional chat context and its selection metadata.

    Attributes
    ----------
    text: str
        User-side historical data section. Empty when no pair is selected.
    turn_ids: tuple[int, ...]
        Original one-based positions in chronological order.
    summary_models: tuple[str | None, ...]
        Saved summary-model provenance, if available, in turn order.
        None indicates no recorded model provenance for that excerpt.
        These identifiers are never included in the rendered section.
    omitted_count: int
        Number of positions within the considered policy window not
        rendered, including exclusions, duplicates and unusable pairs.
        Zero when selection was not attempted.
    estimated_tokens: int
        Aggregate estimate for the section and any supplied overhead.
        Zero for an absent section; not a tokenizer observation.
    reason: _Reason
        Selection status or reason that no section was produced.
    budget_limited: bool
        Whether a usable pair exceeded the budget or the remaining
        allowance could not fit even a minimal pair.

    """

    text: str = ""
    turn_ids: tuple[int, ...] = ()
    summary_models: tuple[str | None, ...] = ()
    omitted_count: int = 0
    estimated_tokens: int = 0
    reason: _Reason = "no_candidates"
    budget_limited: bool = False


def _clean_excerpt(text: str) -> str:
    """Sanitize a saved assistant excerpt just like historical answers.

    Parameters
    ----------
    text: str
        Stored or reconstructed representation of a previous answer.

    Returns
    -------
    str
        Visible text without historical prose citations, with whitespace
        collapsed so that excerpt text cannot introduce new label lines.

    """

    return " ".join(remove_history_citations(strip_thinking(text)).split())


def _render_pair(number: int, question: str, summary: str) -> str:
    """Label one complete compact question/answer pair.

    Parameters
    ----------
    number: int
        Original one-based position in the active branch.
    question: str
        Bounded, whitespace-normalized historical user question.
    summary: str
        Bounded, sanitized assistant excerpt.

    Returns
    -------
    str
        Labeled pair without source labels or raw evidence.

    """

    return (
        f"Earlier turn {number}\n"
        f"User: {question}\n"
        f"Assistant excerpt: {summary}"
    )


def _compact_pair(
    turn: object,
    number: int,
    project: ProjectType,
) -> tuple[str, str | None] | None:
    """Read one eligible representation without changing the saved turn.

    Parameters
    ----------
    turn: object
        Committed turn with its original question, answer and parameters.
    number: int
        Original one-based position of this turn in the active branch.
    project: ProjectType
        Effective project configuration for historical intent fallback.

    Returns
    -------
    tuple[str, str | None] | None
        Rendered pair and optional saved summary-model provenance, or
        None when the original turn cannot supply a usable pair.

    Notes
    -----
    The original answer must pass exact-history eligibility before a
    stored excerpt can be used. Malformed optional completion metadata
    cannot establish eligibility for this new channel. If a valid-shaped
    stored excerpt is unusable after sanitation, reconstruct it from
    the original answer instead of making a new model call.

    """

    question = getattr(turn, "question", None)
    answer = getattr(turn, "answer", None)
    parameters = getattr(turn, "parameters", {})
    if (
        not isinstance(question, str)
        or not question.strip()
        or not isinstance(answer, str)
        or not isinstance(parameters, dict)
        or not isinstance(parameters.get("completion", {}), dict)
        or _ignores_conversation(turn, project)
        or _history_answer(turn) is None
    ):
        return None

    representation = _stored_representation(turn, number)
    question = " ".join(str(representation["question"]).split())
    summary = _clean_excerpt(str(representation["summary"]))
    if not summary:
        # A saved excerpt can satisfy shape and length validation while
        # containing only thinking or old citations. Reuse the existing
        # deterministic first-sentence construction in this case.
        representation = turn_representation(turn, number)
        question = str(representation["question"])
        summary = _clean_excerpt(str(representation["summary"]))
    if not question or not summary:
        return None

    model = representation.get("summary_model")
    provenance = model if isinstance(model, str) and model.strip() else None
    return _render_pair(number, question, summary), provenance


def build_chat_context(
    turns: Sequence[object],
    project: ProjectType,
    *,
    history_policy: HistoryPolicy,
    enabled: bool,
    max_tokens: int,
    recent_turn_ids: Sequence[int] = (),
    restored_turn_ids: Collection[int] = frozenset(),
    excluded_turn_ids: Collection[int] = frozenset(),
    memory_turn_uuids: Collection[str] = frozenset(),
    overhead_text: str = "",
) -> CompactChatContext:
    """Select and render compact excerpts of committed current-chat turns.

    Parameters
    ----------
    turns: Sequence[object]
        Only committed turns in the active branch, in original order.
    project: ProjectType
        Effective project configuration for historical intent fallback.
    history_policy: HistoryPolicy
        Current resolved history policy. Relevant may include earlier
        turns regardless of standalone classification; recent is
        restricted to the already resolved window; none excludes all.
    enabled: bool
        Whether this optional context channel is enabled.
    max_tokens: int
        Validated nonnegative aggregate estimated token budget.
    recent_turn_ids: Sequence[int], optional
        Existing recent window from ``select_history``. Used only for
        recent policy, without widening or backfilling the window.
    restored_turn_ids: Collection[int], optional
        Original positions of exact question/answer pairs actually
        restored for the consumer, not merely selected history IDs.
    excluded_turn_ids: Collection[int], optional
        Authoritatively excluded positions, including disliked answers
        when the applicable history feedback policy excludes them.
    memory_turn_uuids: Collection[str], optional
        Durable identities of already supplied exact memory hits.
        No other memory policy or text similarity is applied here.
    overhead_text: str, optional
        Additional prompt text incurred only for a nonempty section,
        such as the provenance guard, separators and repeated current
        request. Included in the aggregate estimate but not rendered.

    Returns
    -------
    CompactChatContext
        Whole pairs in chronological order, selection diagnostics, and
        an aggregate estimate not exceeding the supplied budget.
        Empty context has no heading, overhead or token cost.

    Raises
    ------
    ValueError
        If the enable flag, budget, history policy or a recent-turn
        position is invalid.

    Notes
    -----
    This helper does not resolve feedback, retrieve memory, tokenize
    messages, invoke models, access the filesystem or persist data.
    Real template/window accounting belongs to the direct consumer.

    """

    if type(enabled) is not bool:
        raise ValueError("Compact context enabled must be boolean.")
    if type(max_tokens) is not int or max_tokens < 0:
        raise ValueError("Compact context budget must be nonnegative.")
    if history_policy not in HISTORY_POLICY_CHOICES:
        raise ValueError("Invalid compact context history policy.")

    if not enabled:
        return CompactChatContext(reason="disabled")
    if max_tokens == 0:
        return CompactChatContext(reason="zero_budget")
    if history_policy == HISTORY_POLICY_NONE:
        return CompactChatContext(reason="history_none")

    # Recent uses the existing eligible window even if some of those
    # turns were not restored or are unsuitable as compact excerpts.
    numbers: Sequence[int]
    if history_policy == HISTORY_POLICY_RECENT:
        if any(
            type(number) is not int or not 1 <= number <= len(turns)
            for number in recent_turn_ids
        ):
            raise ValueError("Recent positions must name committed turns.")
        numbers = sorted(set(recent_turn_ids))
    else:
        numbers = range(1, len(turns) + 1)
    if not numbers:
        return CompactChatContext()

    blocked = frozenset(excluded_turn_ids) | frozenset(restored_turn_ids)
    remembered = frozenset(memory_turn_uuids)
    selected: list[tuple[int, str, str | None]] = []
    section = _HEADER
    budget_limited = False

    # Check the cheapest possible next pair before scanning older turns.
    # This avoids reading an entire long chat after filling the budget.
    minimum = "\n\n" + _render_pair(1, "x", "x")
    if estimate_tokens(overhead_text) > max_tokens:
        return CompactChatContext(
            omitted_count=len(numbers),
            reason="budget_exhausted",
            budget_limited=True,
        )
    for number in reversed(numbers):
        if number in blocked:
            continue
        if estimate_tokens(overhead_text + section + minimum) > max_tokens:
            budget_limited = True
            break
        turn = turns[number - 1]
        identity = getattr(turn, "conversation_turn_uuid", None)
        if isinstance(identity, str) and identity in remembered:
            continue
        pair = _compact_pair(turn, number, project)
        if pair is None:
            continue
        rendered, model = pair
        candidate = section + "\n\n" + rendered
        if estimate_tokens(overhead_text + candidate) > max_tokens:
            # Try older, shorter pairs rather than truncate this pair or
            # let it prevent all remaining eligible entries from fitting.
            budget_limited = True
            continue
        selected.append((number, rendered, model))
        section = candidate

    omitted_count = len(numbers) - len(selected)
    if not selected:
        return CompactChatContext(
            omitted_count=omitted_count,
            reason=(
                "budget_exhausted" if budget_limited else "no_eligible_turns"
            ),
            budget_limited=budget_limited,
        )

    # Selection is newest first; render in the original order. Reordering
    # preserves the exact character-count estimate and all delimiters.
    selected.reverse()
    text = "\n\n".join((_HEADER, *(pair[1] for pair in selected)))
    return CompactChatContext(
        text=text,
        turn_ids=tuple(pair[0] for pair in selected),
        summary_models=tuple(pair[2] for pair in selected),
        omitted_count=omitted_count,
        estimated_tokens=estimate_tokens(overhead_text + text),
        reason="selected",
        budget_limited=budget_limited,
    )
