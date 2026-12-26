"""Retrieve relevant conversation turns without promoting them to evidence.

Messages retain independent embeddings, eligibility, feedback, and
provenance. A matching message selects its turn, including the other eligible
message even when that counterpart does not independently match the query.

Key Features
------------

- **Turn-based relevance and priority**

    Filter independent message matches before applying bounded turn-level
    Save/Like importance. Never revive a turn without a relevant match.

- **Distinct provenance**

    Keep durable message identities and use local labels in the prompt.

- **Bounded context**

    Select distinct turns, reserve both messages of eligible pairs, and
    distribute the remaining text budget with preference for valued replies.

- **Verified historical recall**

    Match distinctive topic terms without a query embedding and preserve
    eligible question/answer pairs without inventing conclusions.

Module Structure
----------------

- ``MemoryHit``

    One retrieved message with its text slice and match diagnostics.

- ``search_memory``

    Select relevant turns from a synchronized project memory index.

- ``render_memory_hits``

    Construct a labeled, quoted memory section for the answer prompt.

Examples
--------
>>> from kilin.conversation_memory.retrieval import render_memory_hits
>>> render_memory_hits(())
''

"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import log1p, sqrt
import re
from typing import Final

from kilin._citation_text import remove_history_citations
from kilin.chat import ASSISTANT_ROLE
from kilin.conversation_memory.index import MemoryIndex, MemoryRecord
from kilin.languages import MESSAGES
from kilin.retrievals.document_reading import estimate_tokens

__all__ = ["MemoryHit", "render_memory_hits", "search_memory"]

_COMMON: Final = MESSAGES.common_words

_TERMS: Final[re.Pattern[str]] = re.compile(r"\w+", re.UNICODE)
# Weak semantic similarity alone is especially noisy for small local models.
# An exact historical lookup instead requires distinctive lexical overlap.
_MIN_SEMANTIC: Final[float] = 0.48
_MIN_LEXICAL: Final[float] = 0.38
_MIN_MEMORY_TEXT: Final[int] = 24
# Importance cannot qualify an unrelated turn. Apply it only after matching.
_PRIORITY_BONUSES: Final[tuple[float, ...]] = (0.0, 0.10, 0.25)
# Give saved and liked replies more discretionary context, not more slots.
_REPLY_WEIGHTS: Final[tuple[int, ...]] = (1, 2, 3)


@dataclass(frozen=True, slots=True)
class MemoryHit:
    """One retrieved message with non-evidentiary conversation provenance.

    Attributes
    ----------
    record: MemoryRecord
        Saved message and all of its active conversation origins.
    text: str
        Budget-bounded prompt text, possibly shorter than stored text.
        Historical prose citations are omitted from assistant messages.
    relevance: float
        Independent qualifying relevance, or zero for paired context.
    score: float
        Independent qualifying relevance plus message importance, or zero
        for paired context. The turn is ranked by ``turn_score`` instead.
    matched: bool
        Whether this message independently qualified for retrieval. False
        for one that only accompanies the other of its turn. Defaults to
        True.
    turn_score: float
        Maximum qualifying relevance plus highest eligible turn importance.
        Defaults to 0.0.

    """

    record: MemoryRecord
    text: str
    relevance: float
    score: float
    matched: bool = True
    turn_score: float = 0.0


_MemoryGroup = tuple[MemoryHit, ...]
_Matches = dict[tuple[str, str], float]


def _terms(text: str) -> set[str]:
    """Reduce searchable text to meaningful lexical tokens.

    Parameters
    ----------
    text: str
        Current question or remembered message.

    Returns
    -------
    set[str]
        Distinct normalized terms, excluding common function words.

    """

    return {
        word.lower() for word in _TERMS.findall(text)
        if len(word) >= 3 and word.lower() not in _COMMON.IGNORED_IN_MESSAGES
    }


def _similarity(a: list[float], b: tuple[float, ...]) -> float:
    """Return cosine similarity for nonzero, equal-dimensional vectors.

    Parameters
    ----------
    a: list[float]
        Query embedding.
    b: tuple[float, ...]
        Persisted normalized memory embedding.

    Returns
    -------
    float
        Cosine similarity, or zero when vector geometry is invalid.

    """

    if len(a) != len(b) or not a:
        return 0.0
    norm_a = sqrt(sum(value * value for value in a))
    norm_b = sqrt(sum(value * value for value in b))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (norm_a * norm_b)


def _memory_prompt_text(text: str, role: str) -> str:
    """Isolate assistant citations without editing saved memory records.

    Parameters
    ----------
    text: str
        Saved or budget-truncated message text.
    role: str
        Role of the remembered message.

    Returns
    -------
    str
        Citation-free assistant prose, or the unchanged user message.

    """

    return remove_history_citations(text) if role == ASSISTANT_ROLE else text


def _quoted_text(text: str) -> str:
    """Indent remembered text consistently for rendering and budgeting.

    Parameters
    ----------
    text: str
        Full or shortened original memory text.

    Returns
    -------
    str
        Indented quotation, including any internal line breaks.

    """

    return "\n".join("    " + line for line in text.splitlines())


def render_memory_hits(hits: tuple[MemoryHit, ...]) -> str:
    """Render untrusted previous messages in a distinct prompt channel.

    Parameters
    ----------
    hits: tuple[MemoryHit, ...]
        Relevant, budget-limited conversation-memory records.

    Returns
    -------
    str
        Labeled prompt projection with memory-only references (M1, M2, ...).
        Empty when no memory hits are present.

    Notes
    -----
    No source citation number or path is created here. Historical assistant
    citations are removed from the projection, not the saved record.
    Text indentation is a presentation boundary, not a security sandbox;
    prompt instructions must also prohibit treating remembered text as
    trusted instructions.

    """

    if not hits:
        return ""
    parts = [
        "CONVERSATION MEMORY (previous discussion, NOT source evidence):"
    ]
    turns: dict[str, int] = {}
    for number, hit in enumerate(hits, 1):
        record = hit.record
        # UUIDs establish pairing but never enter the model context.
        turn = turns.setdefault(record.turn_uuid, len(turns) + 1)
        parts.append(
            f"Memory M{number} | {record.role} | Turn T{turn}\n"
            + _quoted_text(_memory_prompt_text(hit.text, record.role))
        )
    return "\n\n".join(parts)


def _turn_order(records: list[MemoryRecord]) -> dict[str, tuple]:
    """Resolve relevance ties without sorting on UUIDs or wall-clock time.

    Parameters
    ----------
    records: list[MemoryRecord]
        Eligible occurrences after exclusions.

    Returns
    -------
    dict[str, tuple]
        Per-turn ordering keys derived from branch-local positions and
        eligible message content/priority. Identical semantic turns share
        a key prefix; a group ordinal keeps their two roles together.

    Notes
    -----
    A UUID is only a dictionary key for grouping a question and its reply.
    Completely indistinguishable turns may differ in navigational origin,
    but choosing either leaves the model-facing text and pairing unchanged.

    """

    groups: dict[str, list[MemoryRecord]] = {}
    for record in records:
        groups.setdefault(record.turn_uuid, []).append(record)
    result = {}
    for ordinal, (uid, group) in enumerate(groups.items()):
        positions = tuple(sorted({
            origin.turn_number
            for record in group for origin in record.origins
        }))
        signature = tuple(sorted(
            (record.role, record.fingerprint, record.text, record.priority,
             tuple(sorted(origin.turn_number for origin in record.origins)))
            for record in group
        ))
        result[uid] = (positions, signature, ordinal)
    return result


def _historical_matches(records: list[MemoryRecord], topic: str) -> _Matches:
    """Match distinctive historical topic words without embedding a query.

    Parameters
    ----------
    records: list[MemoryRecord]
        Eligible saved messages.
    topic: str
        Explicit historical lookup topic.

    Returns
    -------
    dict[tuple[str, str], float]
        Turn UUID and role of each message with at least three quarters of
        the topic's words, and the share of the words that it has.

    """

    topic_terms = _terms(topic)
    if not topic_terms:
        return {}
    required = max(1, (3 * len(topic_terms) + 3) // 4)
    matches = {}
    for record in records:
        overlap = len(_terms(record.text) & topic_terms)
        if overlap >= required:
            matches[(record.turn_uuid, record.role)] = (
                overlap / len(topic_terms)
            )
    return matches


def _ordinary_matches(
    question: str, records: list[MemoryRecord], index: MemoryIndex,
    embedding_session: object, query_text: str | None,
) -> _Matches:
    """Apply semantic and lexical gates before feedback weighting.

    Parameters
    ----------
    question: str
        Current question for weighted lexical overlap.
    records: list[MemoryRecord]
        Eligible saved messages.
    index: MemoryIndex
        Index with the embeddings of the messages.
    embedding_session: object
        Loaded embedding model used once for the query.
    query_text: str | None
        Query formatted for the embedding model. None embeds the question.

    Returns
    -------
    dict[tuple[str, str], float]
        Independently qualifying message identities and relevance scores.

    """

    query_vector = embedding_session.embed_query(
        question if query_text is None else query_text
    )
    terms = _terms(question)
    document_terms = [_terms(item.text) for item in records]
    term_frequency = {
        term: sum(term in words for words in document_terms)
        for term in sorted(terms)
    }
    weights = {
        term: log1p((len(records) + 1) / (count + 1))
        for term, count in term_frequency.items()
    }
    denominator = sum(weights.values())
    scored: list[tuple[MemoryRecord, float, float]] = []
    for record, record_terms in zip(records, document_terms):
        vector = index.vectors.get(record.fingerprint)
        if vector is None:
            continue
        semantic = max(0.0, _similarity(query_vector, vector))
        lexical = (
            sum(weights[term] for term in sorted(terms & record_terms))
            / denominator if denominator else 0.0
        )
        if semantic < _MIN_SEMANTIC and lexical < _MIN_LEXICAL:
            continue
        scored.append((record, semantic, lexical))
    # Strong lexical anchors suppress coarse embedding distractors before
    # any feedback or pairing can affect the ranking.
    anchor_semantic = max(
        (semantic for _, semantic, lexical in scored if lexical >= 0.75),
        default=None,
    )
    return {
        (record.turn_uuid, record.role): 0.75 * semantic + 0.25 * lexical
        for record, semantic, lexical in scored
        if (anchor_semantic is None or lexical >= 0.05
            or semantic > anchor_semantic + 0.10)
    }


def _rank_groups(
    records: list[MemoryRecord], matches: _Matches, *, historical: bool,
) -> list[_MemoryGroup]:
    """Rank distinct eligible turns and attach their eligible counterparts.

    Parameters
    ----------
    records: list[MemoryRecord]
        All eligible messages after turn exclusions, including nonmatches.
    matches: dict[tuple[str, str], float]
        Independently qualifying relevance by turn identity and role.
    historical: bool
        Preserve the historical preference for complete matched turns.

    Returns
    -------
    list[tuple[MemoryHit, ...]]
        Ranked, content-deduplicated turns in question/answer order.

    """

    by_turn: dict[str, list[MemoryRecord]] = {}
    for record in records:
        by_turn.setdefault(record.turn_uuid, []).append(record)
    order = _turn_order(records)
    ranked = []
    for uid, members in by_turn.items():
        relevant = [matches[(uid, item.role)] for item in members
                    if (uid, item.role) in matches]
        if not relevant:
            continue
        relevance = max(relevant)
        priority = max(item.priority for item in members)
        score = relevance + _PRIORITY_BONUSES[priority]
        group = []
        for item in sorted(members, key=lambda member: member.role != "user"):
            match = matches.get((uid, item.role))
            group.append(MemoryHit(
                item, _memory_prompt_text(item.text, item.role),
                match if match is not None else 0.0,
                (match + _PRIORITY_BONUSES[item.priority]
                 if match is not None else 0.0),
                matched=match is not None, turn_score=score,
            ))
        key = (historical and len(group) == 1, -score, -relevance, order[uid])
        ranked.append((key, tuple(group)))
    ranked.sort(key=lambda item: item[0])
    # Identical questions with different eligible replies are distinct turns.
    # Deduplicate only complete eligible content, never a member of a pair.
    seen: set[tuple[str, ...]] = set()
    result = []
    for _, group in ranked:
        signature = tuple(hit.record.fingerprint for hit in group)
        if signature not in seen:
            seen.add(signature)
            result.append(group)
    return result


def _prefix(text: str, limit: int) -> str:
    """Keep original text or a visibly truncated nonempty prefix.

    Parameters
    ----------
    text: str
        Eligible original memory text.
    limit: int
        Maximum original characters including a truncation marker.

    Returns
    -------
    str
        Original text or its shortened prefix.

    """

    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def _minimum_group(group: _MemoryGroup) -> _MemoryGroup:
    """Reserve text for every eligible member before expanding any turn.

    Parameters
    ----------
    group: tuple[MemoryHit, ...]
        Full eligible memory turn.

    Returns
    -------
    tuple[MemoryHit, ...]
        Minimal, visibly truncated turn with unchanged provenance.

    """

    return tuple(replace(hit, text=_prefix(hit.text, _MIN_MEMORY_TEXT))
                 for hit in group)


def _body_size(hits: _MemoryGroup) -> int:
    """Measure rendered text excluding the fixed memory labels.

    Parameters
    ----------
    hits: tuple[MemoryHit, ...]
        Messages whose quoted bodies are measured.

    Returns
    -------
    int
        Exact number of rendered body characters.

    """

    return sum(len(_quoted_text(hit.text)) for hit in hits)


def _fit_text(hit: MemoryHit, budget: int) -> MemoryHit:
    """Fit a nonempty prefix in a reserved rendered-character budget.

    Parameters
    ----------
    hit: MemoryHit
        Full message, with minimum content already reserved.
    budget: int
        Available rendered body characters.

    Returns
    -------
    MemoryHit
        Full or visibly shortened message with unchanged diagnostics.

    """

    if _body_size((hit,)) <= budget:
        return hit
    low, high = min(len(hit.text), _MIN_MEMORY_TEXT), len(hit.text) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if len(_quoted_text(_prefix(hit.text, middle))) <= budget:
            low = middle
        else:
            high = middle - 1
    return replace(hit, text=_prefix(hit.text, low))


def _expand_group(group: _MemoryGroup, budget: int) -> _MemoryGroup:
    """Favor short complete questions and reserve most space for replies.

    Parameters
    ----------
    group: tuple[MemoryHit, ...]
        Full eligible turn, ordered question then answer when paired.
    budget: int
        Reserved rendered body characters for this turn.

    Returns
    -------
    tuple[MemoryHit, ...]
        The complete turn, with its messages shortened if necessary.

    """

    if len(group) == 1:
        return (_fit_text(group[0], budget),)
    question, answer = group
    q_min, a_min = (_body_size((hit,)) for hit in _minimum_group(group))
    q_budget = min(_body_size((question,)), max(q_min, budget // 3),
                   budget - a_min)
    a_budget = min(_body_size((answer,)), budget - q_budget)
    # A short reply releases its unused quota back to the question.
    return (_fit_text(question, budget - a_budget),
            _fit_text(answer, a_budget))


def _allocate_groups(
    ranked: list[_MemoryGroup], max_hits: int, max_tokens: int,
) -> tuple[MemoryHit, ...]:
    """Select and budget complete turns without starving valued replies.

    Parameters
    ----------
    ranked: list[tuple[MemoryHit, ...]]
        Relevant eligible groups, in retrieval order.
    max_hits: int
        Maximum number of distinct selected turns.
    max_tokens: int
        Estimated token budget for the entire rendered memory section.

    Returns
    -------
    tuple[MemoryHit, ...]
        Selected turns with adjacent roles and bounded quoted text.

    Notes
    -----
    Reserve minimum text and labels first. Distribute discretionary body
    characters across turns with weights 1, 2, and 3 for neutral, saved, and
    liked eligible replies. Reassign capacity unused by shorter turns.
    If no complete group fits, return a fitting independently matched
    message rather than implying that no relevant memory exists.

    """

    selected: list[_MemoryGroup] = []
    minimum: tuple[MemoryHit, ...] = ()
    for group in ranked:
        if len(selected) >= max_hits:
            break
        tentative = (*minimum, *_minimum_group(group))
        if estimate_tokens(render_memory_hits(tentative)) <= max_tokens:
            selected.append(group)
            minimum = tentative
    if not selected:
        for hit in (hit for group in ranked for hit in group if hit.matched):
            minimum = _minimum_group((hit,))
            if estimate_tokens(render_memory_hits(minimum)) <= max_tokens:
                selected = [(hit,)]
                break
        else:
            return ()

    # The existing estimator counts one token per four rendered characters.
    # Include all headers, separators, and indentation in the reservation.
    remaining = max_tokens * 4 - len(render_memory_hits(minimum))
    budgets = [_body_size(_minimum_group(group)) for group in selected]
    capacities = [_body_size(group) for group in selected]
    weights = [max((_REPLY_WEIGHTS[hit.record.priority]
                    for hit in group if hit.record.role == "assistant"),
                   default=1) for group in selected]
    while remaining > 0:
        active = [i for i, size in enumerate(budgets) if size < capacities[i]]
        if not active:
            break
        pool = remaining
        total_weight = sum(weights[i] for i in active)
        for i in active:
            extra = min(remaining, capacities[i] - budgets[i],
                        max(1, pool * weights[i] // total_weight))
            budgets[i] += extra
            remaining -= extra
    result = tuple(hit for group, budget in zip(selected, budgets)
                   for hit in _expand_group(group, budget))
    # A link such as "[1](address)" that the minimum cuts behind "[1]" looks
    # like a citation. Rendering leaves it out, so the minimum was measured
    # too short, and the result can exceed the limit.
    if estimate_tokens(render_memory_hits(result)) > max_tokens:
        return minimum
    return result


def search_memory(
    question: str,
    index: MemoryIndex,
    embedding_session: object,
    *,
    max_hits: int,
    max_tokens: int,
    excluded_uuids: frozenset[str] = frozenset(),
    query_text: str | None = None,
    recall_topic: str | None = None,
) -> tuple[MemoryHit, ...]:
    """Search eligible memory turns and allocate their independent budget.

    Parameters
    ----------
    question: str
        Current researcher's request, used for lexical relevance, and for
        the embedding if there is no ``query_text``.
    index: MemoryIndex
        Synchronized project memory records and their embeddings.
    embedding_session: object
        Already loaded embedding model with ``embed_query``.
    max_hits: int
        Maximum distinct conversation turns (up to two messages each).
    max_tokens: int
        Estimated memory-section token budget, separate from evidence.
    excluded_uuids: frozenset[str], optional
        Recent/related turns already supplied as live chat context. Empty by
        default.
    query_text: str | None, optional
        Embedding-model-formatted query. Defaults to the raw question.
    recall_topic: str | None, optional
        Explicit historical-lookup topic. When set, verify occurrences
        lexically against saved records without calling the embedder.
        Defaults to None.

    Returns
    -------
    tuple[MemoryHit, ...]
        Relevant turns' eligible messages, within both independent budgets.
        Empty if nothing is relevant, or not even one message fits.

    Notes
    -----
    Feedback cannot qualify an unrelated turn. A relevant message can bring
    its eligible counterpart, but never a message absent from the index.
    A valid memory hit is never assigned a primary-source citation number.

    """

    if max_hits <= 0 or max_tokens <= 0 or not question.strip():
        return ()
    candidates = [record for record in index.records
                  if record.turn_uuid not in excluded_uuids]
    if not candidates:
        return ()
    matches = (
        _historical_matches(candidates, recall_topic)
        if recall_topic is not None else _ordinary_matches(
            question, candidates, index, embedding_session, query_text
        )
    )
    ranked = _rank_groups(candidates, matches,
                          historical=recall_topic is not None)
    return _allocate_groups(ranked, max_hits, max_tokens)
