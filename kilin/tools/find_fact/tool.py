"""Find a fact, or a complete list, in one paper or in every paper.

"What sample size does that paper use?", "which model does each paper
use?", or "give a full list of the datasets in that paper" asks for a fact
or a complete list: a number, a setting, or the named models, datasets,
tools, or other things a paper includes. Search ranks a few passages, and
the ones that state the fact may not be among them, so this tool reads
every passage of the paper, or of every paper, in parts. The model notes the
facts in a part, with passage numbers, and a record of each paper keeps them
(``_record``). The answer is written from the records.

The scope is the paper the question names or points at ("that paper"),
otherwise every indexed file; so it is if the question names a paper but
needs others too ("which papers have more samples than A?"). Then the named
one is read first. Reading everything takes time, so by default the user
always chooses first: read everything, a quick answer, or cancel.
When the question names exact terms, the quick answer reads only the
passages that mention them, and of more than ``quick_passages`` the
best-ranked ones; otherwise, or when no passage mentions them, it answers
from the best-ranked passages directly. Before that answer, the answering
model checks whether those passages answer the question; if not, the
next-ranked passages are added, up to ``extra_searches`` times. Passages
are numbered once across all files, so every citation is unambiguous, and
citations to passages that do not exist are counted in the summary.

Files linked to those papers by a relation in ``related_evidence``, such as
their supplements, are read after them. The answer prompt says what they are
linked to and asks for their facts in the answer for that paper. The plan for
named documents lists them.

A document can word a term of the question differently: "37 ms exposure" for
"exposure time". When some of the exact terms have matches and others do not,
the quick answer also reads the passages ranked closest to the others, up to
one page of results.

Parts beyond ``max_model_calls`` are not read, and the answer says so. A
part whose notes stay incomplete is left out, and the answer names it. Only
of a document that was read completely may the answer say that it does not
state something. Only the cited passages are kept as evidence, because a
whole project has thousands of passages.

Key Features
------------

- **Everything, or quick**

    The user chooses between reading every passage in scope and a quick
    answer from exact-term hits or the best-ranked passages.

- **Search again**

    A quick answer from ranked passages reads further down the ranking
    when the answering model says the passages found do not answer.

- **A record for each file**

    Each file is read in parts with the shared document-notes service, and
    its record keeps what they state; the answer is written from the records.

- **Checked citations**

    One passage numbering across all files (the quick answer from ranked
    passages numbers them 1, 2, 3...); a quoted phrase cited to the wrong
    passage is moved to the one that contains it; invalid citations are
    counted, and only cited passages become evidence.

Module Structure
----------------

- ``FactSettings``

    Settings of ``find_fact`` in a project type.

- ``parse_settings``

    Validate ``find_fact`` settings from a project type.

- ``source_policies``

    Declare the relations that the settings follow.

- ``fact_prompt`` and ``ranked_prompt``

    Prompts that answer a question from what was found in the documents, or
    from ranked passages.

- ``run``

    Find a fact by reading every passage in scope, or quickly.

Examples
--------
This is an illustrative integration call, not a standalone doctest.
KíLín supplies the required tool context and conversation state.

``context`` is the ``ToolContext`` that KíLín passes to a tool:

>>> from kilin.tools import ToolRequest
>>> from kilin.tools.find_fact import FactSettings, run
>>> question = "how many epochs does each paper use?"
>>> request = ToolRequest(question, question)
>>> result = run(FactSettings(), request, context)

"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from itertools import chain, zip_longest
from pathlib import Path
from time import perf_counter
from typing import Final

from kilin._document_resolution import (
    DocumentResolution, DocumentResolutionError,
)
from kilin._evidence_provenance import _chunk_evidence, _located_text
from kilin.chunking import Chunk
from kilin.languages import MESSAGES, counted
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools import (
    CONFIRMATION_CHOICES, PLAN_CHOICE_CANCEL, PLAN_CHOICE_QUICK,
    ConfirmationPolicy, SourcePolicy, ToolContext, ToolPlan, ToolRequest,
    ToolResult, ToolSourceServices, check_choice, check_int, check_source_ids,
    confirm_plan, partial_result, reject_unknown,
)
from kilin.tools._shared.citations import (
    inspect_citations, link_worded_citations,
)
from kilin.tools._shared.document_notes import (
    plan_parts,
    quote_citations,
    source_coordinates,
    take_notes,
)
from kilin.tools._shared.enough_evidence import rank_until_answered
from kilin.tools._shared.planning import all_of, number_of
from kilin.tools._shared.search_sources import (
    linked_parents, resolved_search_sources, search_policies,
    searched_files, unindexed_sources,
)
from kilin.tools._shared.term_filter import (
    content_terms, matched_terms, term_hits, term_label,
)
from kilin.tools._shared.terms import either
from . import _configuration as _config
from ._record import (
    DocumentRecord, coverage_rule, findings_prompt, limit_findings,
    only_remarks, record_summary, record_text,
)
from .languages import MESSAGES as _WORDS

__all__ = [
    "FactSettings",
    "fact_prompt",
    "parse_settings",
    "ranked_prompt",
    "run",
    "source_policies",
]

_TEXTS: Final = MESSAGES.incomplete_answers
# "The answer for each document" must not list a supplement like a paper.
_LINKED: Final[str] = (
    '\nA file marked "linked to" belongs to the documents named there: put '
    "its facts in\nthe answers for those documents, not in an answer of its "
    "own, and name the file\nthat states each fact."
)


@dataclass(frozen=True, slots=True)
class FactSettings:
    """Settings of ``find_fact`` in a project type.

    Attributes
    ----------
    part_tokens: int
        Estimated tokens of passages per reading part (1000-16000).
    max_model_calls: int
        Most reading parts (1-500).
    confirmation: "always" | "when_large" | "never"
        When to ask before reading; ``always`` by default, because the user
        chooses between a thorough and a quick answer.
    large_batches: int
        With ``when_large``, plans with more parts than this ask first.
    quick_passages: int
        Most passages with an exact term of the question that a quick answer
        reads (5-500): those that are ranked best for the question.
    findings_tokens: int
        Estimated tokens of the findings that the answer is written from
        (1000-200000). Beyond that, those from the passages that are ranked
        best for the question are kept, and the answer says so.
    extra_searches: int
        For a quick answer from ranked passages, most times the next-ranked
        passages are added when the answering model says the passages found
        do not answer (0-5; 0 turns the check off).
    max_check_characters: int
        Maximum characters in the evidence-check prompt (128-100000).
        Oversized checks are skipped without dropping evidence.
    related_evidence: tuple[str, ...]
        Accepted relations whose directly linked files are read with the
        documents in scope; empty reads only those documents.

    """

    part_tokens: int = _config.DEFAULT_PART_TOKENS
    max_model_calls: int = _config.DEFAULT_MAX_MODEL_CALLS
    confirmation: ConfirmationPolicy = _config.DEFAULT_CONFIRMATION
    large_batches: int = _config.DEFAULT_LARGE_BATCHES
    quick_passages: int = _config.DEFAULT_QUICK_PASSAGES
    findings_tokens: int = _config.DEFAULT_FINDINGS_TOKENS
    extra_searches: int = _config.DEFAULT_EXTRA_SEARCHES
    max_check_characters: int = _config.DEFAULT_MAX_CHECK_CHARACTERS
    related_evidence: tuple[str, ...] = _config.DEFAULT_RELATED_EVIDENCE


def parse_settings(data: dict, where: str) -> FactSettings:
    """Validate ``find_fact`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    FactSettings
        Validated settings.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range.

    """

    names = (
        "part_tokens",
        "max_model_calls",
        "confirmation",
        "large_batches",
        "quick_passages",
        "findings_tokens",
        "extra_searches",
        "max_check_characters",
        "related_evidence",
    )
    reject_unknown(where, data, names)

    defaults = FactSettings()
    return FactSettings(
        part_tokens=check_int(
            where, data, "part_tokens", defaults.part_tokens, 1000, 16000
        ),
        max_model_calls=check_int(
            where, data, "max_model_calls", defaults.max_model_calls, 1, 500
        ),
        confirmation=check_choice(
            where,
            data,
            "confirmation",
            defaults.confirmation,
            CONFIRMATION_CHOICES,
        ),
        large_batches=check_int(
            where, data, "large_batches", defaults.large_batches, 0, 100
        ),
        quick_passages=check_int(
            where, data, "quick_passages", defaults.quick_passages, 5, 500
        ),
        findings_tokens=check_int(
            where, data, "findings_tokens", defaults.findings_tokens,
            1000, 200000,
        ),
        extra_searches=check_int(
            where, data, "extra_searches", defaults.extra_searches, 0, 5
        ),
        max_check_characters=check_int(
            where, data, "max_check_characters",
            defaults.max_check_characters, 128, 100000,
        ),
        related_evidence=check_source_ids(
            where, data, "related_evidence", defaults.related_evidence
        ),
    )


def source_policies(settings: FactSettings) -> tuple[SourcePolicy, ...]:
    """Declare the source policies that the settings can use.

    Parameters
    ----------
    settings: FactSettings
        Validated settings.

    Returns
    -------
    tuple[SourcePolicy, ...]
        The policies of a paper request and of a physical lookup.

    """

    return search_policies(settings.related_evidence)


def fact_prompt(
    question: str,
    found: str,
    coverage: str,
    guidance: str | None,
    *,
    linked: bool = False,
) -> tuple[str, str]:
    """Return the prompts that answer a question from what was found.

    Parameters
    ----------
    question: str
        The user's question.
    found: str
        What each document states, from ``record_text``.
    coverage: str
        What may be said about something that was not found, from
        ``coverage_rule``.
    guidance: str | None
        Answer guidance, such as a length target.
    linked: bool, optional
        True when some of it is from files that are read because they are
        linked to a document. Defaults to ``False``.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt.

    """

    system = (
        "You answer a factual question for KíLín from what was found in "
        "documents. Use only this, cite only passage numbers actually "
        "supplied, and never guess a number or name that is not there. "
        "Citation numbers are not page or cell numbers; use only explicit "
        "source coordinates."
    )
    user = f"""What was found:

{found}

Answer only what the question asks, directly. The same fact can stand in
several lines: state it once and group the citation numbers of every passage
that supports it, separated by commas. If no line ends with a passage number,
give no passage numbers. Leave out details the question does not ask for. When
it asks for a list, include every distinct item once. With several documents,
give the answer for each in which something was found. Name the others, in one
sentence, only if the question asks about each document.
{coverage}{_LINKED if linked else ""}
Follow any length or format the question asks for.\
{f" {guidance}" if guidance else ""}

Question: {question}"""
    return system, user


def ranked_prompt(
    question: str,
    passages: str,
    coverage: str,
    guidance: str | None,
    *,
    linked: bool = False,
) -> tuple[str, str]:
    """Return the prompts that answer a question from ranked passages.

    Parameters
    ----------
    question: str
        The user's question.
    passages: str
        The numbered passages, by document.
    coverage: str
        What may be said about something that is not in them, from
        ``coverage_rule``.
    guidance: str | None
        Answer guidance, such as a length target.
    linked: bool, optional
        True when some of them are from files that are linked to a document.
        Defaults to ``False``.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt.

    """

    system = (
        "You answer a factual question for KíLín from passages about "
        "documents. Use only them, cite only passage numbers actually "
        "supplied, and never guess a number or name they do not state. "
        "Citation numbers are not page or cell numbers; use only explicit "
        "source coordinates."
    )
    user = f"""Passages by document:

{passages}

Answer only what the question asks, directly. The passages often repeat
the same fact from different parts of a document: state each fact once and
group the citation numbers of every supporting passage together, separated
by commas. If there are no cited notes or numbered passages, give no passage
numbers. Leave out details the question does not ask for. When it asks for a
list, include every distinct item once. With several documents, give the answer
for each document.
{coverage}{_LINKED if linked else ""}
Follow any length or format the question asks for.\
{f" {guidance}" if guidance else ""}

Question: {question}"""
    return system, user


def run(
    settings: FactSettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """Read the documents in scope and answer the fact question.

    Parameters
    ----------
    settings: FactSettings
        The intent's settings.
    request: ToolRequest
        The question and the user's words.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        The streamed answer, the passages behind the notes as evidence,
        and a summary with the plan and the user's choice.

    """

    started = perf_counter()
    summary: dict[str, object] = {"name": "find_fact"}
    context.progress("Finding the documents to read")
    try:
        sources, resolution = resolved_search_sources(
            request, context, related=settings.related_evidence,
            answers=True,
        )
    except DocumentResolutionError as error:
        context.done("Unresolved document", evidence_count=0)
        return ToolResult(error.decision.message(), (), {
            **summary, "source_resolution": error.decision.record(),
        })
    unavailable = unindexed_sources(sources)
    summary["unsearchable_files"] = [p.as_posix() for p in unavailable]
    if not sources.chunks:
        context.done("No eligible documents", evidence_count=0)
        return ToolResult(
            _TEXTS.NO_DOCUMENTS_THERE,
            (), summary,
        )

    passages = _passages(sources, settings.part_tokens)
    quick = _quick(
        settings, request, context, sources, passages, resolution.mentions,
    )
    budget = passages.all_parts[: settings.max_model_calls]
    plan = ToolPlan(
        tool="find_fact",
        summary=(
            f"Read {all_of(len(passages.chunks), 'passage')} of "
            + (passages.files[0].name if len(passages.files) == 1
               else f"{len(passages.files)} files")
            + " to find the answer."
        ),
        scope=_plan_scope(passages, resolution),
        items=len(passages.chunks),
        batches=len(passages.all_parts),
        batches_to_run=len(budget),
        estimated_seconds=round(_estimate(budget, passages.texts), 1),
        quick_items=quick.items,
        quick_seconds=round(quick.seconds, 1),
        details=(f"Model: {context.model_id}",),
        quick_label=quick.label,
        quick_note=quick.note,
    )
    choice, asked = confirm_plan(
        plan, settings.confirmation, settings.large_batches, context
    )
    summary.update({"plan": plan.to_dict(), "choice": choice, "asked": asked})
    if quick.missing:
        summary["terms_without_hits"] = list(quick.missing)
    if choice == PLAN_CHOICE_CANCEL:
        context.done("Cancelled before reading", evidence_count=0)
        return ToolResult(
            _TEXTS.CANCELLED, (), summary
        )

    if choice == PLAN_CHOICE_QUICK and not quick.terms:
        reading, summary["extra_searches"] = _read_ranked(
            settings, request, context, passages, quick.ranking,
        )
    elif choice == PLAN_CHOICE_QUICK:
        reading = _read_parts(
            settings, request, context, passages, quick.parts, quick.ranking,
            whole=False,
        )
    else:
        # Parts beyond the model-call budget are left out.
        allowed = {id(part) for part in budget}
        reading = _read_parts(settings, request, context, passages, [
            (path, [part for part in parts if id(part) in allowed])
            for path, parts in passages.parts
        ], quick.ranking, whole=True)
    failures = reading.failures
    if reading.documents:
        summary["record"] = record_summary(reading.documents)
    if failures and not any(
            record.findings for record in reading.documents):
        return partial_result(
            ToolResult(
                _TEXTS.NO_USABLE_NOTES, (), summary,
            ),
            failures, completed=False,
        )
    sources.validate()
    context.done(
        f"Read {reading.read} of {len(passages.chunks)} passages",
        evidence_count=reading.read,
    )

    answer = _write(request, context, passages, reading, unavailable)
    sources.validate()
    answer, worded = link_worded_citations(answer, reading.citable)
    numbers = {index: number for number, index in reading.numbering.items()}
    answer, quotes = quote_citations(
        answer,
        {numbers[index]: passages.texts[index] for index in reading.given},
    )
    citations = inspect_citations(answer, len(reading.numbering))
    note = ""
    if choice == PLAN_CHOICE_QUICK:
        note = _quick_note(quick, reading.read)
    elif reading.read < len(passages.chunks):
        note = _WORDS.INCOMPLETE.format(
            read=reading.read, number=len(passages.chunks))
    if note:
        answer += f"\n\n*{note}*"
    kept = sum(len(record.findings) for record in reading.documents)
    left_out = sum(record.left_out for record in reading.documents)
    if left_out:
        note = _WORDS.LEFT_OUT.format(kept=kept, all=kept + left_out)
        answer += f"\n\n*{note}*"
    if unavailable:
        note = _TEXTS.NOT_READABLE.format(names=", ".join(
            path.as_posix() for path in unavailable))
        answer += f"\n\n*{note}*"
    summary.update(
        {
            "files": len(passages.files),
            "passages": len(passages.chunks),
            "passages_read": reading.read,
            "invalid_citations": list(citations.invalid_numbers),
            "quote_citations": quotes,
            "seconds": round(perf_counter() - started, 1),
        }
    )
    if worded:
        summary["linked_citations"] = worded
    if citations.invalid_groups:
        summary["invalid_citation_groups"] = list(citations.invalid_groups)

    # Evidence ``n`` is the passage the answer cites as [n].
    cited = set(citations.valid) - {
        number for failure in failures
        for number in failure["passage_numbers"]
    }
    evidence = tuple(
        _chunk_evidence(passages.chunks[index], number)
        for number, index in reading.numbering.items()
        if number in cited and index in reading.given
    )
    return partial_result(
        ToolResult(answer, evidence, summary, streamed=True), failures,
    )


@dataclass(frozen=True, slots=True)
class _Passages:
    """The passages of the documents in scope, with one numbering.

    The documents in scope come first: they keep their passage numbers and
    their place in the budget. The files linked to them follow, named with
    the documents they belong to, so that neither the user nor the model
    takes a supplement for another paper.

    Attributes
    ----------
    files: list[pathlib.Path]
        The documents, then the linked files.
    linked: list[pathlib.Path]
        The linked files.
    names: dict[pathlib.Path, str]
        Name of each file for the answer.
    chunks: list[Chunk]
        The passages of all files in this order.
    texts: list[str]
        Their texts.
    parts: list[tuple[pathlib.Path, list[list[int]]]]
        Per file, its parts for one model call each, as positions in
        ``chunks``.

    """

    files: list[Path]
    linked: list[Path]
    names: dict[Path, str]
    chunks: list[Chunk]
    texts: list[str]
    parts: list[tuple[Path, list[list[int]]]]

    @property
    def all_parts(self) -> list[list[int]]:
        """Return the parts of all files.

        Returns
        -------
        list[list[int]]
            The parts in reading order.

        """

        return [part for _, parts in self.parts for part in parts]


def _passages(sources: ToolSourceServices, part_tokens: int) -> _Passages:
    """Order the files and divide their passages into parts.

    Parameters
    ----------
    sources: ToolSourceServices
        The files that the request may read.
    part_tokens: int
        Tokens of one part.

    Returns
    -------
    _Passages
        The passages to read.

    """

    by_file: dict[Path, list[Chunk]] = defaultdict(list)
    for chunk in sources.chunks:
        by_file[chunk.path].append(chunk)
    files = list(by_file)
    documents = {group.anchor for group in sources.view.groups}
    linked = [path for path in files if path not in documents]
    files = [path for path in files if path in documents] + linked
    parents = linked_parents(sources)
    names = {
        path: path.name + (
            f" (linked to {', '.join(p.name for p in parents[path])})"
            if path in parents else ""
        )
        for path in files
    }
    chunks: list[Chunk] = []
    parts: list[tuple[Path, list[list[int]]]] = []
    for path in files:
        own = by_file[path]
        offset = len(chunks)
        parts.append((path, [
            [offset + index for index in part]
            for part in plan_parts(own, part_tokens)
        ]))
        chunks += own
    return _Passages(files, linked, names, chunks,
                     [chunk.text for chunk in chunks], parts)


@dataclass(frozen=True, slots=True)
class _Quick:
    """What the quick answer reads, and how the plan describes it.

    When the question names exact terms, only the passages that mention them
    are read, in parts; otherwise the best-ranked ones.

    Attributes
    ----------
    ranking: list[int]
        The passages, those ranked best for the question first.
    terms: tuple[str, ...]
        Exact terms of the question; ``()`` when no passage mentions one.
    found: tuple[str, ...]
        Those that a passage mentions.
    missing: tuple[str, ...]
        Those that no passage mentions.
    mentioned: int
        Number of passages that mention a term, also if not all are read.
    nearest: list[int]
        Passages closest to the missing terms, which are read, too.
    parts: list[tuple[pathlib.Path, list[list[int]]]]
        Per file, the parts to read for the terms.
    items: int
        Number of passages that are read, at most.
    seconds: float
        Expected time.
    label: str
        Name of the quick answer in the plan.
    note: str
        What it covers.

    """

    ranking: list[int]
    terms: tuple[str, ...]
    found: tuple[str, ...]
    missing: tuple[str, ...]
    mentioned: int
    nearest: list[int]
    parts: list[tuple[Path, list[list[int]]]]
    items: int
    seconds: float
    label: str
    note: str


def _quick(
    settings: FactSettings, request: ToolRequest, context: ToolContext,
    sources: ToolSourceServices, passages: _Passages,
    mentions: Collection[str],
) -> _Quick:
    """Find what a quick answer reads.

    Parameters
    ----------
    settings: FactSettings
        The intent's settings.
    request: ToolRequest
        The question and the user's words.
    context: ToolContext
        KíLín's services.
    sources: ToolSourceServices
        The files that the request may read, with their ranking.
    passages: _Passages
        Their passages.
    mentions: Collection[str]
        Words of the question that name a document.

    Returns
    -------
    _Quick
        The passages, with the words for the plan.

    """

    order = {
        chunk.identifier: index for index, chunk in enumerate(passages.chunks)
    }

    def closest(text: str) -> list[int]:
        """Return the passages in scope, those ranked best for a text first.

        Parameters
        ----------
        text: str
            The question, or one term of it.

        Returns
        -------
        list[int]
            Positions in ``passages.chunks``.

        """

        return list(dict.fromkeys(
            order[result.chunk.identifier]
            for result in sources.rank(text)
            if result.chunk.identifier in order
        ))

    ranking = closest(request.text)
    # Terms that no passage mentions are often the question's own wording
    # ("metadata table C6", "modular software extension"), not the paper's,
    # so the quick answer falls back to the ranked passages.
    terms, hits = term_hits(request.question, context, passages.chunks)
    if not terms or not hits:
        return _quick_ranked(settings, context, passages, ranking, terms)

    # In a large project, a term can stand in hundreds of passages.
    place = {index: number for number, index in enumerate(ranking)}
    best = sorted(hits, key=lambda index: place.get(index, len(ranking)))[
        : settings.quick_passages]
    # A term with matches must not hide one without: the passages closest to
    # the absent terms fill one more page of results.
    matched = matched_terms(terms, passages.chunks)
    missing = tuple(
        term for term in content_terms(terms, request.question, mentions)
        if term not in matched
    )
    label, note = term_label(matched if missing else terms, hits)
    if len(best) < len(hits):
        note += f"; the {len(best)} best are read"
    nearest: list[int] = []
    if missing:
        nearest = _take_turns(
            [closest(term) for term in missing], set(best),
            max(context.retrieval_count, len(missing)),
        )
        label = "Quick answer"
        note += "; none mentions " + " or ".join(
            f"“{term}”" for term in missing
        )
    if nearest:
        note += f", so the {len(nearest)} closest " + (
            "passage is" if len(nearest) == 1 else "passages are"
        ) + " read too"
    chosen = {*best, *nearest}
    parts = [
        (path, [part for part in (
            [index for index in part if index in chosen] for part in parts
        ) if part])
        for path, parts in passages.parts
    ]
    return _Quick(
        ranking, terms, matched if missing else terms, missing, len(hits),
        nearest, parts, len(chosen),
        _estimate([part for _, own in parts for part in own], passages.texts),
        label, note,
    )


def _quick_ranked(
    settings: FactSettings, context: ToolContext, passages: _Passages,
    ranking: list[int], missing: tuple[str, ...],
) -> _Quick:
    """Describe a quick answer from the best-ranked passages.

    Parameters
    ----------
    settings: FactSettings
        The intent's settings.
    context: ToolContext
        KíLín's services (``retrieval_count``).
    passages: _Passages
        The passages to search.
    ranking: list[int]
        The passages, those ranked best for the question first.
    missing: tuple[str, ...]
        Exact terms of the question, none of which a passage mentions.

    Returns
    -------
    _Quick
        The passages, with the words for the plan.

    """

    ranked = min(len(ranking), context.retrieval_count)
    note = (
        f"From the {number_of(ranked, 'best-ranked passage')}; may miss a "
        "fact stated elsewhere"
    )
    if missing:
        note = f"{term_label(missing, ())[1]}. {note}"
    # Estimate the worst-case selected passages, including the one
    # optional check and further ranked pages, before confirmation.
    potential = ranking[
        : context.retrieval_count * (settings.extra_searches + 1)
    ]
    seconds = _config.QUICK_ANSWER_SECONDS + _config.SPEED.seconds(
        sum(estimate_tokens(passages.texts[index]) for index in potential),
        calls=0,
    )
    if settings.extra_searches and len(ranking) > ranked:
        note += f"; may inspect up to {number_of(len(potential), 'passage')}"
        seconds += _config.SPEED.seconds(settings.max_check_characters / 4)
    return _Quick(ranking, (), (), missing, 0, [], [], len(potential),
                  seconds, "Quick answer", note)


def _quick_note(quick: _Quick, read: int) -> str:
    """Return the line under a quick answer that says what was read.

    Parameters
    ----------
    quick: _Quick
        The quick answer.
    read: int
        Number of passages read.

    Returns
    -------
    str
        The line, which names the terms that no passage mentions.

    """

    if not quick.terms:
        which = counted(read, _WORDS.BEST_RANKED)
    elif quick.items - len(quick.nearest) < quick.mentioned:
        which = _WORDS.BEST_WITH.format(
            number=read, all=quick.mentioned, terms=either(quick.found))
    else:
        which = counted(read, _WORDS.THOSE_WITH, terms=either(quick.found))
    missing = either(quick.missing)
    if quick.nearest:
        which = _WORDS.OR_CLOSEST.format(passages=which, terms=missing)
    elif quick.missing:
        which = _WORDS.NONE_WITH.format(passages=which, terms=missing)
    return _WORDS.QUICK.format(passages=which)


@dataclass(frozen=True, slots=True)
class _Reading:
    """What was read, as the answering model gets it.

    Attributes
    ----------
    material: str
        What was found, or the numbered passages, by document.
    names: frozenset[str]
        The documents that something in the material is from.
    citable: frozenset[int]
        The numbers in the material.
    numbering: dict[int, int]
        Citation numbers with the positions of their passages.
    given: list[int]
        Positions of the passages that were read.
    documents: list[DocumentRecord]
        What each document states; empty if the material is the passages
        themselves.
    failures: list[dict[str, object]]
        Parts that could not be read.

    """

    material: str
    names: frozenset[str]
    citable: frozenset[int]
    numbering: dict[int, int]
    given: list[int]
    documents: list[DocumentRecord]
    failures: list[dict[str, object]]

    @property
    def read(self) -> int:
        """Return the number of passages that were read.

        Returns
        -------
        int
            All that were given, without those of failed parts.

        """

        return len(self.given) - sum(
            int(item["passages"]) for item in self.failures
        )


def _read_parts(
    settings: FactSettings, request: ToolRequest, context: ToolContext,
    passages: _Passages, parts: list[tuple[Path, list[list[int]]]],
    ranking: list[int], *, whole: bool,
) -> _Reading:
    """Read some passages with the model, and keep what they state.

    Parameters
    ----------
    settings: FactSettings
        The intent's settings.
    request: ToolRequest
        The question and the user's words.
    context: ToolContext
        KíLín's services.
    passages: _Passages
        The passages to search.
    parts: list[tuple[pathlib.Path, list[list[int]]]]
        Per file, the parts to read.
    ranking: list[int]
        The passages, those ranked best for the question first.
    whole: bool
        Whether these are all passages, and not only those with a term.

    Returns
    -------
    _Reading
        The records of the documents, which cite the shared numbering.

    """

    def places(numbers: Collection[int]) -> str:
        """Tell where the passages with these numbers stand.

        Parameters
        ----------
        numbers: Collection[int]
            Numbers of cited passages.

        Returns
        -------
        str
            Their source coordinates, for the end of a line.

        """

        return source_coordinates(numbers, passages.chunks)

    failures: list[dict[str, object]] = []
    documents = _records(request.question, context, passages, parts,
                         whole=whole, failures=failures)
    limit_findings(
        documents, settings.findings_tokens,
        [index + 1 for index in ranking],
        lambda finding: estimate_tokens(
            finding.line() + places(finding.cited)),
    )
    findings = [finding for document in documents
                for finding in document.findings]
    return _Reading(
        record_text(documents, places),
        frozenset(document.name for document in documents
                  if document.findings),
        frozenset().union(*(finding.cited for finding in findings)),
        {index + 1: index for index in range(len(passages.chunks))},
        sorted(index for _, own in parts for part in own for index in part),
        documents, failures,
    )


def _read_ranked(
    settings: FactSettings, request: ToolRequest, context: ToolContext,
    passages: _Passages, ranking: list[int],
) -> tuple[_Reading, int]:
    """Give the best-ranked passages to the answer, without reading them first.

    The fact may rank just below the first page: when the answering model
    says that the passages found do not answer, the next page is added.

    Parameters
    ----------
    settings: FactSettings
        The intent's settings.
    request: ToolRequest
        The question and the user's words.
    context: ToolContext
        KíLín's services.
    passages: _Passages
        The passages to search.
    ranking: list[int]
        The passages, those ranked best for the question first.

    Returns
    -------
    tuple[_Reading, int]
        The passages, and how many pages were added. They are numbered 1, 2,
        3... in reading order, because small models confuse numbers with
        gaps such as [1] and [10].

    """

    ranked, searches = rank_until_answered(
        request.question,
        ranking,
        [_located_text(chunk) for chunk in passages.chunks],
        page=context.retrieval_count,
        rounds=settings.extra_searches,
        ask=context.ask_check or context.ask_router,
        max_characters=settings.max_check_characters,
    )
    numbering = dict(enumerate(sorted(ranked), start=1))
    by_file: dict[Path, list[str]] = {path: [] for path in passages.files}
    for number, index in numbering.items():
        chunk = passages.chunks[index]
        by_file[chunk.path].append(
            f"[{number}] {_located_text(chunk).strip()}")
    # Files in two folders can have the same name.
    shown = [(passages.names[path], lines)
             for path, lines in by_file.items() if lines]
    return _Reading(
        "\n\n".join("\n".join((f"{name}:", *lines)) for name, lines in shown),
        frozenset(name for name, _ in shown), frozenset(numbering), numbering,
        sorted(ranked), [], [],
    ), searches


def _write(
    request: ToolRequest, context: ToolContext, passages: _Passages,
    reading: _Reading, unavailable: Sequence[Path],
) -> str:
    """Write the answer from what was read.

    Parameters
    ----------
    request: ToolRequest
        The question and the user's words.
    context: ToolContext
        KíLín's services.
    passages: _Passages
        The passages to search.
    reading: _Reading
        What was found, or the passages.
    unavailable: Sequence[pathlib.Path]
        Selected files without text.

    Returns
    -------
    str
        The streamed answer.

    """

    documents = reading.documents
    linked = any(passages.names[path] in reading.names
                 for path in passages.linked)
    if documents:
        system, prompt = fact_prompt(
            request.question, reading.material, coverage_rule(documents),
            request.guidance, linked=linked,
        )
    else:
        # The other passages of the same file can state what these do not.
        given = frozenset(reading.given)
        documents = [
            DocumentRecord(
                passages.names[path], passages=sum(map(len, parts)),
                read=len(given.intersection(chain.from_iterable(parts))),
            ) for path, parts in passages.parts
        ]
        system, prompt = ranked_prompt(
            request.question, reading.material, coverage_rule(documents),
            request.guidance, linked=linked,
        )
    if unavailable:
        prompt += ("\n\nSome selected files have no indexed text. "
                   "Do not infer facts or absence from those files.")
    paths = {passages.chunks[reading.numbering[number]].path
             for number in reading.citable}
    # The prompt tells what may be called absent. The general instruction for
    # incomplete reading never lets a document "not state" something.
    complete = not unavailable and all(
        document.complete for document in documents)
    return context.write(context.instruct(
        system, source_count=len(paths), incomplete_coverage=not complete,
    ), prompt, None)


def _records(
    question: str, context: ToolContext, passages: _Passages,
    parts_by_file: Sequence[tuple[Path, list[list[int]]]],
    *, whole: bool, failures: list[dict[str, object]],
) -> list[DocumentRecord]:
    """Read the parts of each file and keep a record of what it states.

    Parameters
    ----------
    question: str
        The question.
    context: ToolContext
        KíLín's services.
    passages: _Passages
        The passages to search.
    parts_by_file: Sequence[tuple[pathlib.Path, list[list[int]]]]
        Per file, the passage positions of its parts.
    whole: bool
        Whether these are all passages, up to the limit of model calls. For a
        quick answer it is False: the progress messages say so, and files
        without parts are left out.
    failures: list[dict[str, object]]
        Gets the failed parts, so that the others are still read.

    Returns
    -------
    list[DocumentRecord]
        One for each file, also if none of its parts could be read.

    """

    sizes = {path: sum(map(len, parts)) for path, parts in passages.parts}
    documents = []
    for path, parts in parts_by_file:
        if not parts and not whole:
            continue
        notes = take_notes(
            question, path.name, passages.texts, parts, context,
            what="paper" if path.suffix.lower() == ".pdf" else "file",
            whole=whole, failures=failures, passages=passages.chunks,
            prompts=findings_prompt, empty=only_remarks, placed=False,
        )
        document = DocumentRecord(
            passages.names[path], passages=sizes[path],
            read=sum(len(parts[number - 1]) for number, _ in notes),
        )
        for number, lines in notes:
            document.add(lines, {
                index + 1: passages.texts[index]
                for index in parts[number - 1]
            })
        documents.append(document)
    return documents


def _take_turns(
    rankings: Sequence[Sequence[int]], skip: Collection[int], count: int,
) -> list[int]:
    """Pick passages from several rankings in turns, the best ones first.

    Parameters
    ----------
    rankings: Sequence[Sequence[int]]
        Passage indices per ranking, best first.
    skip: Collection[int]
        Passages that are read anyway; they take no place.
    count: int
        Most passages to pick.

    Returns
    -------
    list[int]
        Distinct passages: the best of every ranking, then the second
        best, and so on.

    """

    picked: dict[int, None] = {}
    for index in chain.from_iterable(zip_longest(*rankings)):
        if len(picked) >= count:
            break
        if index is not None and index not in skip:
            picked[index] = None
    return list(picked)


def _plan_scope(passages: _Passages, resolution: DocumentResolution) -> str:
    """Say which files a reading plan covers.

    Parameters
    ----------
    passages: _Passages
        The passages to read, with their files.
    resolution: DocumentResolution
        Which documents the question means, and how KíLín knows it.

    Returns
    -------
    str
        The scope shown in the plan.

    """

    if resolution.status != "restricted":
        return searched_files(len(passages.files), resolution)
    named = ", ".join(path.name for path in resolution.paths)
    linked = ", ".join(path.name for path in passages.linked)
    return (f"{named} ({resolution.reason})"
            + (f", with linked {linked}" if linked else ""))


def _estimate(
    parts: list[list[int]], texts: list[str]
) -> float:
    """Estimate the time of the notes calls and the answer.

    Parameters
    ----------
    parts: list[list[int]]
        Passage positions per part.
    texts: list[str]
        Texts of all passages.

    Returns
    -------
    float
        The seconds, for the plan. No call is limited by them.

    """

    return _config.SPEED.seconds(
        len(parts) * _config.NOTES_PROMPT_TOKENS
        + sum(estimate_tokens(texts[index]) for part in parts
              for index in part),
        len(parts) * _config.NOTE_REPLY_TOKENS + _config.ANSWER_REPLY_TOKENS,
        calls=len(parts),
    )
