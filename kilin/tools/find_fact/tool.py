"""Find a fact, or a complete list, in one paper or in every paper.

"What sample size does that paper use?", "which model does each paper
use?", or "give a full list of the datasets in that paper" asks for a fact
or a complete list: a number, a setting, or the named models, datasets,
tools, or other things a paper includes. Search ranks a few passages, and
the ones that state the fact may not be among them, so this tool reads
every passage of the paper, or of every paper, in parts and takes notes
with passage numbers. The answer is written from the notes, per paper.

The scope is the paper the question names or points at ("that paper"),
otherwise every indexed file. Reading everything takes time, so by default
the user always chooses first: read everything, a quick answer, or cancel.
When the question names exact terms, the quick answer takes notes on only
the passages that mention them; otherwise, or when no passage mentions
them, it answers from the best-ranked passages directly. Before that
answer, the answering model checks whether those passages answer the
question; if not, the next-ranked passages are added, up to
``extra_searches`` times. Passages are numbered once across all files,
so every citation is unambiguous, and citations to passages that do not
exist are counted in the summary.

Files linked to those papers by a relation in ``related_evidence``, such as
their supplements, are read after them. The answer prompt says what they are
linked to and asks for their facts in the answer for that paper. The plan for
named documents lists them.

A document can word a term of the question differently: "37 ms exposure" for
"exposure time". When some of the exact terms have matches and others do not,
the quick answer also reads the passages ranked closest to the others, up to
one page of results.

Parts beyond ``max_model_calls`` are not read, and the answer says so. A
failed notes call gives that part no notes; it is not retried. Only the
cited passages are kept as evidence, because a whole project has thousands
of passages.

Key Features
------------

- **Everything, or quick**

    The user chooses between reading every passage in scope and a quick
    answer from exact-term hits or the best-ranked passages.

- **Search again**

    A quick answer from ranked passages reads further down the ranking
    when the answering model says the passages found do not answer.

- **Notes per file**

    Each file is read in parts with the shared document-notes service;
    the answer is written from the notes, one document at a time.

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

- ``fact_prompt``

    Prompts that answer a fact question from notes or passages.

- ``run``

    Find a fact by reading every passage in scope, or quickly.

Private helpers read the parts, find the cited passage numbers, and
estimate the time; they are not part of the public API.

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

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, zip_longest
from pathlib import Path
from time import perf_counter
from typing import Final

from kilin.tools import partial_result
from kilin._evidence_provenance import _chunk_evidence, _located_text
from kilin.chunking import Chunk
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools._shared.citations import (
    inspect_citations, link_worded_citations,
)
from kilin.tools._shared.enough_evidence import rank_until_answered
from kilin.tools._shared.document_notes import (
    plan_parts,
    quote_citations,
    take_notes,
)
from kilin._document_resolution import DocumentResolutionError
from kilin.tools._shared.search_sources import (
    linked_parents, resolved_search_sources, search_policies,
    unindexed_sources,
)
from . import _configuration as _config
from kilin.tools import (
    SourcePolicy,
    ToolContext,
    ToolRequest,
    ToolResult,
    check_choice,
    check_int,
    check_source_ids,
    reject_unknown,
)
from kilin.tools import (
    CONFIRMATION_CHOICES,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_QUICK,
    ConfirmationPolicy,
    ToolPlan,
    confirm_plan,
)
from kilin.tools._shared.term_filter import (
    content_terms, matched_terms, term_hits, term_label,
)

__all__ = [
    "FactSettings",
    "fact_prompt",
    "parse_settings",
    "run",
    "source_policies",
]

# Rough speeds of an 8B 4-bit model on Apple silicon, for estimates only.
_PROMPT_TOKENS_PER_SECOND: Final[float] = _config.PROMPT_TOKENS_PER_SECOND
_REPLY_TOKENS_PER_SECOND: Final[float] = _config.REPLY_TOKENS_PER_SECOND
# For estimates only: a notes prompt without its passages, the fixed cost
# of one notes call, and the fixed cost of a quick answer.
_NOTES_PROMPT_TOKENS: Final[int] = _config.NOTES_PROMPT_TOKENS
_CALL_SECONDS: Final[float] = _config.CALL_SECONDS
_QUICK_ANSWER_SECONDS: Final[float] = _config.QUICK_ANSWER_SECONDS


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
    notes: Sequence[tuple[str, list[str]]],
    guidance: str | None,
    *,
    quick: bool = False,
    linked: bool = False,
) -> tuple[str, str]:
    """Return the prompts that answer a fact question from notes.

    Parameters
    ----------
    question: str
        The user's question.
    notes: Sequence[tuple[str, list[str]]]
        Per file: its name and its note lines (or, for a quick answer, its
        numbered passages).
    guidance: str | None
        Answer guidance, such as a length target.
    quick: bool, optional
        True when the material is ranked passages, not notes from reading
        everything. Defaults to ``False``.
    linked: bool, optional
        True when the material has files that are read because they are
        linked to a document. Defaults to ``False``.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt.

    """

    material = "passages" if quick else "notes"
    # "The answer for each document" must not list a supplement like a paper.
    together = (
        '\nA file marked "linked to" belongs to the documents named there: '
        "put its facts in\nthe answers for those documents, not in an answer "
        "of its own, and name the file\nthat states each fact."
    ) if linked else ""
    system = (
        f"You answer a factual question for KíLín from {material} about "
        "documents. Use only them, cite only passage numbers actually "
        "supplied, and never guess a number or name they do not state. "
        "Citation numbers are not page or cell numbers; use only explicit "
        "source coordinates."
    )
    blocks = "\n\n".join(
        f"{name}:\n" + ("\n".join(lines) if lines else "NOTHING FOUND")
        for name, lines in notes
    )
    user = f"""{material.capitalize()} by document:

{blocks}

Answer only what the question asks, directly. The {material} often repeat
the same fact from different parts of a document: state each fact once and
group the citation numbers of every supporting passage together, separated
by commas. If there are no cited notes or numbered passages, give no passage
numbers. Leave out details the question does not ask for. When it asks for a
list, include every distinct item once. With several documents, give the answer
for each
document, and say plainly when the examined material does not state it.\
{together}
Follow any length or format the question asks for.\
{f" {guidance}" if guidance else ""}

Question: {question}"""
    return system, user


def run(
    settings: FactSettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """Find a fact by reading every passage in scope, or quickly.

    Parameters
    ----------
    settings: FactSettings
        The intent's settings.
    request: ToolRequest
        The question, with the earlier turns it points back to.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        The streamed answer, the cited passages as evidence, and a summary
        of the plan, the choice, and what was read.

    """

    started = perf_counter()
    summary: dict[str, object] = {"name": "find_fact"}
    context.progress("Finding the documents to read")
    try:
        sources, resolution = resolved_search_sources(
            request, context, related=settings.related_evidence,
        )
    except DocumentResolutionError as error:
        context.done("Unresolved document", evidence_count=0)
        return ToolResult(error.decision.message(), (), {
            **summary, "source_resolution": error.decision.record(),
        })
    scope = (list(resolution.paths)
             if resolution.status == "restricted" else [])
    why = resolution.reason
    summary["unsearchable_files"] = [
        p.as_posix() for p in unindexed_sources(sources)
    ]
    if not sources.chunks:
        context.done("No eligible documents", evidence_count=0)
        return ToolResult(
            "The requested scope has no eligible indexed documents.",
            (), summary,
        )
    files = list(dict.fromkeys(chunk.path for chunk in sources.chunks))
    unavailable = unindexed_sources(sources)
    summary["unsearchable_files"] = [p.as_posix() for p in unavailable]
    if not files:
        context.done("No eligible documents", evidence_count=0)
        return ToolResult(
            "The requested scope has no eligible indexed documents.",
            (), summary,
        )

    # The documents in scope come first: they keep their passage numbers and
    # their place in the budget. The files linked to them follow, named with
    # the documents they belong to, so that neither the user nor the model
    # takes a supplement for another paper.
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

    # One passage numbering across all files: each file's parts hold
    # indices into ``passages``.
    per_file = [
        (path, [chunk for chunk in sources.chunks if chunk.path == path])
        for path in files
    ]
    passages: list[Chunk] = [
        chunk for _, chunks in per_file for chunk in chunks
    ]
    texts = [chunk.text for chunk in passages]
    parts_by_file: list[tuple[Path, list[list[int]]]] = []
    offset = 0
    for path, chunks in per_file:
        parts = plan_parts(chunks, settings.part_tokens)
        parts_by_file.append(
            (path, [[offset + index for index in part] for part in parts])
        )
        offset += len(chunks)
    all_parts = [part for _, parts in parts_by_file for part in parts]
    budget = all_parts[: settings.max_model_calls]

    order = {chunk.identifier: index for index, chunk in enumerate(passages)}

    def closest(text: str) -> list[int]:
        """Return the passages in scope, those ranked best for a text first.

        Parameters
        ----------
        text: str
            The question, or one term of it.

        Returns
        -------
        list[int]
            Indices into ``passages``.

        """

        return list(dict.fromkeys(
            order[result.chunk.identifier]
            for result in sources.rank(text)
            if result.chunk.identifier in order
        ))

    ranking = closest(request.text)
    ranked = ranking[: context.retrieval_count]

    # Quick: when the question names exact terms, only the passages that
    # mention them (read in parts, per file); otherwise the ranked ones.
    # Terms that no passage mentions are often the question's own wording
    # ("metadata table C6", "modular software extension"), not the paper's,
    # so the quick answer falls back to the ranked passages.
    terms, hits = term_hits(request.question, context, passages)
    missing: tuple[str, ...] = ()
    if terms and not hits:
        missing, terms = terms, ()
    # A term with matches must not hide one without: the passages closest to
    # the absent terms fill one more page of results.
    found, exact = terms, hits
    nearest: list[int] = []
    if terms:
        matched = matched_terms(terms, passages)
        missing = tuple(
            term for term in content_terms(
                terms, request.question, resolution.mentions,
            ) if term not in matched
        )
        if missing:
            found = matched
            nearest = _take_turns(
                [closest(term) for term in missing], set(exact),
                max(context.retrieval_count, len(missing)),
            )
            hits = sorted((*exact, *nearest))
    hit_set = set(hits)
    quick_by_file = [
        (
            path,
            [[index for index in part if index in hit_set] for part in parts],
        )
        for path, parts in parts_by_file
    ]
    quick_by_file = [
        (path, [part for part in parts if part])
        for path, parts in quick_by_file
    ]
    if terms:
        label, note = term_label(found, exact)
        if missing:
            label = "Quick answer"
            note += "; none mentions " + " or ".join(
                f"“{term}”" for term in missing
            )
        if nearest:
            note += f", so the {len(nearest)} closest " + (
                "passage is" if len(nearest) == 1 else "passages are"
            ) + " read too"
        quick_parts = [part for _, parts in quick_by_file for part in parts]
        quick_seconds = _estimate(quick_parts, texts)
    else:
        label = "Quick answer"
        note = (
            f"From the {len(ranked)} best-ranked "
            f"{'passage' if len(ranked) == 1 else 'passages'}; may miss a "
            "fact stated elsewhere"
        )
        if missing:
            note = f"{term_label(missing, ())[1]}. {note}"
        # Estimate the worst-case selected passages, including the one
        # optional check and further ranked pages, before confirmation.
        quick_limit = min(
            len(ranking),
            context.retrieval_count * (settings.extra_searches + 1),
        )
        potential = ranking[:quick_limit]
        if settings.extra_searches and len(ranking) > len(ranked):
            note += f"; may inspect up to {len(potential)} passages"
        quick_seconds = (
            _QUICK_ANSWER_SECONDS
            + sum(estimate_tokens(texts[index]) for index in potential)
            / _PROMPT_TOKENS_PER_SECOND
        )
        if settings.extra_searches and len(ranking) > len(ranked):
            quick_seconds += (
                _CALL_SECONDS
                + settings.max_check_characters
                / 4 / _PROMPT_TOKENS_PER_SECOND
            )

    plan = ToolPlan(
        tool="find_fact",
        summary=(
            f"Read all {len(passages)} passages of "
            + (files[0].name if len(files) == 1 else f"{len(files)} files")
            + " to find the answer."
        ),
        scope=_plan_scope(files, scope, linked, why),
        items=len(passages),
        batches=len(all_parts),
        batches_to_run=len(budget),
        estimated_seconds=round(_estimate(budget, texts), 1),
        quick_items=len(hits) if terms else len(potential),
        quick_seconds=round(quick_seconds, 1),
        details=(f"Model: {context.model_id}",),
        quick_label=label,
        quick_note=note,
    )
    choice, asked = confirm_plan(
        plan, settings.confirmation, settings.large_batches, context
    )
    summary.update({"plan": plan.to_dict(), "choice": choice, "asked": asked})
    if missing:
        summary["terms_without_hits"] = list(missing)
    if choice == PLAN_CHOICE_CANCEL:
        context.done("Cancelled before reading", evidence_count=0)
        return ToolResult(
            "Cancelled; no model calls were made.", (), summary
        )

    failures: list[dict[str, object]] = []
    # Citation number -> passage index. Notes cite the shared numbering;
    # ranked passages are numbered 1, 2, 3... in reading order, because
    # small models confuse gapped numbers such as [1] and [10].
    numbering = {index + 1: index for index in range(len(passages))}
    if choice == PLAN_CHOICE_QUICK and terms:
        material = _notes(
            request.question,
            quick_by_file,
            texts,
            context,
            whole=False,
            failures=failures,
            passages=passages,
            names=names,
        )
        read = len(hits)
        given = sorted(hits)
    elif choice == PLAN_CHOICE_QUICK:
        # The fact may rank just below the first page: when the answering
        # model says the passages found do not answer, read further down.
        ranked, searches = rank_until_answered(
            request.question,
            ranking,
            [_located_text(chunk) for chunk in passages],
            page=context.retrieval_count,
            rounds=settings.extra_searches,
            ask=context.ask_check or context.ask_router,
            max_characters=settings.max_check_characters,
        )
        summary["extra_searches"] = searches
        numbering = {
            number: index
            for number, index in enumerate(sorted(ranked), start=1)
        }
        material = []
        for path in files:
            lines = [
                f"[{number}] {_located_text(passages[index]).strip()}"
                for number, index in numbering.items()
                if passages[index].path == path
            ]
            if lines:
                material.append((names[path], lines))
        read = len(ranked)
        given = sorted(ranked)
    else:
        # Parts beyond the model-call budget are left out.
        allowed = {id(part) for part in budget}
        in_budget = [
            (path, [part for part in parts if id(part) in allowed])
            for path, parts in parts_by_file
        ]
        material = _notes(
            request.question,
            in_budget,
            texts,
            context,
            whole=True,
            failures=failures,
            passages=passages,
            names=names,
        )
        read = sum(len(part) for part in budget)
        given = sorted(index for part in budget for index in part)
    read -= sum(int(item["passages"]) for item in failures)
    if failures and not any(lines for _, lines in material):
        return partial_result(
            ToolResult(
                "No usable notes are available to answer.", (), summary,
            ),
            failures, completed=False,
        )
    sources.validate()
    context.done(
        f"Read {read} of {len(passages)} passages",
        evidence_count=read,
    )

    system, prompt = fact_prompt(
        request.question,
        material,
        request.guidance,
        quick=choice == PLAN_CHOICE_QUICK and not terms,
        linked=any(
            name == names[path] for name, _ in material for path in linked
        ),
    )
    if failures:
        prompt += (
            "\n\nSome reading parts failed. Answer only from the supplied "
            "notes; do not infer absence from missing notes."
        )
    if unavailable:
        prompt += ("\n\nSome selected files have no indexed text. "
                   "Do not infer facts or absence from those files.")
    # Final notes may omit even successfully read passages. In the ranked
    # quick path, raw numbered passages rather than notes are supplied.
    if choice == PLAN_CHOICE_QUICK and not terms:
        cited = set(numbering)
    else:
        cited = inspect_citations(
            "\n".join(line for _, lines in material for line in lines),
            len(numbering),
        ).valid
    given_set = set(given)
    paths = {passages[numbering[number]].path for number in cited
             if numbering[number] in given_set}
    answer = context.write(context.instruct(
        system, source_count=len(paths), incomplete_coverage=True,
    ), prompt, None)
    sources.validate()
    answer, linked = link_worded_citations(answer, cited)
    number_of = {index: number for number, index in numbering.items()}
    answer, quotes = quote_citations(
        answer, {number_of[index]: texts[index] for index in given}
    )
    citation_report = inspect_citations(answer, len(numbering))
    invalid = list(citation_report.invalid_numbers)
    if choice == PLAN_CHOICE_QUICK:
        which = (
            "passages that mention " + " or ".join(found)
            if terms
            else "best-ranked passages"
        )
        if nearest:
            which += " or are closest to " + " or ".join(
                f"“{term}”" for term in missing
            )
        elif missing:
            which += " (no passage mentions " + " or ".join(
                f"“{term}”" for term in missing
            ) + ")"
        answer += (
            f"\n\n*Quick answer from the {read} {which}; ask again and "
            "choose Continue to read everything.*"
        )
    elif read < len(passages):
        answer += (
            f"\n\n*Read {read} of {len(passages)} passages; "
            "reading coverage is incomplete.*"
        )
    if unavailable:
        answer += "\n\n*No searchable text: " + ", ".join(
            path.as_posix() for path in unavailable
        ) + ".*"
    summary.update(
        {
            "files": len(files),
            "passages": len(passages),
            "passages_read": read,
            "invalid_citations": invalid,
            "quote_citations": quotes,
            "seconds": round(perf_counter() - started, 1),
        }
    )

    if linked:
        summary["linked_citations"] = linked
    if citation_report.invalid_groups:
        summary["invalid_citation_groups"] = list(
            citation_report.invalid_groups
        )

    # Evidence ``n`` is the passage the answer cites as [n].
    cited = _cited(answer, len(numbering)) - {
        number for failure in failures
        for number in failure["passage_numbers"]
    }
    evidence = tuple(
        _chunk_evidence(passages[index], number)
        for number, index in numbering.items()
        if number in cited and index in given
    )
    return partial_result(
        ToolResult(answer, evidence, summary, streamed=True), failures,
    )


def _notes(
    question: str,
    parts_by_file: Sequence[tuple[Path, list[list[int]]]],
    texts: Sequence[str],
    context: ToolContext,
    *,
    whole: bool,
    failures: list[dict[str, object]] | None = None,
    passages: Sequence[Chunk] | None = None,
    names: Mapping[Path, str] | None = None,
) -> list[tuple[str, list[str]]]:
    """Take notes on each file's parts; return the note lines per file.

    Files without parts are left out. ``whole`` is False for a quick
    reading of only some passages, which changes the progress messages.

    Parameters
    ----------
    question: str
        Question or request to analyze.
    parts_by_file: Sequence[tuple[Path, list[list[int]]]]
        Selected text parts grouped by source file.
    texts: Sequence[str]
        Text passages or fields to inspect.
    context: ToolContext
        Tool context for the current request.
    whole: bool
        Whether to use the complete source text.
    failures: list[dict[str, object]] | None, optional
        Collect failed parts while keeping validated notes from other parts.
    passages: Sequence[Chunk] | None, optional
        Original indexed passages, used for physical source coordinates.
    names: Mapping[Path, str] | None, optional
        How the answer prompt names each file; the file name by default.

    Returns
    -------
    list[tuple[str, list[str]]]
        Per-file summaries and their extracted note lines.

    """

    material: list[tuple[str, list[str]]] = []
    for path, parts in parts_by_file:
        if not parts:
            continue

        notes = take_notes(
            question, path.name, texts, parts, context,
            what="paper" if path.suffix.lower() == ".pdf" else "file",
            whole=whole, failures=failures, passages=passages,
        )
        if notes:
            material.append(
                ((names or {}).get(path, path.name),
                 [line for _, lines in notes for line in lines])
            )
    return material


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


def _plan_scope(
    files: Sequence[Path], scope: Sequence[Path],
    linked: Sequence[Path], why: str,
) -> str:
    """Say which files a reading plan covers.

    Parameters
    ----------
    files: Sequence[Path]
        Every file to read.
    scope: Sequence[Path]
        The documents the question is restricted to, if any.
    linked: Sequence[Path]
        Files read because they are linked to the documents in scope.
    why: str
        How the documents were chosen.

    Returns
    -------
    str
        The scope shown in the plan.

    """

    if scope and linked:
        return (
            f"{', '.join(path.name for path in scope)} ({why}), with linked "
            + ", ".join(path.name for path in linked)
        )
    if scope and len(files) == 1:
        return f"{files[0].name} ({why})"
    return f"All {len(files)} indexed files"


def _cited(answer: str, count: int) -> set[int]:
    """Return the passage numbers cited in an answer, from 1 to ``count``.

    Citations may list numbers ([3, 5]) or ranges ([3-5]).

    Parameters
    ----------
    answer: str
        Answer text to inspect.
    count: int
        Maximum numbered passage to include.

    Returns
    -------
    set[int]
        the passage numbers cited in an answer, from 1 to ``count``.

    """

    return set(inspect_citations(answer, count).valid)

def _estimate(
    parts: list[list[int]], texts: list[str]
) -> float:
    """Return the approximate seconds of the notes calls and the answer.

    Reply estimates do not cap model generation.

    Parameters
    ----------
    parts: list[list[int]]
        Parts of the document to process.
    texts: list[str]
        Text passages or fields to inspect.

    Returns
    -------
    float
        the approximate seconds of the notes calls and the answer.

    """

    total = 0.0
    for part in parts:
        prompt = _NOTES_PROMPT_TOKENS + sum(
            estimate_tokens(texts[index]) for index in part
        )
        total += _CALL_SECONDS + prompt / _PROMPT_TOKENS_PER_SECOND
        total += _config.NOTE_REPLY_TOKENS / _REPLY_TOKENS_PER_SECOND
    total += _config.ANSWER_REPLY_TOKENS / _REPLY_TOKENS_PER_SECOND
    return total
