"""Summarize one paper, chosen first, from its own passages.

"Give me a short summary of the Smith paper" or "summarize another paper"
is about one paper. A plain search mixes passages from several papers and
cannot tell which one "another paper" means, so this tool first settles the
paper with ``choose_document``: a paper the question names, the paper the
earlier turns discussed, or, when that is unclear, the user's choice. A
request for another paper, in any wording, leaves out the papers already
discussed; the router model judges the wording.

The answer is written from that paper only: its opening passages (title,
abstract, introduction) and its passages most relevant to the question, in
reading order, within ``max_tokens`` estimated tokens. The answer streams,
and citations to passages that do not exist are counted in the summary.
Where nobody can be asked (notebooks, scripts), or the user cancels, no
paper is guessed: the answer names the best matches and asks for a file.

Passages that do not fit the token budget are left out, so a long paper is
summarized from part of its text. A passage exceeding the remaining
aggregate budget is omitted.

Key Features
------------

- **One paper, settled first**

    ``choose_document`` names, infers, or asks for the paper.

- **Opening and relevant passages**

    The opening passages and the best-ranked passages of the paper, in
    reading order, within a token budget.

Module Structure
----------------

- ``OverviewSettings``

    Settings of ``paper_overview`` in a project type.

- ``parse_settings``

    Validate ``paper_overview`` settings from a project type.

- ``overview_prompt``

    Prompts that summarize one paper from its passages.

- ``run``

    Summarize the paper the question means, asking when unclear.

Examples
--------
This is an illustrative integration call, not a standalone doctest.
KíLín supplies the required tool context and conversation state.

``context`` is the ``ToolContext`` that KíLín passes to a tool:

>>> from kilin.tools import ToolRequest
>>> from kilin.tools.paper_overview import OverviewSettings, run
>>> question = "give me a short summary of smith2020.pdf"
>>> request = ToolRequest(question, question)
>>> result = run(OverviewSettings(), request, context)

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from kilin._evidence_provenance import _chunk_evidence, _located_text
from kilin.chunking import Chunk
from kilin.languages import MESSAGES
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools._shared.citations import inspect_citations
from kilin.tools._shared.group_reading import (
    choose_group, reading_policy,
)
from kilin.tools import (
    SourcePolicy, check_source_ids,
)
from . import _configuration as _config
from kilin.tools import (
    ToolContext,
    ToolRequest,
    ToolResult,
    check_int,
    reject_unknown,
)

__all__ = [
    "source_policies",
    "OverviewSettings",
    "overview_prompt",
    "parse_settings",
    "run",
]

_TEXTS: Final = MESSAGES.incomplete_answers

# Opening passages offered first (title, abstract, introduction); like
# the ranked ones, they are left out when they do not fit the budget.
_OPENING_PASSAGES: Final[int] = _config.OPENING_PASSAGES


@dataclass(frozen=True, slots=True)
class OverviewSettings:
    """Settings of ``paper_overview`` in a project type.

    Attributes
    ----------
    max_tokens: int
        Most estimated tokens of the paper given to the model (1000-20000).

    target_roles: tuple[str, ...]
        Eligible anchor roles; empty means unrestricted.
    evidence_roles: tuple[str, ...]
        Eligible related evidence roles; empty means unrestricted.
    related_evidence: tuple[str, ...]
        Accepted relation identifiers to expand; empty reads only the anchor.

    """

    max_tokens: int = _config.DEFAULT_MAX_TOKENS
    target_roles: tuple[str, ...] = _config.DEFAULT_TARGET_ROLES
    evidence_roles: tuple[str, ...] = _config.DEFAULT_EVIDENCE_ROLES
    related_evidence: tuple[str, ...] = _config.DEFAULT_RELATED_EVIDENCE


def parse_settings(data: dict, where: str) -> OverviewSettings:
    """Validate ``paper_overview`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    OverviewSettings
        Validated settings.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range.

    """

    reject_unknown(where, data, (
        "max_tokens", "target_roles", "evidence_roles", "related_evidence",
    ))

    defaults = OverviewSettings()
    return OverviewSettings(
        max_tokens=check_int(
            where, data, "max_tokens", defaults.max_tokens, 1000, 20000
        ),
        target_roles=check_source_ids(
            where, data, "target_roles", defaults.target_roles
        ),
        evidence_roles=check_source_ids(
            where, data, "evidence_roles", defaults.evidence_roles
        ),
        related_evidence=check_source_ids(
            where, data, "related_evidence", defaults.related_evidence
        ),
    )


def source_policies(settings: OverviewSettings) -> tuple[SourcePolicy, ...]:
    """Declare the reading policy for accepted vocabulary validation.

    Parameters
    ----------
    settings: OverviewSettings
        Validated settings for this tool.

    """
    return (reading_policy(settings.target_roles, settings.evidence_roles,
                           settings.related_evidence),)


def overview_prompt(
    question: str,
    name: str,
    passages: Sequence[tuple[int, Chunk]],
    guidance: str | None,
) -> tuple[str, str]:
    """Return the prompts that summarize one paper from its passages.

    Parameters
    ----------
    question: str
        The user's question.
    name: str
        The paper's file name.
    passages: Sequence[tuple[int, Chunk]]
        Citation numbers and passages, in reading order.
    guidance: str | None
        Answer guidance, such as a length target.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt.

    """

    system = (
        "You summarize a chosen document for KíLín from its passages and "
        "explicitly permitted related evidence. Distinguish the physical "
        "sources; never attribute a related passage to the anchor. "
        "Use only the passages, cite them like [3], and never add "
        "results they do not state."
    )
    listed = "\n\n".join(
        f"Source: {chunk.path.as_posix()}\n"
        f"[{number}] {_located_text(chunk).strip()}"
        for number, chunk in passages
    )
    user = f"""Passages for {name}, in physical source order:

{listed}

Answer the question below about this paper. If it asks for a length or
format (for example "in two sentences"), follow it exactly; otherwise keep
it short: a few sentences on what the paper does, how, and what it finds.\
{f" {guidance}" if guidance else ""}

Question: {question}"""
    return system, user


def run(
    settings: OverviewSettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """Summarize the paper the question means, asking when unclear.

    Parameters
    ----------
    settings: OverviewSettings
        The intent's settings.
    request: ToolRequest
        The question, with the earlier turns it points back to.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        The streamed answer, the passages it was written from as evidence,
        and a summary of the choice.

    """

    context.progress("Finding the paper")
    chosen = choose_group(
        request, context, source_policies(settings)[0],
        question="Which paper should I summarize?",
        example="give me a short summary of smith2020.pdf",
        prefer=(".pdf",),
        paper_only=True,
    )
    summary: dict[str, object] = {"name": "paper_overview"}
    if isinstance(chosen, str):
        context.done("No paper chosen", evidence_count=0)
        return ToolResult(chosen, (), summary)
    path, reason, guessed = chosen.anchor, chosen.reason, chosen.guessed
    summary.update(
        {"paper": path.as_posix(), "reason": reason, "guessed": guessed}
    )

    # Anchor openings first, then rank within the chosen physical members.
    paper = chosen.chunks
    order = {chunk.identifier: index for index, chunk in enumerate(paper)}
    ranked = [
        order[result.chunk.identifier]
        for result in (chosen.services.rank(request.question) if paper
                       else ())
        if result.chunk.identifier in order
    ]
    picked: list[int] = []
    used = 0
    opening = [i for i, chunk in enumerate(paper) if chunk.path == path]
    for index in opening[:_OPENING_PASSAGES] + ranked + list(
        range(len(paper))
    ):
        if index >= len(paper) or index in picked:
            continue
        size = estimate_tokens(paper[index].text)
        if used + size > settings.max_tokens:
            continue
        picked.append(index)
        used += size
    chunks = [paper[index] for index in sorted(picked)]
    summary["member_coverage"] = chosen.coverage(picked)
    summary["reading_complete"] = all(
        row["complete"] for row in summary["member_coverage"]
    )
    notice = chosen.notice(picked)
    if not chunks:
        context.done("No fitting indexed passages", evidence_count=0)
        return ToolResult(_TEXTS.NO_FITTING_PASSAGES + " " + notice,
                          (), summary)
    chosen.validate()
    context.done(
        f"Read {len(chunks)} passages for {path.name}",
        evidence_count=len(chunks),
    )

    system, prompt = overview_prompt(
        request.question,
        path.name,
        list(enumerate(chunks, start=1)),
        request.guidance,
    )
    if notice:
        prompt += "\n\n" + notice
    answer = context.write(context.instruct(
        system, source_count=len({chunk.path for chunk in chunks}),
        incomplete_coverage=True,
    ), prompt, None)
    chosen.validate()
    if notice:
        answer += "\n\n*" + notice + "*"
    citation_report = inspect_citations(answer, len(chunks))
    summary["invalid_citations"] = list(citation_report.invalid_numbers)
    if citation_report.invalid_groups:
        summary["invalid_citation_groups"] = list(
            citation_report.invalid_groups
        )
    if guessed:
        answer += f"\n\n*{_TEXTS.GUESSED.format(name=path.name)}*"
    evidence = tuple(
        _chunk_evidence(chunk, number)
        for number, chunk in enumerate(chunks, start=1)
    )
    return ToolResult(answer, evidence, summary, streamed=True)
