"""Tool ``suggest_reference``: find papers in the project to cite.

"Suggest a reference for: anomalous diffusion is common in living cells"
is about one statement and the project's papers. The tool:

1. Takes the statement from the question (``request_of``): quoted text,
   the text after a colon, or what the router model copies out of the
   question, checked to be the user's own words. A request for the paper
   to cite for a named software, method or dataset ("which paper should
   I cite for BRAPH2?", ``named_subject``, or a name the router model
   reports) becomes the statement that the paper introduces it.
2. Ranks project passages and keeps the papers with the best-ranked
   passages (``candidate_files``). Only a document explicitly identified
   as a draft is excluded; verbatim similarity does not prove identity.
3. Judges each paper with the answering model (``_shared.claims``): its
   passages most related to the statement, a verdict, the passage sentence
   it rests on (checked to be in the passages), and a critical comment.
   The plan is shown first when it is large.
4. Rates direct or partial support using the shared half-star rubric.
   Contextual background papers are shown separately, not as evidence
   directly establishing a claim.

Only the project's files are searched: a paper that is not in the folder
cannot be suggested, and the answer says so when none supports the
statement. Each paper is judged from a few passages, not all of it.

Key Features
------------

- **Passage-based suggestions**

    The model judges passages from each paper. A quotation is shown
    only when confirmed in those passages; a positive verdict may
    remain without a confirmed quotation.

- **Sources before repeats**

    The model is told that a paper repeating a claim with a citation is
    not its source, and to say so.

- **Papers that introduce a name**

    "What should I cite for TrackMate?" asks for the paper that
    introduces TrackMate, not for support of a claim, and is judged
    that way.

- **No false draft identification**

    A paper containing the exact statement can still be verified.

Module Structure
----------------

- ``SuggestReferenceSettings`` and ``parse_settings``

    Settings of ``suggest_reference`` in a project type.

- ``request_of``

    The statement a question asks a reference for, and any name whose
    introducing paper it asks for.

- ``named_subject`` and ``name_statement``

    The software, method or dataset a question asks the paper for, and
    the statement that a paper introduces it.

- ``candidate_files``

    The papers most related to the statement.

- ``chat_answer``

    The answer, with rated suggestions first.

- ``_rating.citation_suitability``

    Deterministic suitability score, with no extra model calls.

- ``run``

    Suggest references for the statement in the question.

Examples
--------
This is an illustrative integration call, not a standalone doctest.
KíLín supplies the required tool context and conversation state.

``context`` is the ``ToolContext`` that KíLín passes to a tool:

>>> from kilin.tools import ToolRequest
>>> from kilin.tools.suggest_reference import (
...     SuggestReferenceSettings, run)
>>> question = "suggest a reference for: cells move by diffusion"
>>> request = ToolRequest(question, question)
>>> result = run(SuggestReferenceSettings(), request, context)

"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
import re
from typing import Final

from kilin.tools import partial_result
from kilin.source_eligibility import document_candidate
from kilin._evidence_provenance import _chunk_evidence
from kilin.chunking import Chunk
from kilin.retrievals.evidence_budget import EvidenceLimits
from kilin.retrievals.requests import RetrievalRequest
from kilin.tools import (
    SourcePolicy,
    SourceScope,
    check_source_ids,
    require_source_services,
    ToolContext,
    ToolRequest,
    ToolResult,
    check_choice,
    check_int,
    reject_unknown,
)
from kilin.tools._shared.claims import (
    VERDICT_BACKGROUND,
    VERDICT_CONTRADICTED,
    VERDICT_FAILED,
    VERDICT_NOT_FOUND,
    VERDICT_NOT_SUPPORTED,
    VERDICT_NO_TEXT,
    VERDICT_PARTLY,
    VERDICT_SUPPORTED,
    VERDICT_UNCLEAR,
    VERDICTS,
    Support,
    claim_passages,
    judge_support,
    quote_line_range,
    verdict_label,
)
from kilin.tools import (
    CONFIRMATION_CHOICES,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_QUICK,
    ConfirmationPolicy,
    ToolPlan,
    confirm_plan,
)
from . import _configuration as _config
from kilin.tools._shared._rating import (
    SuitabilityRating,
    citation_suitability,
    quote_check,
    suitability_stars,
    unconfirmed,
)

__all__ = [
    "SuggestReferenceSettings",
    "candidate_files",
    "chat_answer",
    "name_statement",
    "named_subject",
    "parse_settings",
    "source_policies",
    "request_of",
    "run",
]

# The verdicts that make a paper a suggestion, best first. Background
# papers are suggested as context, apart from the papers to cite.
_SUGGESTED: Final[tuple[str, ...]] = (
    VERDICT_SUPPORTED, VERDICT_PARTLY, VERDICT_BACKGROUND,
)
# The verdicts that make a paper one to cite for the statement.
_CITABLE: Final[tuple[str, ...]] = (VERDICT_SUPPORTED, VERDICT_PARTLY)
# Order of the papers in the answer.
_ORDER: Final[dict[str, int]] = {
    verdict: index
    for index, verdict in enumerate((
        *_SUGGESTED, VERDICT_BACKGROUND, VERDICT_CONTRADICTED,
        VERDICT_NOT_SUPPORTED,
        VERDICT_NOT_FOUND, VERDICT_UNCLEAR, VERDICT_FAILED, VERDICT_NO_TEXT,
    ))
}
# Text in quotation marks: the statement, when the user quotes it.
_QUOTED: Final[re.Pattern[str]] = re.compile(
    r"[\"“«]([^\"”»]+)[\"”»]"
)
# A request for the paper that introduces a named software, method or
# dataset: "which paper should I cite for BRAPH2?", "the reference for
# TrackMate in my paper", "the article that introduced U-Net".
_NAME_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:cite|citation|reference|source)s?\s+(?:for|of)\s+"
    r"|\bcite\s+"
    r"|\b(?:paper|article|publication|work|study)\s+(?:that\s+|which\s+)?"
    r"(?:introduce[sd]?|present(?:s|ed)?|propose[sd]?)\s+)"
    r"(?P<name>[^:\"“”«»?!]+?)"
    r"(?:\s+(?:in|for)\s+(?:my|our|the|a|this)\s+\w+)?\s*[?!.]*\s*$",
    re.IGNORECASE,
)
# Most words of a name ("the BRAPH 2 software").
_NAME_WORDS: Final[int] = 4
# Words a name may contain besides its own: what kind of thing it is.
_NAME_KINDS: Final[frozenset[str]] = frozenset({
    "software", "toolbox", "toolkit", "package", "library", "framework",
    "tool", "method", "model", "algorithm", "dataset", "database",
    "atlas", "pipeline", "platform", "program", "plugin", "plug-in",
    "version", "network", "architecture",
})
# Words that point back at text rather than name something ("cite this").
_NOT_NAMES: Final[frozenset[str]] = frozenset({
    "this", "that", "these", "those", "it", "them", "my", "our", "its",
    "i", "me",
})
# A word, for comparing the statement with texts.
_WORD: Final[re.Pattern[str]] = re.compile(r"[^\W_]+")
# A bracketed number, which the chat would read as a link to evidence.
_BRACKETED: Final[re.Pattern[str]] = re.compile(
    r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]"
)


@dataclass(frozen=True, slots=True)
class SuggestReferenceSettings:
    """Settings of ``suggest_reference`` in a project type.

    Attributes
    ----------
    files: int
        Most papers judged, the most related first (1-20).
    passages: int
        Most passages of each paper read (1-20).
    passage_tokens: int
        Most estimated tokens of those passages (300-16000).
    quick_files: int
        Papers judged by the quick version (1-20).
    confirmation: ConfirmationPolicy
        When to ask before judging: always, when_large, or never.
    discovery_strategy: "hybrid" | "source_first"
        Candidate discovery strategy; hybrid preserves prior behavior.
    discovery_tokens: int
        Maximum estimated tokens in source-first discovery evidence.
    large_batches: int
        With ``when_large``, plans with more papers than this ask first
        (0-1000).

    candidate_roles: tuple[str, ...]
        Eligible roles of independent publications.
        Empty means unrestricted roles.
    evidence_roles: tuple[str, ...]
        Eligible roles of related supporting sources.
        Empty means unrestricted roles.
    related_evidence: tuple[str, ...]
        Relation types permitted for scientific support.
        Empty means no related expansion.

    """

    files: int = _config.DEFAULT_FILES
    passages: int = _config.DEFAULT_PASSAGES
    passage_tokens: int = _config.DEFAULT_PASSAGE_TOKENS
    quick_files: int = _config.DEFAULT_QUICK_FILES
    confirmation: ConfirmationPolicy = _config.DEFAULT_CONFIRMATION
    large_batches: int = _config.DEFAULT_LARGE_BATCHES
    discovery_strategy: str = _config.DEFAULT_DISCOVERY_STRATEGY
    discovery_tokens: int = _config.DEFAULT_DISCOVERY_TOKENS
    candidate_roles: tuple[str, ...] = (
        _config.DEFAULT_CANDIDATE_ROLES
    )
    evidence_roles: tuple[str, ...] = (
        _config.DEFAULT_EVIDENCE_ROLES
    )
    related_evidence: tuple[str, ...] = (
        _config.DEFAULT_RELATED_EVIDENCE
    )


def parse_settings(data: dict, where: str) -> SuggestReferenceSettings:
    """Validate ``suggest_reference`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    SuggestReferenceSettings
        Validated settings.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range.

    """

    reject_unknown(
        where,
        data,
        (
            "files", "passages", "passage_tokens",
            "quick_files", "confirmation", "large_batches",
            "discovery_strategy", "discovery_tokens",
            "candidate_roles",
            "evidence_roles",
            "related_evidence",
        ),
    )
    defaults = SuggestReferenceSettings()
    return SuggestReferenceSettings(
        files=check_int(where, data, "files", defaults.files, 1, 20),
        passages=check_int(where, data, "passages", defaults.passages, 1, 20),
        passage_tokens=check_int(
            where, data, "passage_tokens", defaults.passage_tokens, 300,
            16000,
        ),
        quick_files=check_int(
            where, data, "quick_files", defaults.quick_files, 1, 20
        ),
        confirmation=check_choice(
            where, data, "confirmation", defaults.confirmation,
            CONFIRMATION_CHOICES,
        ),
        large_batches=check_int(
            where, data, "large_batches", defaults.large_batches, 0, 1000
        ),
        discovery_strategy=check_choice(
            where, data, "discovery_strategy",
            defaults.discovery_strategy, ("hybrid", "source_first"),
        ),
        discovery_tokens=check_int(
            where, data, "discovery_tokens",
            defaults.discovery_tokens, 300, 16000,
        ),
        candidate_roles=check_source_ids(
            where, data, "candidate_roles", defaults.candidate_roles
        ),
        evidence_roles=check_source_ids(
            where, data, "evidence_roles", defaults.evidence_roles
        ),
        related_evidence=check_source_ids(
            where, data, "related_evidence", defaults.related_evidence
        ),
    )


def source_policies(
    settings: SuggestReferenceSettings,
) -> tuple[SourcePolicy, ...]:
    """Declare the effective source policies of this tool.

    Parameters
    ----------
    settings: SuggestReferenceSettings
        Validated tool settings, including project overrides.

    Returns
    -------
    tuple[SourcePolicy, ...]
        Policies requiring validation against the accepted vocabulary.

    """
    return (SourcePolicy(
        target_roles=settings.candidate_roles or None,
        evidence_roles=settings.evidence_roles or None,
        related_evidence=settings.related_evidence,
    ),)


def request_of(
    question: str, ask_router: Callable[[str, str, int], str] | None
) -> tuple[str, str]:
    """Return the statement a question asks a reference for, and any name.

    Parameters
    ----------
    question: str
        The question as typed.
    ask_router: Callable[[str, str, int], str] | None
        The router model (``ToolContext.ask_router``), asked only when the
        question names nothing (``named_subject``) and the statement is
        neither quoted nor after a colon.

    Returns
    -------
    tuple[str, str]
        The statement, and the name whose introducing paper the question
        asks for, or ``""``. The statement is, in order:

        - for a name the question asks the paper for ("cite for BRAPH2"),
          that a paper introduces it (``name_statement``);
        - the longest quoted text, or the text after the first colon,
          when it has at least ``MIN_WORDS`` words;
        - for a name the router model reports ("NAME: braph toolbox"),
          that a paper introduces it, when the name is in the question
          and looks like one (``_router_name``);
        - what the router copies out of the question, when most of its
          words are the question's;
        - otherwise the whole question.

    """

    name = named_subject(question)
    if name is not None:
        return name_statement(name), name

    quoted = max(
        (match.group(1).strip() for match in _QUOTED.finditer(question)),
        key=len,
        default="",
    )
    if len(quoted.split()) >= _config.MIN_WORDS:
        return quoted, ""
    _, colon, after = question.partition(":")
    if colon and len(after.split()) >= _config.MIN_WORDS:
        return after.strip(), ""

    copied = ""
    if ask_router is not None:
        system = "You copy text exactly, without comment."
        prompt = (
            "A user asks for a reference:\n\n"
            f"{question}\n\n"
            "If the user asks for the paper to cite for a named software, "
            "toolbox, method, model or dataset (the paper that introduced "
            "it), answer NAME: and the name exactly as written. Otherwise "
            "copy the statement that needs a reference exactly as written, "
            'without the request around it ("suggest a reference for", '
            '"which paper supports"). A topic or a claim is a statement, '
            "not a name. If there is neither, answer NONE."
        )
        try:
            copied = ask_router(system, prompt, _config.ROUTER_TOKENS)
        except Exception:  # The whole question is used instead.
            copied = ""
        copied = copied.strip().strip("\"“”'").strip()
    if copied[:5].upper() == "NAME:":
        name = _router_name(copied[5:], question)
        if name:
            return name_statement(name), name
        copied = ""
    words = _words(copied)
    asked = set(_words(question))
    if (
        len(words) >= _config.MIN_WORDS
        and copied.upper() != "NONE"
        and sum(word in asked for word in words) / len(words)
        >= _config.ROUTER_WORD_SHARE
    ):
        return copied, ""
    return question.strip(), ""


def _router_name(reply: str, question: str) -> str:
    """Return the name the router reported, when it can be trusted.

    Parameters
    ----------
    reply: str
        The router's reply after "NAME:".
    question: str
        The question as typed.

    Returns
    -------
    str
        The name without quotes, an article or end punctuation, when it
        has at most four words, is in the question (ignoring case, spaces
        and punctuation), and looks like a name: a word with a capital
        letter, a digit or a hyphen ("braph2", "scikit-learn"), or a word
        for a kind of thing in the name or the question ("braph" in "the
        braph toolbox"). Otherwise ``""``, so a topic the router took for
        a name ("anomalous diffusion") stays a statement.

    """

    name = reply.strip(" \t\n\"“”'`‘’.,;?!")
    name = re.sub(r"^(?:the|a|an)\s+", "", name, flags=re.IGNORECASE)
    words = name.split()
    if not 1 <= len(words) <= _NAME_WORDS:
        return ""
    if any(word.casefold() in _NOT_NAMES for word in words):
        return ""
    # "BRAPH 2" is in "cite braph2": spaces and punctuation are ignored.
    if "".join(_words(name)) not in "".join(_words(question)):
        return ""
    if not any(
        _looks_named(word) or "-" in word for word in words
    ) and not _NAME_KINDS.intersection(_words(question)):
        return ""
    return name


def named_subject(question: str) -> str | None:
    """Return the name a question asks the paper to cite for.

    Parameters
    ----------
    question: str
        The question as typed.

    Returns
    -------
    str | None
        The software, method or dataset whose paper the question asks for
        ("BRAPH2" in "which paper should I cite for BRAPH2?", "BRAPH 2
        software" in "the reference for the BRAPH 2 software"), or
        ``None`` when the question asks a reference for a statement.

    Notes
    -----
    A name has at most four words and looks like one: each word has a
    capital letter or a digit ("BRAPH2", "TrackMate", "U-Net"), or says
    what kind of thing it is ("software", "dataset"). "What should I cite
    for anomalous diffusion?" is a topic, not a name, and "cite this"
    points back at text, so both stay statements. A lower-case name
    ("scikit-learn") is not recognized and is handled as a statement.

    """

    match = _NAME_REQUEST.search(question.strip())
    if match is None:
        return None
    name = match["name"].strip().strip("'`‘’").strip()
    name = re.sub(r"^(?:the|a|an)\s+", "", name, flags=re.IGNORECASE)
    words = name.split()
    if not 1 <= len(words) <= _NAME_WORDS:
        return None
    if any(word.casefold() in _NOT_NAMES for word in words):
        return None
    named = [_looks_named(word) for word in words]
    if not any(named) or not all(
        is_name or word.casefold() in _NAME_KINDS
        for word, is_name in zip(words, named)
    ):
        return None
    return name


def name_statement(name: str) -> str:
    """Return the statement that a paper introduces a name.

    Parameters
    ----------
    name: str
        A software, method or dataset ("BRAPH2").

    Returns
    -------
    str
        "BRAPH2 (BRAPH 2) was introduced (first presented) in this work.":
        with the other spelling of a name that joins or separates its
        version number, so that passages written either way are found.

    """

    joined = re.sub(r"(?<=[A-Za-z]) (?=\d)", "", name)
    spaced = re.sub(r"(?<=[A-Za-z])(?=\d)", " ", name)
    other = joined if joined != name else spaced
    shown = f"{name} ({other})" if other != name else name
    return f"{shown} was introduced (first presented) in this work."


def _looks_named(word: str) -> bool:
    """Whether a word looks like part of a name.

    Parameters
    ----------
    word: str
        One word of a question.

    Returns
    -------
    bool
        True when it has a capital letter or a digit.

    """

    return any(
        character.isupper() or character.isdigit() for character in word
    )


def candidate_files(
    statement: str,
    by_file: dict[Path, list[Chunk]],
    rank: Callable[[str], list],
    count: int,
    excluded: Sequence[Path] = (),
) -> tuple[list[Path], list[Path]]:
    """Return the papers most related to a statement.

    Parameters
    ----------
    statement: str
        The statement.
    by_file: dict[pathlib.Path, list[Chunk]]
        Every file's passages, in order.
    rank: Callable[[str], list]
        KíLín's ranking of every passage for a text; results have a
        ``chunk``.
    count: int
        Most papers.
    excluded: Sequence[pathlib.Path], optional
        Explicitly identified draft paths to leave out. A verbatim
        sentence match is not a reliable draft-identity check.

    Returns
    -------
    tuple[list[pathlib.Path], list[pathlib.Path]]
        Ranked papers and explicitly excluded document paths.

    """

    holding = [path for path in excluded if path in by_file]
    picked: list[Path] = []
    for result in rank(statement):
        path = result.chunk.path
        if (document_candidate(path) and path in by_file
                and path not in holding and path not in picked):
            picked.append(path)
            if len(picked) == count:
                break
    return picked, holding


def chat_answer(
    statement: str, supports: Sequence[Support], note: str = "",
    name: str = "",
) -> tuple[str, tuple[Chunk, ...]]:
    """Return the answer and the quoted passages it cites.

    Parameters
    ----------
    statement: str
        The statement.
    supports: Sequence[Support]
        Each paper's judgement, in any order.
    note: str, optional
        Why some papers were not judged. Defaults to ``""``.
    name: str, optional
        The name whose introducing paper the question asks for, shown
        instead of the statement. Defaults to ``""``.

    Returns
    -------
    tuple[str, tuple[Chunk, ...]]
        Markdown for the chat, and the passages its "[n]" cite, in order.

    """

    ratings = {
        support.cited: citation_suitability(support)
        for support in supports
    }
    ordered = sorted(
        supports,
        key=lambda s: (
            _ORDER.get(s.verdict, 99),
            -(ratings[s.cited].score if ratings[s.cited] else 0),
        ),
    )
    # Support without a found quotation rests on the model alone: it is
    # listed after the confirmed papers, as to check, and not counted.
    # Background papers are listed once, as context, not as papers to cite.
    confirmed = [
        s for s in ordered if s.verdict in _CITABLE and not unconfirmed(s)
    ]
    to_check = [s for s in ordered if unconfirmed(s)]
    suggested = confirmed + to_check
    background = [s for s in ordered if s.verdict == VERDICT_BACKGROUND]
    others = [
        s for s in ordered
        if s.verdict not in _SUGGESTED and s.verdict != VERDICT_BACKGROUND
    ]
    lines = [
        f"**Looking for:** the paper that introduces {_escape(name)}"
        if name else f"**Statement:** “{_escape(statement)}”",
        "",
    ]
    evidence: list[Chunk] = []

    if suggested:
        lines.append(_suggestion_heading(
            len(confirmed), len(to_check), len(ordered)
        ))
        for index, support in enumerate(suggested, start=1):
            if to_check and support is to_check[0]:
                why = (
                    "judged to support it, but no quote from the paper's "
                    "passages confirms it, so the verdict rests on the "
                    "model alone and is not rated."
                )
                lines += [
                    "", f"**To check:** {why}" if confirmed
                    else f"*{why.capitalize()}*",
                ]
            label = verdict_label(support.verdict).capitalize()
            lines += ["", *_paper_lines(
                f"{index}. **{label}** · ", support, ratings[support.cited],
                evidence, "   ",
            )]
    else:
        lines.append(
            "No direct or partial support was established among the "
            f"{len(ordered)} papers checked. This does not establish "
            "that none supports the statement. Only the project's files "
            "are searched: add the paper you have in mind to the folder "
            "to check it."
        )

    if background:
        lines += [
            "", "**Contextual or methodological references, not direct "
            "claim support:**",
        ]
        for support in background:
            lines += ["", *_paper_lines(
                "- ", support, ratings[support.cited], evidence, "  ",
            )]
    if suggested or background:
        lines += [
            "",
            "*Stars and scores in parentheses (out of 100) indicate "
            "heuristic citation suitability, based on the support "
            "verdict, confirmed evidence, and textual overlap; "
            "they are not probabilities or paper-quality ratings.*",
        ]
    inconclusive = sum(
        s.verdict in (VERDICT_UNCLEAR, VERDICT_FAILED, VERDICT_NO_TEXT,
                      VERDICT_NOT_FOUND)
        for s in ordered
    )
    if inconclusive:
        label = "assessment was" if inconclusive == 1 else "assessments were"
        lines += [
            "", f"*{inconclusive} {label} inconclusive "
            "(unclear, failed, no text, or no matching passage).*",
        ]
    if others:
        listed = ", ".join(
            f"`{s.cited.as_posix()}` ({verdict_label(s.verdict)})"
            for s in others
        )
        lines += ["", f"Also checked: {listed}."]
    if note:
        lines += ["", f"*{note}*"]
    return "\n".join(lines), tuple(evidence)


def _paper_lines(
    head: str,
    support: Support,
    rating: SuitabilityRating | None,
    evidence: list[Chunk],
    indent: str,
) -> list[str]:
    """Return one paper of the answer: its line, quote and comment.

    Parameters
    ----------
    head: str
        Start of the first line: the list marker, and the verdict.
    support: Support
        The paper's judgement.
    rating: SuitabilityRating | None
        Its suitability rating; None when unrated.
    evidence: list[Chunk]
        Passages cited so far; a confirmed quote's passage is appended.
    indent: str
        Indentation of the lines under the first, inside the list item.

    Returns
    -------
    list[str]
        The file, quote check and stars, then the quote with its
        evidence number, then the comment.

    """

    check = quote_check(support)
    lines = [
        f"{head}`{support.cited.as_posix()}` · "
        + (f"{check} · " if check else "") + suitability_stars(rating)
    ]
    if support.quote and support.quote_chunk is not None:
        evidence.append(support.quote_chunk)
        label = "It says"
        if support.quote_chunk.path != support.cited:
            label = f"Related source `{support.quote_chunk.path.as_posix()}`"
        lines.append(
            f"{indent}*{label}:* “{_escape(support.quote)}” "
            f"[{len(evidence)}]"
        )
    if support.comment:
        lines.append(f"{indent}{_escape(support.comment)}")
    return lines


def _suggestion_heading(confirmed: int, to_check: int, checked: int) -> str:
    """Return the heading of the papers that could be cited.

    Parameters
    ----------
    confirmed: int
        Papers whose support a found quotation confirms.
    to_check: int
        Papers judged to support the statement without a found quotation.
    checked: int
        All papers checked.

    Returns
    -------
    str
        Bold Markdown counting the two groups separately.

    """

    pronoun = "it" if to_check == 1 else "them"
    if not to_check:
        return (
            f"**{confirmed} of the {checked} papers checked could be cited "
            "for it:**"
        )
    if not confirmed:
        return (
            "**No paper checked is confirmed by a quotation, but "
            f"{to_check} of the {checked} may support it, if you check "
            f"{pronoun}:**"
        )
    return (
        f"**{confirmed} of the {checked} papers checked could be cited "
        f"for it, and {to_check} more may be, if you check {pronoun}:**"
    )


def run(
    settings: SuggestReferenceSettings,
    request: ToolRequest,
    context: ToolContext,
) -> ToolResult:
    """Suggest papers of the project to cite for a statement.

    Parameters
    ----------
    settings: SuggestReferenceSettings
        The intent's settings.
    request: ToolRequest
        The question.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        The answer, the quoted passages as evidence, and a summary of the
        verdicts.

    """

    summary: dict[str, object] = {"name": "suggest_reference"}
    (policy,) = source_policies(settings)
    candidates = require_source_services(context, replace(
        policy, related_evidence=(), evidence_roles=None,
    ))
    by_file: dict[Path, list[Chunk]] = defaultdict(list)
    for chunk in candidates.chunks:
        if chunk.path in candidates.view.candidates:
            by_file[chunk.path].append(chunk)
    if not by_file:
        context.done("No paper to check", evidence_count=0)
        return ToolResult(
            "The project has no eligible indexed paper to check.",
            (), summary,
        )
    # "Which paper should I cite for BRAPH2?" asks for the paper that
    # introduces BRAPH2, judged as a statement that it does.
    statement, name = request_of(
        request.question, getattr(context, "ask_router", None)
    )
    if name:
        summary["name"] = name
    summary["statement"] = statement
    if len(_words(statement)) < _config.MIN_WORDS:
        context.done("No statement", evidence_count=0)
        return ToolResult(
            "Which sentence needs a reference? Write it after a colon, "
            "for example: suggest a reference for: anomalous diffusion is "
            "common in living cells.",
            (), summary,
        )

    # The statement is ranked once, for the papers and for each paper's
    # passages.
    rank = cache(candidates.rank)

    context.progress("Finding the papers most related to the statement")
    if settings.discovery_strategy == "source_first":
        discovery = candidates.retrieve(RetrievalRequest(
            query=statement,
            strategy="source_first",
            limits=EvidenceLimits(
                max_sources=settings.files,
                passages_per_source=1,
                max_passages=settings.files,
                max_tokens=settings.discovery_tokens,
            ),
            card_kinds=("scientific_paper",),
            include_bibliographies=False,
            view=candidates.view,
        ))
        files = [
            path for path in discovery.sources if path in by_file
        ][:settings.files]
        holding: list[Path] = []
        summary["discovery_coverage"] = discovery.coverage
        # Verification ranks the supporting view using the same query cache.
        summary["discovery_passages"] = len(discovery.passages)
    else:
        files, holding = candidate_files(
            statement, by_file, rank, settings.files
        )
    summary["discovery_strategy"] = settings.discovery_strategy
    summary["left_out"] = [path.as_posix() for path in holding]
    if not files:
        context.done("No paper to check", evidence_count=0)
        return ToolResult(
            "The project has no other paper to check the statement against.",
            (), summary,
        )

    quick = min(len(files), settings.quick_files)
    plan = ToolPlan(
        tool="suggest_reference",
        summary=(
            f"Check whether the {len(files)} papers most related to the "
            "statement support it, one model call each."
        ),
        scope=f"{settings.passages} passages of each paper.",
        items=len(files),
        batches=len(files),
        batches_to_run=len(files),
        estimated_seconds=len(files) * _paper_seconds(settings),
        quick_items=quick,
        quick_seconds=quick * _paper_seconds(settings),
        quick_label=f"The {quick} most related papers",
    )
    choice, _asked = confirm_plan(
        plan, settings.confirmation, settings.large_batches, context
    )
    if choice == PLAN_CHOICE_CANCEL:
        context.done("Cancelled", evidence_count=0)
        listed = ", ".join(f"`{path.as_posix()}`" for path in files)
        return ToolResult(
            f"Not checked (cancelled). The papers most related to the "
            f"statement are {listed}.",
            (), summary,
        )

    to_check = files[:quick] if choice == PLAN_CHOICE_QUICK else files
    support_sources = require_source_services(
        context, policy, SourceScope("restricted", tuple(to_check)),
    )
    supporting = {
        group.anchor: [chunk for chunk in support_sources.chunks
                       if chunk.path in group.evidence]
        for group in support_sources.view.groups
    }
    support_rank = cache(support_sources.rank)
    supports: list[Support] = []
    for index, path in enumerate(to_check, start=1):
        context.progress(f"Checking paper {index} of {len(to_check)}")
        passages = claim_passages(
            (statement,), supporting[path], support_rank, settings.passages,
            settings.passage_tokens,
        )
        support = judge_support(
            statement, path, passages, context.ask_model,
        )
        supports.append(support)
        rating = citation_suitability(support)
        context.trace.emit(
            "tool.suggest_reference.paper",
            component="tool",
            data={
                "paper": path.as_posix(),
                "verdict": support.verdict,
                "quote_found": support.quote_chunk is not None,
                "evidence_status": support.evidence_status,
                "unconfirmed": unconfirmed(support),
                "quote_passage_id": (
                    support.quote_chunk.identifier
                    if support.quote_chunk is not None else None
                ),
                "quote_lines": quote_line_range(
                    support.quote, support.quote_chunk,
                ),
                "suitability_stars": rating.stars if rating else None,
                "suitability_score": rating.score if rating else None,
            },
            turn_id=context.trace_turn_id,
        )

    support_sources.validate()
    notes = []
    if len(to_check) < len(files):
        notes.append(
            f"Only the {len(to_check)} most related of {len(files)} papers "
            "were checked (the quick version)."
        )
    if holding:
        left_out = ", ".join(f"`{path.as_posix()}`" for path in holding)
        notes.append(
            f"Explicitly excluded draft document(s): {left_out}."
        )
    failures = [
        {"item": support.cited.as_posix(), "message": support.comment,
         "reason": "model_result"}
        for support in supports if support.verdict == VERDICT_FAILED
    ]
    answer, quoted = chat_answer(statement, supports, " ".join(notes), name)
    verdicts = Counter(support.verdict for support in supports)
    summary.update(
        {
            "papers_checked": len(supports),
            "background": verdicts[VERDICT_BACKGROUND],
            "inconclusive": sum(verdicts[v] for v in (
                VERDICT_UNCLEAR, VERDICT_FAILED, VERDICT_NO_TEXT,
                VERDICT_NOT_FOUND,
            )),
            "evidence_statuses": dict(Counter(
                support.evidence_status for support in supports
            )),
            # Support without a found quotation is counted apart.
            # Papers to cite: background ones are counted apart.
            "suggested": sum(
                support.verdict in _CITABLE and not unconfirmed(support)
                for support in supports
            ),
            "unconfirmed": sum(map(unconfirmed, supports)),
            "verdicts": {v: verdicts[v] for v in VERDICTS if verdicts[v]},
            "suitability": {
                support.cited.as_posix(): {
                    "stars": rating.stars,
                    "score": rating.score,
                }
                for support in supports
                if (rating := citation_suitability(support)) is not None
            },
        }
    )
    context.done(
        f"Checked {len(supports)} papers", evidence_count=len(quoted)
    )
    evidence = tuple(
        _chunk_evidence(chunk, number)
        for number, chunk in enumerate(quoted, start=1)
    )
    return partial_result(
        ToolResult(answer, evidence, summary), failures,
        completed=len(supports) > len(failures),
    )


def _paper_seconds(settings: SuggestReferenceSettings) -> float:
    """Return the estimated time of judging one paper, in seconds.

    Parameters
    ----------
    settings: SuggestReferenceSettings
        For the passage and answer budgets.

    Returns
    -------
    float
        A planning estimate, not a limit.

    """

    prompt = _config.PROMPT_OVERHEAD_TOKENS + settings.passage_tokens
    # Expected output is a planning estimate, never a generation cap.
    reply = _config.JUDGE_REPLY_TOKENS * _config.REPLY_SHARE
    return (
        _config.CALL_SECONDS
        + prompt / _config.PROMPT_TOKENS_PER_SECOND
        + reply / _config.REPLY_TOKENS_PER_SECOND
    )


def _words(text: str) -> list[str]:
    """Return a text's words, case-folded.

    Parameters
    ----------
    text: str
        Any text.

    Returns
    -------
    list[str]
        Its letters-and-digits words, in order.

    """

    return [word.casefold() for word in _WORD.findall(text)]


def _escape(text: str) -> str:
    """Return text without bracketed numbers the chat would link.

    Parameters
    ----------
    text: str
        A quote or comment.

    Returns
    -------
    str
        The text with "[12]" written "(12)".

    """

    return _BRACKETED.sub(r"(\1)", text)
