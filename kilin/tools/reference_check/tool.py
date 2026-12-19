"""Tool ``reference_check``: check one paper's references and citations.

"Check the references of the Smith paper" is about one paper (the citing
paper) and the other files of the project (the cited works). The tool:

1. Chooses the citing paper with ``choose_document``: a paper the question
   names, the paper the earlier turns discussed, or the user's choice.
2. Reads its reference list (``numbered_reference_entries``; for a PDF, in
   column order) and numbers each entry as printed. A paper with several
   lists (a main and a supplementary one, ``reference_lists``) has one
   checked: the list the question names, otherwise the user's choice. The
   list ends at the next heading, a table or figure caption, or numbering
   that starts again; a number inside an entry ("…919–\\n927.") starts no
   entry.
3. Matches every entry to the project's other files (``_matching``): by
   DOI, title and first author, or first page. Entries without a file are
   reported as missing, so the user knows which cited works to add.
4. Finds the in-text citations (``_citations``), numbered or, for a list
   that prints no numbers, author-year, and the sentence each appears in,
   and reports references never cited, citations of numbers beyond the
   list (usually a sign the list was split wrongly), and author-year
   citations not in the list or matching several references.
5. Checks each *claim* (a citing sentence and one cited work that is in
   the project) with the answering model (``_shared.claims``): the cited
   file's most related passages, a verdict, the passage sentence it rests
   on (checked to be in the passages), a heuristic suitability rating,
   and a critical comment. A sentence citing several references is first
   given a model-proposed retrieval hint (``focus_claims``), but the
   original sentence is the only authoritative claim; a claim not
   supported by the passages read is read again
   with more passages before deciding. The plan is shown first, and the
   user can run all claims, a few, or none.
6. Saves the full report, with every reference, the sentences citing it
   and their verdicts, context, and ratings to the project report, and
   answers in the chat with the counts, the references, the problems, and
   the claims that are not fully supported, citing the quoted passages.

Steps 1-4 call no language model (only choosing "that paper" may ask the
router to confirm it): they are rules, reproducible and with a stated
reason for every decision. Step 5 uses the answering model, whose verdicts
can be wrong; its quotes are checked, and a reference is called
contradicted only with a confirmed quote.

Limits: author-year citations are read from common forms ("(Smith et al.,
2020; Lee 2019a)", "Smith and Lee (2020)"), and only cite references they
match by first author and year; superscript citations are recognised only
in PDFs (the font sizes and positions confirm them); an unusual layout can
still split or join reference entries; a claim is judged from a few
passages of the cited work, not all of it.

Key Features
------------

- **Rules before the model**

    References, files and citations are found without a language model.

- **Missing works first**

    The chat lists the cited works the project does not contain.

- **Checked claims**

    Each claim gets a verdict, a quote found in the cited work, a
    suitability rating where justified, and a comment.

- **Full report saved**

    Every reference with its file, citing sentences, verdicts,
    ratings and the context used by the model.

Module Structure
----------------

- ``ReferenceCheckSettings``

    Settings of ``reference_check`` in a project type.

- ``parse_settings``

    Validate ``reference_check`` settings from a project type.

- ``ReferenceReport``, ``check_references`` and ``report_claims``

    Check one paper's references against the project's files, and list
    the claims that can be checked.

- ``report_markdown`` and ``chat_answer``

    Write the full report and the chat answer.

- ``run``

    Check the references of the paper the question means.

Examples
--------
This is an illustrative integration call, not a standalone doctest.
KíLín supplies the required tool context and conversation state.

``context`` is the ``ToolContext`` that KíLín passes to a tool:

>>> from kilin.tools import ToolRequest
>>> from kilin.tools.reference_check import ReferenceCheckSettings, run
>>> question = "check the references of smith2020.pdf"
>>> request = ToolRequest(question, question)
>>> result = run(ReferenceCheckSettings(), request, context)

"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache, partial
from pathlib import Path
import re
from typing import Final

from kilin.tools._shared.model_results import (
    incomplete_notice,
    partial_result,
)
from kilin.source_eligibility import is_bibliography
from kilin._evidence_provenance import _chunk_evidence
from kilin.chunking import Chunk
from kilin.sources.sources import SourceFile
from kilin.tools import (
    SourcePolicy,
    SourceScope,
    check_source_ids,
    require_source_services,
    ToolContext,
    ToolRequest,
    ToolResult,
    check_bool,
    check_choice,
    check_int,
    reject_unknown,
)
from kilin.tools._shared.choose_document import choose_document
from kilin.tools._shared.search_sources import discover_documents
from kilin.tools._shared._rating import (
    citation_suitability,
    quote_check,
    suitability_stars,
    unconfirmed,
)
from kilin.tools import save_output_file
from kilin.tools import (
    CONFIRMATION_CHOICES,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_QUICK,
    CONFIRMATION_ALWAYS,
    ConfirmationPolicy,
    ToolPlan,
    ask_choice,
    confirm_plan,
)
from kilin.tools._shared.references import (
    ReferenceEntry,
    ReferenceList,
    reference_lists,
)
from kilin.tools._shared.sentences import Sentence, split_sentences
from . import _configuration as _config
from ._resolution import (
    LookupPermission,
    ReferenceLink,
    offline_link,
    linkable_entry,
    resolve_links,
)
from ._citations import (
    STYLE_AUTHOR_YEAR,
    STYLE_BRACKETS,
    STYLE_NONE,
    STYLE_PARENTHESES,
    STYLE_WRITTEN,
    Citation,
    CitationScan,
    find_citations,
    superscript_runs,
)
from ._latex import latex_references
from ._matching import (
    MATCH_FOUND,
    MATCH_MISSING,
    MATCH_PROBABLE,
    MATCH_UNREADABLE,
    PaperIdentity,
    ReferenceMatch,
    match_reference,
    paper_identity,
    settle_duplicates,
)
from kilin.tools._shared.claims import (
    VERDICT_BACKGROUND,
    VERDICT_CONTRADICTED,
    VERDICT_FAILED,
    VERDICT_NOT_FOUND,
    VERDICT_NOT_SUPPORTED,
    VERDICT_PARTLY,
    VERDICT_SUPPORTED,
    VERDICTS,
    Claim,
    Verdict,
    claim_passages,
    focus_claims,
    verdict_label,
    verify_claim,
    quote_line_range,
)
from kilin.tools._shared.source_access import optional_source_bytes

__all__ = [
    "ReferenceCheckSettings",
    "ReferenceReport",
    "chat_answer",
    "check_references",
    "parse_settings",
    "source_policies",
    "report_claims",
    "report_markdown",
    "run",
]

# The label of supported or partly supported claims without a found quote.
_TO_CHECK: Final[str] = "to check"
# Order of the checked claims in the chat and the report: those needing
# attention first, most serious first.
_ORDER: Final[dict[str, int]] = {
    verdict: index
    for index, verdict in enumerate(
        (
            "contradicted",
            "not supported",
            "partly supported",
            "not found",
            "unclear",
            "failed",
            "no text",
            "supported",
            "background",
        )
    )
}
# The verdict counts, in order, with claims to check after partial support.
_COUNTED: Final[tuple[str, ...]] = tuple(
    name
    for verdict in VERDICTS
    for name in (
        (verdict, _TO_CHECK) if verdict == "partly supported" else (verdict,)
    )
)
# Digits and separators as superscripts, to show citation markers as
# printed ("NN⁸²") and keep "[12]" from reading as a link to evidence 12.
_SUPERSCRIPT: Final[dict[int, str]] = str.maketrans(
    "0123456789–-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁻"
)
# Words after which the phrase a reference is cited for starts ("using a
# previously established tracking method⁴⁰").
_CITED_FOR_START: Final[re.Pattern[str]] = re.compile(
    r".*\b(?:using|with|by|via|such as|like|including|from|see|e\.g\.|"
    r"i\.e\.|than|as in|following)\s+",
    flags=re.I | re.S,
)
# A phrase that only attributes the sentence to the reference ("already
# observed in the 1st AnDi Challenge", "as reported in"): the reference is
# cited for the whole sentence.
_ATTRIBUTION: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:already|previously|first|as)\s+)*(?:observed|reported|"
    r"shown|described|found|discussed|demonstrated|noted|seen|proposed|"
    r"suggested|done|introduced)\b",
    flags=re.I,
)
# Most words of the phrase a reference is cited for.
_CITED_FOR_WORDS: Final[int] = 15
# Surrounding context is bounded, and never crosses an explicit paragraph
# break or a source section. Retrieval remains two queries per claim.
_CONTEXT_BEFORE: Final[int] = 2
_CONTEXT_AFTER: Final[int] = 1
_CONTEXT_WORDS: Final[int] = 140
# Anaphoric claims need the antecedent to retrieve relevant passages.
_ANAPHORA: Final[re.Pattern[str]] = re.compile(
    r"\b(?:this|these|those|such|its|their|it|they)\b",
    flags=re.I,
)
# Source-attribution sentences must be matched to the actual study, not
# to a passage containing the otherwise uninformative word "published".
_PUBLICATION_ATTRIBUTION: Final[re.Pattern[str]] = re.compile(
    r"^(?:the\s+)?(?:"
    r"(?:results|findings)\s+of\s+(?:this|the)\s+"
    r"(?:study|analysis|work)\s+(?:were|was|have been|has been)|"
    r"(?:this|the)\s+(?:study|analysis|work)\s+"
    r"(?:was|were|has been|have been)"
    r")\s+published\b",
    flags=re.I,
)
# Longest citing sentence shown whole; longer ones (often a table read as
# one sentence) are shown around the marker, in characters.
_SHOWN_CHARACTERS: Final[int] = 320
# A bracketed marker in a claim's marked sentence, removed for ranking.
_UNMARKED: Final[re.Pattern[str]] = re.compile(r"\s?\[[\d,–\- ]+\]")
# Bracketed numbers, which the chat reads as links to evidence.
_NUMBERED: Final[re.Pattern[str]] = re.compile(
    r"\[(\d{1,3}(?:\s*[,–-]\s*\d{1,3})*)\]"
)
# A request for bibliographic links must not run the expensive claim audit.
_LINK_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"\b(?:links?|urls?|dois?|online|web)\b",
    flags=re.I,
)
# A link-search request only consults the missing bibliography entries.
_QUICK_LOOKUPS: Final[int] = 5
# A word broken across lines by extraction ("eConnec- tome").
_BROKEN_WORD: Final[re.Pattern[str]] = re.compile(r"(?<=[a-z])- (?=[a-z])")


@dataclass(frozen=True, slots=True)
class ReferenceCheckSettings:
    """Settings of ``reference_check`` in a project type.

    Attributes
    ----------
    max_listed: int
        Most items listed in the chat for each kind (1-1000); the saved
        report lists all of them.
    verify: bool
        Whether to check claims with the answering model.
    passages: int
        Most passages of the cited work read per claim (1-20).
    passage_tokens: int
        Most estimated tokens of those passages (300-16000).
    retry_passages: int
        Further passages read in a second model call when a claim comes
        out not supported or not found (0-20; 0 turns it off).
    focus_claims: bool
        Whether to generate reference-specific retrieval hints for
        multi-reference sentences, without replacing the original claim.
    max_checked_claims: int
        Most claims checked (1-1000); later ones are reported unchecked.
        Focusing and second-look calls do not consume this limit.
    quick_claims: int
        Claims checked by the quick version (1-100).
    confirmation: ConfirmationPolicy
        When to ask before checking claims: always, when_large, or never.
    large_batches: int
        With ``when_large``, plans with more claims than this ask first
        (0-1000).
    online_lookup: bool
        Offer online reference resolution even without a link request.
        Never grants network permission by itself.
    max_online: int
        Most missing entries offered for resolution in one operation
        (1-1000).

    target_roles: tuple[str, ...]
        Eligible roles of the citing document.
        Empty means unrestricted roles.
    candidate_roles: tuple[str, ...]
        Eligible roles of independent publications.
        Empty means unrestricted roles.
    evidence_roles: tuple[str, ...]
        Eligible roles of related supporting sources.
        Empty means unrestricted roles.
    lookup_roles: tuple[str, ...]
        Eligible roles of related lookup sources.
        Empty means unrestricted roles.
    related_evidence: tuple[str, ...]
        Relation types permitted for scientific support.
        Empty means no related expansion.
    related_lookup: tuple[str, ...]
        Relation types permitted for bibliography lookup.
        Empty means no related expansion.

    """

    max_listed: int = _config.DEFAULT_MAX_LISTED
    verify: bool = _config.DEFAULT_VERIFY
    passages: int = _config.DEFAULT_PASSAGES
    passage_tokens: int = _config.DEFAULT_PASSAGE_TOKENS
    retry_passages: int = _config.DEFAULT_RETRY_PASSAGES
    focus_claims: bool = _config.DEFAULT_FOCUS_CLAIMS
    max_checked_claims: int = _config.DEFAULT_MAX_CHECKED_CLAIMS
    quick_claims: int = _config.DEFAULT_QUICK_CLAIMS
    confirmation: ConfirmationPolicy = _config.DEFAULT_CONFIRMATION
    large_batches: int = _config.DEFAULT_LARGE_BATCHES
    online_lookup: bool = _config.DEFAULT_ONLINE_LOOKUP
    max_online: int = _config.DEFAULT_MAX_ONLINE
    target_roles: tuple[str, ...] = (
        _config.DEFAULT_TARGET_ROLES
    )
    candidate_roles: tuple[str, ...] = (
        _config.DEFAULT_CANDIDATE_ROLES
    )
    evidence_roles: tuple[str, ...] = (
        _config.DEFAULT_EVIDENCE_ROLES
    )
    lookup_roles: tuple[str, ...] = (
        _config.DEFAULT_LOOKUP_ROLES
    )
    related_evidence: tuple[str, ...] = (
        _config.DEFAULT_RELATED_EVIDENCE
    )
    related_lookup: tuple[str, ...] = (
        _config.DEFAULT_RELATED_LOOKUP
    )


@dataclass(frozen=True, slots=True)
class ReferenceReport:
    """One paper's references, their files, citations and verdicts.

    Attributes
    ----------
    paper: pathlib.Path
        The citing paper, as indexed.
    entries: tuple[ReferenceEntry, ...]
        Its reference list, in order.
    matches: tuple[ReferenceMatch, ...]
        One per entry, in the same order; ``position`` is the entry's
        reference number.
    scan: CitationScan
        Its in-text citations.
    cited_by: dict[int, tuple[Sentence, ...]]
        For each reference number, the sentences citing it, in order.
    before: dict[Sentence, str]
        Up to two preceding sentences of the same paragraph, with
        markers in brackets, within the shared context word budget.
    after: dict[Sentence, str]
        Up to one following sentence of the same paragraph, within
        the shared context word budget.
    verdicts: tuple[Verdict, ...]
        The checked claims, in reading order; ratings are derived
        from their checked evidence, not stored independently.
    verification: str
        Why claims were not checked, or not all of them; empty otherwise.
    links: dict[int, ReferenceLink]
        Preferred offline or resolved links for missing entries and short
        entries with usable journal coordinates or a DOI.
    lookup_note: str
        Whether optional online resolution was authorized or declined.
    list_note: str
        Which reference list was checked when the paper has several;
        empty otherwise.
    model_calls: dict[str, int]
        Logical requests to the answering-model adapter for focusing,
        initial verification, and second looks, plus their total.
    model_attempts: dict[str, int] | None
        Actual generation attempts by stage, including recovery and failed
        attempts; ``None`` without adapter-level accounting.
    source_note: str
        For a LaTeX paper, where its references come from and the keys
        cited but missing from its bibliography; empty otherwise.

    """

    paper: Path
    entries: tuple[ReferenceEntry, ...]
    matches: tuple[ReferenceMatch, ...]
    scan: CitationScan
    cited_by: dict[int, tuple[Sentence, ...]] = field(default_factory=dict)
    before: dict[Sentence, str] = field(default_factory=dict)
    after: dict[Sentence, str] = field(default_factory=dict)
    verdicts: tuple[Verdict, ...] = ()
    verification: str = ""
    links: dict[int, ReferenceLink] = field(default_factory=dict)
    lookup_note: str = ""
    list_note: str = ""
    model_calls: dict[str, int] = field(default_factory=dict)
    model_attempts: dict[str, int] | None = None
    source_note: str = ""

    def count(self, status: str) -> int:
        """Return how many entries have a match status.

        Parameters
        ----------
        status: str
            ``found``, ``probable``, ``missing``, or ``unreadable``.

        Returns
        -------
        int
            The number of entries with that status.

        """

        return sum(match.status == status for match in self.matches)


def parse_settings(data: dict, where: str) -> ReferenceCheckSettings:
    """Validate ``reference_check`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    ReferenceCheckSettings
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
            "max_listed",
            "verify",
            "passages",
            "passage_tokens",
            "retry_passages",
            "focus_claims",
            "max_checked_claims",
            "quick_claims",
            "confirmation",
            "large_batches",
            "online_lookup",
            "max_online",
            "target_roles",
            "candidate_roles",
            "evidence_roles",
            "lookup_roles",
            "related_evidence",
            "related_lookup",
        ),
    )
    defaults = ReferenceCheckSettings()
    return ReferenceCheckSettings(
        max_listed=check_int(
            where, data, "max_listed", defaults.max_listed, 1, 1000
        ),
        verify=check_bool(where, data, "verify", defaults.verify),
        passages=check_int(where, data, "passages", defaults.passages, 1, 20),
        passage_tokens=check_int(
            where,
            data,
            "passage_tokens",
            defaults.passage_tokens,
            300,
            16000,
        ),
        retry_passages=check_int(
            where, data, "retry_passages", defaults.retry_passages, 0, 20
        ),
        focus_claims=check_bool(
            where, data, "focus_claims", defaults.focus_claims
        ),
        max_checked_claims=check_int(
            where,
            data,
            "max_checked_claims",
            defaults.max_checked_claims,
            1,
            1000,
        ),
        quick_claims=check_int(
            where, data, "quick_claims", defaults.quick_claims, 1, 100
        ),
        confirmation=check_choice(
            where,
            data,
            "confirmation",
            defaults.confirmation,
            CONFIRMATION_CHOICES,
        ),
        large_batches=check_int(
            where, data, "large_batches", defaults.large_batches, 0, 1000
        ),
        online_lookup=check_bool(
            where, data, "online_lookup", defaults.online_lookup
        ),
        max_online=check_int(
            where, data, "max_online", defaults.max_online, 1, 1000
        ),
        target_roles=check_source_ids(
            where, data, "target_roles", defaults.target_roles
        ),
        candidate_roles=check_source_ids(
            where, data, "candidate_roles", defaults.candidate_roles
        ),
        evidence_roles=check_source_ids(
            where, data, "evidence_roles", defaults.evidence_roles
        ),
        lookup_roles=check_source_ids(
            where, data, "lookup_roles", defaults.lookup_roles
        ),
        related_evidence=check_source_ids(
            where, data, "related_evidence", defaults.related_evidence
        ),
        related_lookup=check_source_ids(
            where, data, "related_lookup", defaults.related_lookup
        ),
    )


def source_policies(
    settings: ReferenceCheckSettings,
) -> tuple[SourcePolicy, ...]:
    """Declare the effective source policies of this tool.

    Parameters
    ----------
    settings: ReferenceCheckSettings
        Validated tool settings, including project overrides.

    Returns
    -------
    tuple[SourcePolicy, ...]
        Policies requiring validation against the accepted vocabulary.

    """
    return (
        SourcePolicy(
            target_roles=settings.target_roles or None,
            lookup_roles=settings.lookup_roles or None,
            related_lookup=settings.related_lookup,
        ),
        SourcePolicy(
            target_roles=settings.candidate_roles or None,
            evidence_roles=settings.evidence_roles or None,
            related_evidence=settings.related_evidence,
        ),
    )


def check_references(
    paper: Path,
    passages: Sequence[Chunk],
    file: Path | bytes | None,
    others: Sequence[PaperIdentity],
    which: int = -1,
    *,
    bibliography_files: Mapping[Path, Path | bytes] | None = None,
    selected_bibliographies: tuple[Path, ...] | None = None,
    cached_pdf: SourceFile | None = None,
    selected_list: ReferenceList | None = None,
) -> ReferenceReport:
    """Check one paper's references against the project's files.

    No language model is called.

    Parameters
    ----------
    paper: pathlib.Path
        The citing paper, as indexed.
    passages: Sequence[Chunk]
        Its passages, in order.
    file: pathlib.Path | bytes | None
        Authorized citing document on disk, for PDF column order and
        superscripts or the LaTeX setup; None when unavailable.
    others: Sequence[PaperIdentity]
        The project's other files.
    which: int, optional
        The reference list to check, as an index into the paper's lists
        (``ReferenceList.index``); ``-1``, the default, is the last.
        Citations are looked for in the text that cites that list.
    bibliography_files: Mapping[pathlib.Path, Path | bytes] | None, optional
        Only explicitly selected and validated LaTeX bibliography sources,
        keyed by their source-relative path. Defaults to ``None``.
    selected_bibliographies: tuple[pathlib.Path, ...] | None, optional
        Diagnostic-only selected names; enables accepted-link lookup.
        Defaults to None for the standalone literal parser.

    cached_pdf: SourceFile | None, optional
        Accepted indexed PDF text and page metadata. Defaults to None.
    selected_list: ReferenceList | None, optional
        The exact list already selected from the current indexed passages.
        If absent, resolve the list and its citing passages together.

    Returns
    -------
    ReferenceReport
        The entries, a match per entry, and the citations, without
        verdicts. Superscript citations are looked for only when ``file``
        is a PDF.

    """

    # A LaTeX paper's \cite commands and bibliography are read as such:
    # its references become numbered entries, its citations numbers.
    latex = (
        latex_references(
            passages, file, paper=paper,
            bibliography_files=bibliography_files,
            selected_bibliographies=selected_bibliographies,
        )
        if paper.suffix.lower() == ".tex"
        else None
    )
    if latex is None and selected_list is None:
        lists = reference_lists(
            passages, _config.REFERENCE_LAYOUT, file,
            accept_short=linkable_entry, cached_pdf=cached_pdf,
        )
        if which < 0:
            try:
                selected_list = lists[which]
            except IndexError:
                pass
        else:
            selected_list = next(
                (item for item in lists if item.index == which), None,
            )
    entries = (latex.entries if latex is not None else
               selected_list.entries if selected_list is not None else ())
    body = (latex.body if latex is not None else
            selected_list.body if selected_list is not None else ())
    matches = settle_duplicates(
        [
            match_reference(
                entry.text, entry.number, others, _config.MATCH_RULES
            )
            for entry in entries
        ]
    )
    # Glyph geometry cannot confirm markers in recognized text. The
    # current geometry matcher has no page-local coordinates, so do not
    # apply it to a mixture of native and recognized passages.
    recognized = any(chunk.pdf_extraction is not None
                     and chunk.pdf_extraction.method == "ocr"
                     for chunk in passages)
    recognized = recognized or (cached_pdf is not None and any(
        page.method == "ocr" for page in cached_pdf.pdf_pages
    ))
    superscripts = (
        superscript_runs(file, _config.CITATION_RULES)
        if file is not None and paper.suffix.lower() == ".pdf"
        and not recognized and body
        else None
    )
    scan = find_citations(
        body,
        max((entry.number for entry in entries), default=0),
        superscripts,
        _config.CITATION_RULES,
        # An unnumbered list may be cited by author and year.
        entries=(
            tuple((entry.number, entry.text) for entry in entries)
            if latex is None and not any(entry.printed for entry in entries)
            else ()
        ),
    )

    source_note = latex.note if latex is not None else ""
    if latex is None and entries and not body:
        source_note = (
            "No reliably isolated indexed citing text for this list; "
            "citations and claims were not assessed."
        )
        scan = replace(scan, uncited=())

    cited_by: dict[int, list[Sentence]] = defaultdict(list)
    for citation in scan.citations:
        for number in dict.fromkeys(citation.numbers):
            if citation.sentence not in cited_by[number]:
                cited_by[number].append(citation.sentence)

    markers: dict[Sentence, list[Citation]] = defaultdict(list)
    for citation in scan.citations:
        markers[citation.sentence].append(citation)
    sentences = split_sentences(body, min_words=1)
    before, after = _citation_context(sentences, markers)

    links = {
        entry.number: offline_link(entry.number, entry.text)
        for entry, match in zip(entries, matches)
        if match.status == MATCH_MISSING
        or (match.status == MATCH_UNREADABLE and linkable_entry(entry.text))
    }
    return ReferenceReport(
        paper=paper,
        entries=entries,
        matches=matches,
        scan=scan,
        cited_by={number: tuple(found) for number, found in cited_by.items()},
        before=before,
        after=after,
        links=links,
        source_note=source_note,
    )


def _citation_context(
    sentences: Sequence[Sentence],
    markers: dict[Sentence, list[Citation]],
) -> tuple[dict[Sentence, str], dict[Sentence, str]]:
    """Collect bounded neighboring sentences from the same paragraph.

    Parameters
    ----------
    sentences: Sequence[Sentence]
        Sentences in source reading order.
    markers: dict[Sentence, list[Citation]]
        Citation markers identified in each citing sentence.

    Returns
    -------
    tuple[dict[Sentence, str], dict[Sentence, str]]
        Preceding and following contexts keyed by citing sentence. The
        target sentence also counts toward the word budget.

    """

    before: dict[Sentence, str] = {}
    after: dict[Sentence, str] = {}
    for index, sentence in enumerate(sentences):
        if sentence not in markers:
            continue
        budget = max(0, _CONTEXT_WORDS - len(sentence.text.split()))
        previous: list[Sentence] = []
        for earlier in range(
            index - 1,
            max(-1, index - _CONTEXT_BEFORE - 1),
            -1,
        ):
            adjacent = sentences[earlier + 1]
            if not _same_paragraph(sentences[earlier], adjacent):
                break
            previous.insert(0, sentences[earlier])
        words = " ".join(
            _marked(s, markers.get(s, ())) for s in previous
        ).split()
        # Retain the nearest preceding text when the budget is tight.
        chosen = words[-budget:] if budget else []
        if chosen:
            before[sentence] = " ".join(chosen)
        budget -= len(chosen)
        following: list[Sentence] = []
        for later in range(
            index + 1,
            min(
                len(sentences),
                index + 1 + _CONTEXT_AFTER,
            ),
        ):
            if not _same_paragraph(sentences[later - 1], sentences[later]):
                break
            following.append(sentences[later])
        words = " ".join(
            _marked(s, markers.get(s, ())) for s in following
        ).split()
        if budget and words:
            after[sentence] = " ".join(words[:budget])
    return before, after


def _same_paragraph(left: Sentence, right: Sentence) -> bool:
    """Check whether neighboring source sentences share a paragraph.

    Parameters
    ----------
    left: Sentence
        Earlier sentence.
    right: Sentence
        Following sentence.

    Returns
    -------
    bool
        True when their source text supports a continuous paragraph.

    """

    if left.path != right.path or left.chunk.section != right.chunk.section:
        return False
    if left.chunk is not right.chunk:
        # Do not infer a paragraph across unrelated indexed passages.
        return False
    first = " ".join(left.text.split()).casefold()
    second = " ".join(right.text.split()).casefold()
    text = left.chunk.text
    if right.continuation_chunks and right.source_offset is not None:
        # Use the known start of a reconstructed sentence rather than
        # guessing from a minimum-length word prefix. Restrict context to
        # its original paragraph, not intervening captions or headings.
        if left.source_offset is None:
            return False
        start = 0
        for boundary in re.finditer(r"\n\s*\n", text):
            if boundary.start() >= right.source_offset:
                break
            start = boundary.end()
        if not start <= left.source_offset < right.source_offset:
            return False
        preceding = " ".join(
            text[left.source_offset:right.source_offset].split()
        ).casefold()
        return preceding.startswith(first)
    for paragraph in re.split(r"\n\s*\n", text):
        passage = " ".join(paragraph.split()).casefold()
        if first in passage and second in passage:
            return passage.index(first) < passage.index(second)
    return False


def report_claims(report: ReferenceReport) -> list[Claim]:
    """List the claims that can be checked against a cited file.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper.

    Returns
    -------
    list[Claim]
        For each citation in reading order, one claim per cited reference
        whose file is in the project (found or probable), each sentence
        and reference once; ``also_cited`` holds the sentence's other
        references, ``before`` up to two preceding sentences, ``after``
        one following sentence, ``marked`` the sentence with its markers
        in brackets, and ``cited_for`` the phrase cited for.

    """

    files = {
        entry.number: (match.path, match.status)
        for entry, match in zip(report.entries, report.matches)
        if match.status in (MATCH_FOUND, MATCH_PROBABLE)
        and match.path is not None
    }
    cited: dict[Sentence, list[int]] = defaultdict(list)
    for citation in report.scan.citations:
        for number in citation.numbers:
            if number not in cited[citation.sentence]:
                cited[citation.sentence].append(number)

    markers: dict[Sentence, list[Citation]] = defaultdict(list)
    for citation in report.scan.citations:
        markers[citation.sentence].append(citation)

    claims: list[Claim] = []
    for sentence, numbers in cited.items():
        marked = _marked(sentence, markers[sentence])
        for number in numbers:
            if number in files:
                claims.append(
                    Claim(
                        number,
                        sentence,
                        files[number][0],
                        tuple(n for n in numbers if n != number),
                        report.before.get(sentence, ""),
                        marked,
                        _cited_for(sentence, markers[sentence], number),
                        report.after.get(sentence, ""),
                        files[number][1],
                    )
                )
    return claims


def report_markdown(report: ReferenceReport) -> str:
    """Write the full report as Markdown.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper.

    Returns
    -------
    str
        A title, the counts, the references by status, the citation
        problems, the verdict counts and the claims needing attention, and
        every reference with its file and the sentences citing it, each
        with its verdict.

    """

    name = report.paper.name
    lines = [f"# Reference check: {name}", "", _overview(report), ""]
    for status, heading in (
        (MATCH_FOUND, "In the project"),
        (MATCH_PROBABLE, "Probably in the project"),
        (MATCH_MISSING, "Missing from the project"),
        (MATCH_UNREADABLE, "Entries too short for reliable matching"),
    ):
        listed = _listed(report, status, None)
        if listed:
            lines += [f"## {heading}", "", *listed, ""]

    if report.source_note:
        lines += [f"*{report.source_note}*", ""]
    if report.lookup_note:
        lines += [f"*{report.lookup_note}*", ""]
    problems = _problems(report)
    if problems:
        lines += ["## Citation problems", "", *problems, ""]

    if report.verdicts or report.verification:
        lines += ["## Claims checked against the cited papers", ""]
        if report.model_calls:
            lines += [_model_call_line(report), ""]
        lines += [*_verdict_table(report), ""]
        for index, verdict in enumerate(_attention(report, None), start=1):
            lines += [
                *_claim_block(report, index, verdict, None, show_context=True),
                "",
            ]

    verdicts = {
        (verdict.claim.number, verdict.claim.sentence): verdict
        for verdict in report.verdicts
    }
    lines += ["## Every reference", ""]
    for entry, match in zip(report.entries, report.matches):
        number = "" if entry.printed else " (number inferred)"
        lines += [f"### {entry.number}.{number} {_escape(entry.text)}", ""]
        link = report.links.get(entry.number)
        if link is not None:
            lines.append(f"**Link:** {_link_markdown(link)}")
        if match.path is not None:
            lines.append(
                f"**File:** `{match.path.as_posix()}` ({match.status}: "
                f"{match.reason})"
            )
        else:
            lines.append(f"**File:** none ({match.reason})")
        sentences = report.cited_by.get(entry.number, ())
        if not sentences and report.scan.style != STYLE_NONE:
            lines += ["", "**Cited:** not found in the text"]
        for sentence in sentences:
            lines += [
                "",
                f"> {_display(report, sentence, entry.number)}",
                f"> — {_where(sentence)}",
            ]
            verdict = verdicts.get((entry.number, sentence))
            if verdict is not None:
                lines += ["", *_judgement(verdict)]
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def chat_answer(
    report: ReferenceReport, max_listed: int, saved: Path | None
) -> tuple[str, tuple[Chunk, ...]]:
    """Write the chat answer.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper.
    max_listed: int
        Most items listed of each kind.
    saved: pathlib.Path | None
        Where the full report was saved, relative to the project.

    Returns
    -------
    tuple[str, tuple[Chunk, ...]]
        The answer (the counts, the found, probable and missing references
        with their files, the citation problems, the verdict counts, the
        claims that are not fully supported citing their quotes as
        ``[n]``, and where the full report is), and the quoted passages,
        numbered from one in the order cited.

    """

    name = report.paper.name
    if not report.entries and report.source_note:
        return f"I found no references in {name}. {report.source_note}", ()
    if not report.entries:
        return (
            f"I found no reference list in {name} that could be reliably "
            "identified in the indexed text.",
            (),
        )

    lines = [f"**Reference check of {name}**", "", _overview(report)]
    if report.source_note:
        lines += ["", f"*{report.source_note}*"]
    for status, heading in (
        (MATCH_FOUND, "In the project"),
        (MATCH_PROBABLE, "Probably in the project, please check"),
        (MATCH_MISSING, "Missing from the project"),
        (MATCH_UNREADABLE, "Too short for local matching; search possible"),
    ):
        listed = _listed(report, status, max_listed)
        if listed:
            lines += ["", f"**{heading}:**", "", *listed]

    problems = _problems(report)
    if problems:
        lines += ["", "**Citation problems:**", "", *problems]

    evidence: list[Chunk] = []
    if report.verdicts or report.verification:
        lines += ["", "**Claims checked against the cited papers**", ""]
        if report.model_calls:
            lines += [_model_call_line(report), ""]
        lines += _verdict_table(report)
        attention = _attention(report, max_listed)
        for index, verdict in enumerate(attention, start=1):
            citation = None
            if verdict.quote_chunk is not None:
                if verdict.quote_chunk not in evidence:
                    evidence.append(verdict.quote_chunk)
                citation = evidence.index(verdict.quote_chunk) + 1
            lines += ["", *_claim_block(report, index, verdict, citation)]
        hidden = len(_attention(report, None)) - len(attention)
        if hidden > 0:
            claims = "claim" if hidden == 1 else "claims"
            lines += ["", f"*… and {hidden} more {claims} in the report.*"]

    if report.lookup_note:
        lines += ["", f"*{report.lookup_note}*"]
    if saved is not None:
        lines += [
            "",
            f"The full report, with every reference, the sentences citing "
            f"it and their verdicts, is in `{saved.as_posix()}`.",
        ]
    return "\n".join(lines), tuple(evidence)


def run(
    settings: ReferenceCheckSettings,
    request: ToolRequest,
    context: ToolContext,
) -> ToolResult:
    """Check the references of the paper the question means.

    Parameters
    ----------
    settings: ReferenceCheckSettings
        The intent's settings.
    request: ToolRequest
        The question, with the earlier turns it points back to.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        The chat answer, the quoted passages of the cited works as
        evidence, and a summary of the counts.

    """

    citing_policy, support_policy = source_policies(settings)
    context.progress("Finding the paper")
    chosen = choose_document(
        request,
        context,
        question="Which paper's references should I check?",
        example="check the references of smith2020.pdf or paper.tex",
        prefer=(".pdf", ".tex"),
        paper_only=True,
        policy=citing_policy,
    )
    summary: dict[str, object] = {"name": "reference_check"}
    if isinstance(chosen, str):
        context.done("No paper chosen", evidence_count=0)
        return ToolResult(chosen, (), summary)
    path, reason, guessed = chosen
    view, _, _ = discover_documents(context, citing_policy)
    if path.as_posix() not in {p.as_posix() for p in view.targets}:
        context.done("Paper not eligible", evidence_count=0)
        summary["status"] = "incomplete"
        return ToolResult(
            "That paper is no longer an eligible selected source.", (),
            summary,
        )
    summary.update(
        {"paper": path.as_posix(), "reason": reason, "guessed": guessed}
    )
    citing = require_source_services(
        context, citing_policy, SourceScope("restricted", (path,)),
    )
    selected = citing.view.operation.inventory.selected
    passages = [chunk for chunk in citing.chunks if chunk.path == path]
    original = (optional_source_bytes(citing, path)
                if path.suffix.lower() in (".tex", ".pdf") else None)

    cached_pdf = (
        citing.read_pdf_text(path)
        if path.suffix.lower() == ".pdf" and original is not None
        and citing.read_pdf_text is not None else None
    )

    context.progress("Identifying the project's files")
    candidates = require_source_services(context, replace(
        support_policy, related_evidence=(), evidence_roles=None,
    ))
    by_file: dict[Path, list[Chunk]] = defaultdict(list)
    for chunk in candidates.chunks:
        if chunk.path in candidates.view.candidates and chunk.path != path:
            by_file[chunk.path].append(chunk)
    others = [
        paper_identity(
            other, chunks,
            optional_source_bytes(candidates, other)
            if other.suffix.lower() == ".pdf" else None,
            _config.MATCH_RULES,
        )
        for other, chunks in by_file.items()
    ]
    support = require_source_services(
        context, support_policy,
        SourceScope("restricted", tuple(by_file)),
    )
    by_file = {
        group.anchor: [chunk for chunk in support.chunks
                       if chunk.path in group.evidence and chunk.path != path]
        for group in support.view.groups
    }

    context.progress(f"Finding the reference lists of {path.name}")
    lists = reference_lists(
        passages, _config.REFERENCE_LAYOUT,
        original if path.suffix.lower() == ".pdf" else None,
        accept_short=linkable_entry, cached_pdf=cached_pdf,
    )
    chosen_list = _choose_list(lists, path, request.question, context)
    if isinstance(chosen_list, str):
        context.done("No reference list chosen", evidence_count=0)
        return ToolResult(chosen_list, (), summary)
    which, list_note = chosen_list

    context.progress(f"Reading the references and citations of {path.name}")
    bibliography_files = {}
    if path.suffix.lower() == ".tex":
        for name in citing.view.lookup:
            if is_bibliography(name):
                found = optional_source_bytes(citing, name)
                if found is not None:
                    bibliography_files[name] = found
    report = check_references(
        path, passages, original, others, which,
        bibliography_files=bibliography_files, cached_pdf=cached_pdf,
        selected_bibliographies=tuple(p for p in selected
                                      if is_bibliography(p)),
        selected_list=next(
            (item for item in lists if item.index == which), None,
        ),
    )
    if list_note:
        report = replace(report, list_note=list_note)
        summary["reference_list"] = list_note
    link_request = bool(_LINK_REQUEST.search(request.question))
    if settings.online_lookup or link_request:
        report = _lookup(report, settings, context)
    if settings.verify and not link_request:
        report = _verify(report, by_file, settings, context, rank=support.rank)

    failures = [
        {
            "item": (
                f"Reference {v.claim.number}, "
                f"line {v.claim.sentence.line}"
            ),
            "message": v.comment,
            "reason": "model_result",
        }
        for v in report.verdicts
        if v.verdict == VERDICT_FAILED
    ]
    support.validate()
    citing.validate()
    saved = (
        save_output_file(
            context.project_root,
            f"{path.stem}_reference_check.md",
            report_markdown(report) + incomplete_notice(failures),
            validate=getattr(context, "validate_publication", None),
        )
        if report.entries
        else None
    )

    verdicts = Counter(verdict.verdict for verdict in report.verdicts)
    summary.update(
        {
            "references": len(report.entries),
            "numbers_printed": sum(e.printed for e in report.entries),
            "found": report.count(MATCH_FOUND),
            "probable": report.count(MATCH_PROBABLE),
            "missing": report.count(MATCH_MISSING),
            "unreadable": report.count(MATCH_UNREADABLE),
            "citation_style": report.scan.style,
            "citations": len(report.scan.citations),
            "uncited": list(report.scan.uncited),
            "beyond_list": list(report.scan.beyond_list),
            "ambiguous": len(report.scan.ambiguous),
            "unresolved": list(report.scan.unresolved),
            "claims_checked": len(report.verdicts),
            "model_calls": report.model_calls,
            **(
                {"model_attempts": report.model_attempts}
                if report.model_attempts is not None
                else {}
            ),
            "suitability": [
                {
                    "reference": verdict.claim.number,
                    "line": verdict.claim.sentence.line,
                    "verdict": verdict.verdict,
                    "display_verdict": _display_verdict(verdict),
                    "evidence_status": verdict.evidence_status,
                    "unconfirmed": unconfirmed(verdict),
                    "match_status": verdict.claim.match_status,
                    "stars": rating.stars if rating else None,
                    "score": rating.score if rating else None,
                }
                for verdict in report.verdicts
                for rating in (citation_suitability(verdict),)
            ],
            # Preserve accepted verdicts for existing trace readers.
            "verdicts": {v: verdicts[v] for v in VERDICTS if verdicts[v]},
            "display_verdicts": _display_verdict_counts(report.verdicts),
            "evidence_status_counts": dict(Counter(
                verdict.evidence_status for verdict in report.verdicts
            )),
            # Support for which no quotation was found.
            "unconfirmed": sum(map(unconfirmed, report.verdicts)),
            "verification": report.verification,
            "links": {
                str(number): {
                    "url": link.url,
                    "kind": link.kind,
                    "doi": link.doi,
                    "pdf_url": link.pdf_url,
                    "license": link.license,
                    "version": link.version,
                }
                for number, link in report.links.items()
            },
            "lookup_note": report.lookup_note,
            "source_note": report.source_note,
            "report": saved.as_posix() if saved else None,
        }
    )

    answer, quoted = chat_answer(report, settings.max_listed, saved)
    context.done(
        f"Checked {len(report.entries)} references of {path.name}",
        evidence_count=len(quoted),
    )
    if guessed:
        answer += (
            f"\n\n*This is about {path.name}; name the paper if you "
            "meant another one.*"
        )
    evidence = tuple(
        _chunk_evidence(chunk, number)
        for number, chunk in enumerate(quoted, start=1)
    )
    return partial_result(
        ToolResult(answer, evidence, summary),
        failures,
        completed=bool(report.entries),
    )


# Words of a reference-list heading that do not tell lists apart.
_LIST_WORDS: Final[frozenset[str]] = frozenset(
    {
        "references",
        "reference",
        "and",
        "notes",
        "bibliography",
        "literature",
        "cited",
        "works",
    }
)
# Words that mean the paper's first, main list.
_MAIN_LIST_WORDS: Final[frozenset[str]] = frozenset({"main", "primary"})


def _choose_list(
    lists: Sequence[ReferenceList],
    path: Path,
    question: str,
    context: ToolContext,
) -> tuple[int, str] | str:
    """Choose the reference list to check, asking when there are several.

    A citation number means a different entry in each list, so only one
    list is checked.

    Parameters
    ----------
    lists: Sequence[ReferenceList]
        The paper's reference lists with entries (``reference_lists``).
    path: pathlib.Path
        The paper.
    question: str
        The user's question; a list it names ("the supplementary
        references", "the main reference list") is taken without asking.
    context: ToolContext
        KíLín's services; ``context.choose`` asks the user.

    Returns
    -------
    tuple[int, str] | str
        The list's index (``which``) and a note naming it when there are
        several (empty otherwise); or, when the user cancels, the answer
        to give. When nobody can be asked, the first list (usually the
        main one) is checked and the note says so.

    """

    if len(lists) < 2:
        return (lists[0].index if lists else -1), ""

    labels = tuple(found.label for found in lists)
    words = set(re.findall(r"[a-z]+", question.casefold()))
    named = [
        found
        for found in lists
        if set(re.findall(r"[a-z]+", found.heading.casefold())) - _LIST_WORDS
        & words
    ]
    if len(named) == 1:
        picked = lists.index(named[0])
    elif words & _MAIN_LIST_WORDS:
        picked = 0
    else:
        picked = None
    if picked is not None:
        return lists[picked].index, (
            f"{path.name} has {len(lists)} reference lists; the question "
            f"names {labels[picked]}."
        )
    if context.choose is None:
        return lists[0].index, (
            f"{path.name} has {len(lists)} reference lists; the first, "
            f"{labels[0]}, was checked. Name the list in the question "
            '("the supplementary references") to check another.'
        )
    picked = ask_choice(
        f"{path.name} has {len(lists)} reference lists. Which one should I "
        "check?",
        labels,
        context,
    )
    if picked is None:
        return (
            f"No reference list was chosen, so I stopped. {path.name} has "
            f"{len(lists)}: " + "; ".join(labels) + "."
        )
    return lists[picked].index, (
        f"{path.name} has {len(lists)} reference lists; you chose "
        f"{labels[picked]}."
    )


def _lookup(
    report: ReferenceReport,
    settings: ReferenceCheckSettings,
    context: ToolContext,
) -> ReferenceReport:
    """Offer online lookup for missing entries, never silently granting it.

    Parameters
    ----------
    report: ReferenceReport
        Local reference check, including offline links.
    settings: ReferenceCheckSettings
        Limits for a single optional lookup operation.
    context: ToolContext
        Provides the interactive approval callback and tracing.

    Returns
    -------
    ReferenceReport
        With resolved links when approved, otherwise offline links.

    """

    missing = [
        entry for entry in report.entries if entry.number in report.links
    ][: settings.max_online]
    if not missing:
        return report
    if context.confirm is None:
        return replace(
            report,
            lookup_note=(
                "Online lookup was not performed: explicit interactive "
                "approval was unavailable. Search links work offline."
            ),
        )

    quick = min(_QUICK_LOOKUPS, len(missing))
    plan = ToolPlan(
        tool="reference_check",
        summary=(
            f"Look up {len(missing)} locally unavailable references "
            "online? "
            "This sends their bibliography entries to Crossref and "
            "their verified DOIs to OpenAlex. No PDFs are downloaded."
        ),
        scope=(
            "Only locally unavailable references of "
            + report.paper.name
            + "; services: api.crossref.org and api.openalex.org. "
            "Approval applies to this operation only."
        ),
        items=len(missing),
        batches=len(missing),
        batches_to_run=len(missing),
        estimated_seconds=0,
        quick_items=quick,
        quick_seconds=0,
        quick_label=f"Look up first {quick}",
        operation="network",
    )
    choice, asked = confirm_plan(plan, CONFIRMATION_ALWAYS, 0, context)
    if not asked or choice == PLAN_CHOICE_CANCEL:
        return replace(
            report, lookup_note="Online lookup declined; offline links shown."
        )
    chosen = missing[:quick] if choice == PLAN_CHOICE_QUICK else missing
    records = {entry.number: entry.text for entry in chosen}
    permission = LookupPermission(tuple(records))
    context.progress(f"Resolving {len(records)} references online")
    resolved = resolve_links(records, permission)
    context.trace.emit(
        "tool.reference_check.lookup",
        component="tool",
        data={
            "approved": True,
            "services": list(permission.services),
            "references": len(records),
            "verified": sum(
                link.kind == "verified_doi" for link in resolved.values()
            ),
        },
        turn_id=context.trace_turn_id,
    )
    note = (
        f"Online lookup approved for {len(records)} references; "
        "links are not proof of download permission."
    )
    remaining = len(report.links) - len(chosen)
    if remaining:
        note += f" {remaining} references retain offline links."
    return replace(
        report, links={**report.links, **resolved}, lookup_note=note
    )


def _link_markdown(link: ReferenceLink) -> str:
    """Show the preferred publication or search link without ambiguity.

    Parameters
    ----------
    link: ReferenceLink
        Publication or search location for a reference.

    Returns
    -------
    str
        Markdown link with a label identifying its confidence.

    """

    label = {
        "search": "Search Google Scholar",
        "printed_doi": "DOI (as printed; unverified)",
        "verified_doi": "Crossref-matched publication",
    }.get(link.kind, "Search publication")
    return f"[{label}]({link.url})"


def _model_call_line(report: ReferenceReport) -> str:
    """Distinguish logical model requests from generation attempts.

    Parameters
    ----------
    report: ReferenceReport
        The verified report with per-stage call counts.

    Returns
    -------
    str
        Markdown showing requests and known attempts by verification stage.

    """

    requests = report.model_calls
    line = (
        f"**Model requests:** {requests['total']} "
        f"({requests['focusing']} focusing, "
        f"{requests['initial']} initial, "
        f"{requests['second_look']} second looks)."
    )
    if report.model_attempts is None:
        return line
    attempts = report.model_attempts
    return (
        line + "\n\n"
        f"**Generation attempts:** {attempts['total']} "
        f"({attempts['focusing']} focusing, "
        f"{attempts['initial']} initial, "
        f"{attempts['second_look']} second looks), counting any recovery."
    )


def _verify(
    report: ReferenceReport,
    by_file: dict[Path, list[Chunk]],
    settings: ReferenceCheckSettings,
    context: ToolContext,
    *,
    rank: Callable[[str], list],
) -> ReferenceReport:
    """Check claims with the answering model, after an explicit cost plan.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper, without verdicts.
    by_file: dict[pathlib.Path, list[Chunk]]
        Every file's passages.
    settings: ReferenceCheckSettings
        Passage selection, claim limit, and confirmation policy.
    context: ToolContext
        KíLín's services.
    rank: Callable[[str], list]
        Ranking bound to the eligible supporting evidence.

    Returns
    -------
    ReferenceReport
        Verdicts, the reason for unchecked claims, request counts and,
        when available, actual generation-attempt counts by stage.

    """

    claims = report_claims(report)
    if not claims:
        return report

    limit = min(len(claims), settings.max_checked_claims)
    quick = min(limit, settings.quick_claims)
    files = len({claim.cited for claim in claims})

    def planned_focus_calls(count: int) -> int:
        """Count the distinct multi-reference sentences in a selection.

        Parameters
        ----------
        count: int
            Number of initial claims selected in reading order.

        Returns
        -------
        int
            Maximum focusing calls needed for that selection.

        """

        if not settings.focus_claims:
            return 0
        return len(
            {claim.sentence for claim in claims[:count] if claim.also_cited}
        )

    def planned_calls(count: int) -> int:
        """Bound model calls including focusing and possible rereading.

        Parameters
        ----------
        count: int
            Number of claims checked.

        Returns
        -------
        int
            Worst-case number of model calls for the claim selection.

        """

        reads = count * (2 if settings.retry_passages else 1)
        return reads + planned_focus_calls(count)

    focus = planned_focus_calls(limit)
    possible = planned_calls(limit)
    normal = limit + focus
    summary = (
        f"Check {limit} of {len(claims)} claims of {report.paper.name} "
        f"against {files} cited papers; up to {normal} model requests "
        f"before second looks, or {possible} with all second looks."
    )
    plan = ToolPlan(
        tool="reference_check",
        summary=summary,
        scope=(
            f"Sentences citing a reference whose file is in the project; "
            f"{settings.passages} passages of the cited paper per claim."
        ),
        items=len(claims),
        batches=planned_calls(len(claims)),
        batches_to_run=possible,
        estimated_seconds=possible * _claim_seconds(settings),
        quick_items=quick,
        quick_seconds=planned_calls(quick) * _claim_seconds(settings),
        quick_label=f"The first {quick} claims",
        details=(
            "Estimated model time without second looks: "
            f"{normal * _claim_seconds(settings):.1f} seconds; "
            "including all possible second looks: "
            f"{possible * _claim_seconds(settings):.1f} seconds. "
            "Recovery attempts can increase actual model usage.",
        ),
    )
    # The confirmation threshold has always been in checked claims.
    # Translate it to the plan's call upper bound without changing when
    # the user is asked to confirm a run.
    threshold = planned_calls(min(len(claims), settings.large_batches))
    choice, _asked = confirm_plan(
        plan, settings.confirmation, threshold, context
    )
    if choice == PLAN_CHOICE_CANCEL:
        return replace(
            report,
            verification=(
                f"The {len(claims)} claims were not checked (cancelled)."
            ),
        )

    to_check = claims[: quick if choice == PLAN_CHOICE_QUICK else limit]
    verdicts: list[Verdict] = []
    rank = cache(rank)
    calls: Counter[str] = Counter()
    attempts: Counter[str] = Counter()
    read_attempts = getattr(context, "model_attempt_count", None)

    def counted_ask(
        system: str, prompt: str, tokens: int | None, *, kind: str
    ) -> str:
        """Count requests and observable attempts even when a call fails.

        Parameters
        ----------
        system: str
            System instructions to the answering model.
        prompt: str
            User prompt for the current stage.
        tokens: int | None
            Optional output-token limit.
        kind: str
            The focusing, initial, or second-look stage.

        Returns
        -------
        str
            The model response, as returned by the context service.

        """

        calls[kind] += 1
        before = read_attempts() if read_attempts is not None else None
        try:
            return context.ask_model(system, prompt, tokens)
        finally:
            if before is not None and read_attempts is not None:
                # The adapter counts every attempt before inference, even
                # when its one eligible nonthinking recovery also fails.
                attempts[kind] += read_attempts() - before

    focus_model = partial(counted_ask, kind="focusing")
    initial_model = partial(counted_ask, kind="initial")
    retry_model = partial(counted_ask, kind="second_look")

    # Focus each multi-reference sentence only once for this selection.
    numbers: dict[Sentence, list[int]] = defaultdict(list)
    for claim in to_check:
        numbers[claim.sentence].append(claim.number)
    focused: dict[Sentence, dict[int, str]] = {}
    for index, claim in enumerate(to_check, start=1):
        context.progress(
            f"Checking claim {index} of {len(to_check)} "
            f"(reference [{claim.number}])"
        )
        calls_before = sum(calls.values())
        attempts_before = sum(attempts.values())
        if settings.focus_claims and claim.also_cited:
            if claim.sentence not in focused:
                focused[claim.sentence] = focus_claims(
                    claim.marked or claim.sentence.text,
                    claim.before,
                    claim.after,
                    numbers[claim.sentence],
                    focus_model,
                )
            claim = replace(
                claim, focus=focused[claim.sentence].get(claim.number, "")
            )
        queries = _claim_queries(claim)
        cited = by_file.get(claim.cited, [])
        passages = claim_passages(
            queries,
            cited,
            rank,
            settings.passages,
            settings.passage_tokens,
        )
        # The focus is only a retrieval hint. The original citing sentence
        # remains the sole claim given to the verification model.
        verdict = verify_claim(claim, passages, initial_model)
        second_accepted = False
        if (
            verdict.verdict in (VERDICT_NOT_SUPPORTED, VERDICT_NOT_FOUND)
            and settings.retry_passages
        ):
            verdict, second_accepted = _second_look(
                verdict,
                queries,
                cited,
                rank,
                settings,
                context,
                retry_model,
            )
        verdicts.append(verdict)
        more = verdict.passages[len(passages) :]
        readings = [
            {
                "stage": "initial",
                "passage_ids": [passage.identifier for passage in passages],
            }
        ]
        if more:
            readings.append(
                {
                    "stage": "second_look",
                    "passage_ids": [passage.identifier for passage in more],
                }
            )
        context.trace.emit(
            "tool.reference_check.claim",
            component="tool",
            data={
                "reference": claim.number,
                "cited": claim.cited.as_posix(),
                "line": claim.sentence.line,
                "verdict": verdict.verdict,
                "display_verdict": _display_verdict(verdict),
                "quote_found": verdict.quote_chunk is not None,
                "evidence_status": verdict.evidence_status,
                "unconfirmed": unconfirmed(verdict),
                "match_status": claim.match_status,
                "quote_lines": quote_line_range(
                    verdict.quote,
                    verdict.quote_chunk,
                ),
                "citation_sentence": claim.marked or claim.sentence.text,
                "preceding_context": claim.before,
                "following_context": claim.after,
                "cited_for": claim.cited_for,
                "retrieval_queries": list(queries),
                "passages": [
                    {
                        "id": passage.identifier,
                        "path": passage.path.as_posix(),
                        "start_line": passage.start_line,
                        "end_line": passage.end_line,
                    }
                    for passage in verdict.passages
                ],
                "readings": readings,
                "verdict_stage": (
                    "second_look" if second_accepted else "initial"
                ),
                "model_calls": sum(calls.values()) - calls_before,
                "model_attempts": (
                    sum(attempts.values()) - attempts_before
                    if read_attempts is not None
                    else None
                ),
                "quote_passage_id": (
                    verdict.quote_chunk.identifier
                    if verdict.quote_chunk is not None
                    else None
                ),
                "suitability": (
                    {"stars": rating.stars, "score": rating.score}
                    if (rating := citation_suitability(verdict))
                    else None
                ),
            },
            turn_id=context.trace_turn_id,
        )

    unchecked = len(claims) - len(to_check)
    note = ""
    if unchecked:
        why = (
            "the quick version"
            if choice == PLAN_CHOICE_QUICK
            else "the checked-claims limit"
        )
        note = f"{unchecked} of {len(claims)} claims were not checked ({why})."
    counts = {
        kind: calls[kind] for kind in ("focusing", "initial", "second_look")
    }
    counts["total"] = sum(counts.values())
    attempt_counts = None
    if read_attempts is not None:
        attempt_counts = {
            kind: attempts[kind]
            for kind in ("focusing", "initial", "second_look")
        }
        attempt_counts["total"] = sum(attempt_counts.values())
    return replace(
        report,
        verdicts=tuple(verdicts),
        verification=note,
        model_calls=counts,
        model_attempts=attempt_counts,
    )


# Verdicts of a second, wider reading that replace a first "not supported"
# or "not found".
_FOUND_ON_SECOND_LOOK: Final[frozenset[str]] = frozenset(
    {
        VERDICT_SUPPORTED,
        VERDICT_PARTLY,
        VERDICT_CONTRADICTED,
        VERDICT_BACKGROUND,
    }
)


def _second_look(
    first: Verdict,
    queries: Sequence[str],
    cited: Sequence[Chunk],
    rank: Callable[[str], list],
    settings: ReferenceCheckSettings,
    context: ToolContext,
    ask_model: Callable[[str, str, int | None], str],
) -> tuple[Verdict, bool]:
    """Read more of the cited work before calling a claim unsupported.

    Parameters
    ----------
    first: Verdict
        The not supported or not found verdict from the best passages.
    queries: Sequence[str]
        The claim's ranking texts.
    cited: Sequence[Chunk]
        The cited work's passages.
    rank: Callable[[str], list]
        KíLín's ranking, cached for the run.
    settings: ReferenceCheckSettings
        For ``retry_passages`` and ``passage_tokens``.
    context: ToolContext
        KíLín's services.
    ask_model: Callable[[str, str, int | None], str]
        The answering model, counted as a second-look call.

    Returns
    -------
    tuple[Verdict, bool]
        The verdict and whether the second reading was accepted.
        The second verdict when the next ``settings.retry_passages``
        best-ranked passages support, partly support or contradict the
        claim, or name the reference as background; otherwise the first,
        noting that more passages were read. The first verdict alone when
        the work has no further passages.

    """

    more = claim_passages(
        queries,
        cited,
        rank,
        settings.retry_passages,
        settings.passage_tokens,
        skip={chunk.identifier for chunk in first.passages},
    )
    if not more:
        return first, False

    context.progress(
        f"Reading {len(more)} more passages for reference "
        f"[{first.claim.number}]"
    )
    second = verify_claim(first.claim, more, ask_model)
    if second.verdict in _FOUND_ON_SECOND_LOOK:
        return (
            replace(
                second,
                comment=(
                    f"{second.comment} (Found in a second, wider reading of "
                    f"{len(more)} more passages.)"
                ),
                passages=first.passages + second.passages,
            ),
            True,
        )
    return (
        replace(
            first,
            comment=(
                f"{first.comment} (A second reading of {len(more)} more "
                "passages found no support either.)"
            ),
            passages=first.passages + more,
        ),
        False,
    )


def _claim_queries(claim: Claim) -> tuple[str, ...]:
    """Form the retrieval queries for one citing sentence.

    Parameters
    ----------
    claim: Claim
        A citation and its bounded paragraph context.

    Returns
    -------
    tuple[str, ...]
        The substantive context takes priority for a publication
        attribution; otherwise anaphora adds the preceding sentences.
        The independent cited-for phrase remains the second query, and
        the focused claim (``Claim.focus``), when there is one, the
        third; empty queries are ignored by ``claim_passages``.

    """

    sentence = _UNMARKED.sub("", claim.marked or claim.sentence.text)
    if claim.before and _PUBLICATION_ATTRIBUTION.match(sentence.strip()):
        # Cited-for text such as "the study was published" contains no
        # distinctive evidence; it must not dilute the antecedent rank.
        return (_UNMARKED.sub("", claim.before),)
    if claim.before and _ANAPHORA.search(sentence):
        query = f"{_UNMARKED.sub('', claim.before)} {sentence}"
    else:
        query = sentence
    return (query, claim.cited_for, claim.focus)


def _claim_seconds(settings: ReferenceCheckSettings) -> float:
    """Return the estimated time of one claim check, in seconds.

    Parameters
    ----------
    settings: ReferenceCheckSettings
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


def _overview(report: ReferenceReport) -> str:
    """Return the counts as one paragraph.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper.

    Returns
    -------
    str
        The number of references and how they were numbered, how many are
        in the project, and how many citations were found.

    """

    total = len(report.entries)
    printed = sum(entry.printed for entry in report.entries)
    numbering = (
        "numbered as printed"
        if printed == total
        else "unnumbered, numbered in list order"
        if not printed
        else f"{printed} numbered as printed, the others inferred"
    )
    if report.scan.style == STYLE_NONE:
        cited = (
            "In-text citations were not recognised (only numbered and "
            "author-year citations are, and superscripts only in PDFs)."
        )
    else:
        style = {
            STYLE_BRACKETS: "bracketed",
            STYLE_PARENTHESES: "parenthesized",
            STYLE_WRITTEN: "written-out",
            STYLE_AUTHOR_YEAR: "author-year",
        }.get(report.scan.style, "superscript")
        uncited = set(report.scan.uncited)
        cited = (
            f"{len(report.scan.citations)} {style} citations in the text "
            f"cite {sum(e.number not in uncited for e in report.entries)} "
            "of them."
        )
    return (
        (f"{report.list_note} " if report.list_note else "")
        + f"{total} references ({numbering}). In the project: "
        f"{report.count(MATCH_FOUND)} found, "
        f"{report.count(MATCH_PROBABLE)} probable, "
        f"{report.count(MATCH_MISSING)} missing"
        + (
            f", {report.count(MATCH_UNREADABLE)} too short to identify"
            if report.count(MATCH_UNREADABLE)
            else ""
        )
        + f". {cited}"
    )


def _listed(
    report: ReferenceReport, status: str, limit: int | None
) -> list[str]:
    """Return the references with one status as Markdown list items.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper.
    status: str
        The match status to list.
    limit: int | None
        Most items; None lists all.

    Returns
    -------
    list[str]
        "- **12.** entry" items (with the file, and for a probable match
        the reason), then a line saying how many more there are. Numbers
        are never written "[12]", which would read as a link to evidence.

    """

    items = [
        (entry, match)
        for entry, match in zip(report.entries, report.matches)
        if match.status == status
        and (
            status != MATCH_UNREADABLE
            or limit is None
            or entry.number in report.links
        )
    ]
    shown = items if limit is None else items[:limit]
    lines = []
    for entry, match in shown:
        line = f"- **{entry.number}.** {_escape(entry.text)}"
        if status == MATCH_FOUND and match.path is not None:
            line += f" → `{match.path.as_posix()}`"
        elif status == MATCH_PROBABLE and match.path is not None:
            line += f" → `{match.path.as_posix()}` ({match.reason})"
        if entry.number in report.links:
            line += f" — {_link_markdown(report.links[entry.number])}"
        lines.append(line)
    if len(items) > len(shown):
        lines.append(f"- … and {len(items) - len(shown)} more")
    return lines


def _problems(report: ReferenceReport) -> list[str]:
    """Return the citation problems as Markdown list items.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper.

    Returns
    -------
    list[str]
        References never cited in the text, numbers cited beyond the
        reference list, and author-year citations not in the list or
        matching several references; empty when there are none or
        citations were not recognised.

    """

    if report.scan.style == STYLE_NONE:
        return []

    numbers = {entry.number for entry in report.entries}
    uncited = [number for number in report.scan.uncited if number in numbers]
    problems = []
    if uncited:
        problems.append(
            "- Never cited in the text: "
            + ", ".join(str(number) for number in uncited)
        )
    if report.scan.beyond_list:
        problems.append(
            "- Cited but not in the reference list: "
            + ", ".join(str(number) for number in report.scan.beyond_list)
            + " (the list may have been split wrongly)"
        )
    if report.scan.unresolved:
        problems.append(
            "- Cited but not in the reference list: "
            + "; ".join(_escape(work) for work in report.scan.unresolved)
        )
    for work, numbers in report.scan.ambiguous:
        problems.append(
            f"- Ambiguous citation “{_escape(work)}”: it matches references "
            + ", ".join(str(number) for number in numbers)
            + " (a year suffix such as 2020a would tell them apart)"
        )
    return problems


def _display_verdict(verdict: Verdict) -> str:
    """Return the report category without replacing the accepted verdict.

    Parameters
    ----------
    verdict: Verdict
        Accepted claim verdict, including its quotation check.

    Returns
    -------
    str
        To check for positive support without a located quote, otherwise
        the accepted verdict. An approximate match remains distinguishable
        through its evidence status; neither match verifies scientific
        correctness.

    """

    return _TO_CHECK if unconfirmed(verdict) else verdict.verdict


def _display_verdict_counts(verdicts: Sequence[Verdict]) -> dict[str, int]:
    """Count the same categories in the report and structured summary.

    Parameters
    ----------
    verdicts: Sequence[Verdict]
        Each checked claim, exactly once.

    Returns
    -------
    dict[str, int]
        Nonzero display counts in report order, separate from the
        accepted verdict counts and quotation validation statuses.

    """

    counts = Counter(map(_display_verdict, verdicts))
    return {name: counts[name] for name in _COUNTED if counts[name]}


def _verdict_table(report: ReferenceReport) -> list[str]:
    """Return the verdict counts as one line.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper.

    Returns
    -------
    list[str]
        "**7 claims checked:** 2 supported · 4 partly supported · 1 not
        found", then why claims were not checked, if any were not.

    """

    counts = _display_verdict_counts(report.verdicts)
    lines = []
    if report.verdicts:
        listed = " · ".join(
            f"{counts[verdict]} "
            + (verdict if verdict == _TO_CHECK else verdict_label(verdict))
            for verdict in _COUNTED
            if verdict in counts
        )
        claims = "claim" if len(report.verdicts) == 1 else "claims"
        lines.append(f"**{len(report.verdicts)} {claims} checked:** {listed}")
        lines += [
            "",
            "*Stars and scores in parentheses (out of 100) indicate "
            "heuristic citation suitability, not a probability or "
            "journal-quality score. Unfilled stars "
            "marked 'unrated' mean the verdict does not justify a "
            "suitability rating; they do not prove that the cited paper "
            "offers no support.*",
        ]
        if counts.get(_TO_CHECK):
            lines += [
                "",
                "*To check: judged supported or partly supported, but no "
                "quote from the cited paper's passages confirms it, so the "
                "verdict rests on the model alone and is not rated.*",
            ]
    if report.verification:
        lines += (
            ["", f"*{report.verification}*"]
            if lines
            else [f"*{report.verification}*"]
        )
    return lines


def _attention(report: ReferenceReport, limit: int | None) -> list[Verdict]:
    """Return the checked claims, those needing attention first.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper.
    limit: int | None
        Most verdicts; None returns all.

    Returns
    -------
    list[Verdict]
        Contradicted, not supported, partly supported, not found, unclear
        and failed claims, then supported claims to check (without a found
        quote), then supported and background ones, in reading order within
        each group.

    """

    def rank(verdict: Verdict) -> float:
        """Return the group of one claim in the attention order.

        Parameters
        ----------
        verdict: Verdict
            A checked claim.

        Returns
        -------
        float
            Its verdict's position, with supported claims to check placed
            just before the confirmed supported ones.

        """

        if verdict.verdict == "supported" and unconfirmed(verdict):
            return _ORDER["supported"] - 0.5
        return _ORDER.get(verdict.verdict, len(_ORDER))

    ordered = sorted(report.verdicts, key=rank)
    return ordered if limit is None else ordered[:limit]


def _claim_block(
    report: ReferenceReport,
    index: int,
    verdict: Verdict,
    citation: int | None,
    *,
    show_context: bool = False,
) -> list[str]:
    """Return one claim needing attention as a Markdown block.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper, for the sentence's citation markers.
    index: int
        The claim's number in the list.
    verdict: Verdict
        The judged claim.
    citation: int | None
        The evidence number of its quote in the chat; None in the report.
    show_context: bool
        Include surrounding context and retrieval inputs in the full report.

    Returns
    -------
    list[str]
        A heading line (number, verdict, reference, stars and file), the
        citing sentence as a quotation with the cited marker in bold and
        its place, the comment, and the cited paper's sentence.

    """

    claim = verdict.claim
    stars = suitability_stars(citation_suitability(verdict))
    check = quote_check(verdict)
    lines = [
        f"**{index}. {verdict_label(verdict.verdict).capitalize()}** · "
        "reference "
        f"{claim.number} → `{claim.cited.name}` · "
        + (f"{check} · " if check else "") + stars
        + (f" · {_TO_CHECK}" if unconfirmed(verdict) else ""),
        f"> {_display(report, claim.sentence, claim.number)}",
        f"> — {report.paper.name}, {_where(claim.sentence)}",
    ]
    if show_context:
        if claim.before:
            lines += [
                "",
                "*Preceding context used:*",
                f"> {_escape(claim.before)}",
            ]
        if claim.after:
            lines += [
                "",
                "*Following context used:*",
                f"> {_escape(claim.after)}",
            ]
        queries = tuple(query for query in _claim_queries(claim) if query)
        if queries:
            lines += [
                "",
                "*Evidence retrieval queries:*",
                *[f"> {_escape(query)}" for query in queries],
            ]
    if claim.match_status == MATCH_PROBABLE:
        lines += [
            "",
            "*Provisional: the cited file is only a probable "
            "bibliography match; confirm its identity.*",
        ]
    if unconfirmed(verdict):
        lines += [
            "",
            "*To check: no quote from the cited paper's passages confirms "
            "this verdict, so it rests on the model alone.*",
        ]
    elif verdict.evidence_status == "approximate":
        lines += [
            "",
            "*Quote close: approximate text match; check source wording.*",
        ]
    if verdict.comment:
        lines += ["", f"*Why:* {_comment(verdict.comment)}"]
    if verdict.quote:
        cited = f" [{citation}]" if citation is not None else ""
        label = "The cited paper says"
        if (verdict.quote_chunk is not None
                and verdict.quote_chunk.path != claim.cited):
            label = f"Related source `{verdict.quote_chunk.path.as_posix()}`"
        lines += [
            "",
            f"*{label}:* “{_escape(verdict.quote)}”{cited}",
        ]
    return lines


def _judgement(verdict: Verdict) -> list[str]:
    """Return a verdict for the report's reference section.

    Parameters
    ----------
    verdict: Verdict
        The judged claim.

    Returns
    -------
    list[str]
        "**Verdict:** supported · stars — comment", then the paper's
        sentence with its file and place.

    """

    stars = suitability_stars(citation_suitability(verdict))
    check = quote_check(verdict)
    line = (
        f"**Verdict:** {verdict_label(verdict.verdict)} · "
        + (f"{check} · " if check else "") + stars
    )
    if unconfirmed(verdict):
        line += f" · {_TO_CHECK}"
    if verdict.claim.match_status == MATCH_PROBABLE:
        line += " · provisional bibliography match"
    if verdict.comment:
        line += f" — {_comment(verdict.comment)}"
    lines = [line]
    if verdict.quote and verdict.quote_chunk is not None:
        chunk = verdict.quote_chunk
        line_range = quote_line_range(verdict.quote, chunk)
        first, last = line_range or (chunk.start_line, chunk.end_line)
        place = (
            f"{chunk.section}, lines {first}-{last}"
            if chunk.section
            else f"lines {first}-{last}"
        )
        label = "The cited paper says"
        if chunk.path != verdict.claim.cited:
            label = "Related source says"
        lines += [
            "",
            f"*{label}:* “{_escape(verdict.quote)}” "
            f"({chunk.path.name}, {place})",
        ]
    return lines


def _marked(sentence: Sentence, citations: Sequence[Citation]) -> str:
    """Return a sentence with its markers in brackets, for the model.

    Parameters
    ----------
    sentence: Sentence
        A citing sentence.
    citations: Sequence[Citation]
        Its citations.

    Returns
    -------
    str
        The sentence with each superscript or parenthesized marker written
        " [5,40,88–91]" where it stands (extraction glues superscripts to
        the word: "method5,40,88–91"); bracketed and written-out markers
        are kept as they are; author-year markers are kept and followed by
        the numbers they resolve to ("(Smith et al., 2020) [12]").

    """

    text = sentence.text
    parts: list[str] = []
    position = 0
    for citation in sorted(citations, key=lambda c: c.start):
        if citation.start < position or citation.end <= citation.start:
            continue
        shown = text[citation.start : citation.end]
        if citation.author_year:
            numbers = ",".join(str(number) for number in citation.numbers)
            shown = f"{shown} [{numbers}]"
            parts.append(text[position : citation.start])
        elif shown[:1] != "[" and not shown[:1].isalpha():
            numbers = shown.strip("()").replace(" ", "")
            shown = f" [{numbers}]"
            parts.append(text[position : citation.start].rstrip())
        else:
            parts.append(text[position : citation.start])
        parts.append(shown)
        position = citation.end
    parts.append(text[position:])
    return _BROKEN_WORD.sub("", "".join(parts))


def _cited_for(
    sentence: Sentence, citations: Sequence[Citation], number: int
) -> str:
    """Return the words a reference is cited for.

    Parameters
    ----------
    sentence: Sentence
        A citing sentence.
    citations: Sequence[Citation]
        Its citations.
    number: int
        The reference.

    Returns
    -------
    str
        The text before the reference's first marker, after the previous
        marker and the last comma, semicolon, colon or opening
        parenthesis, after the last word such as "using", "with" or "such
        as", and without a leading "and", "or" or "but"; at most
        ``_CITED_FOR_WORDS`` words. A marker citing several references
        ("[11-18]") cites a comma list as a whole, so its text is not cut
        at commas, and is empty when longer than ``_CITED_FOR_WORDS``
        words. Empty when the reference has no marker in the sentence, no
        words precede it, or they only attribute the sentence ("already
        observed in ..."), so the whole sentence is what it is cited for.

    """

    ordered = sorted(citations, key=lambda c: c.start)
    marker = next((c for c in ordered if number in c.numbers), None)
    if marker is None:
        return ""

    start = max((c.end for c in ordered if c.end <= marker.start), default=0)
    phrase = sentence.text[start : marker.start]
    shared = len(marker.numbers) > 1
    clause = re.split(r"[;:(]" if shared else r"[,;:(]", phrase)[-1]
    if _ATTRIBUTION.match(clause.strip()):
        return ""
    if len(clause.split()) >= 2:
        phrase = clause
    phrase = _CITED_FOR_START.sub("", phrase) or phrase
    phrase = re.sub(r"^\s*(?:and|or|but)\s+", "", phrase, flags=re.I)
    words = _BROKEN_WORD.sub("", phrase).split()
    if shared and len(words) > _CITED_FOR_WORDS:
        return ""
    return " ".join(words[-_CITED_FOR_WORDS:]).strip(" .")


def _display(report: ReferenceReport, sentence: Sentence, number: int) -> str:
    """Return a citing sentence for display.

    Parameters
    ----------
    report: ReferenceReport
        The checked paper, for the sentence's citation markers.
    sentence: Sentence
        The citing sentence.
    number: int
        The reference whose marker is shown in bold.

    Returns
    -------
    str
        The sentence with its numeric markers written as superscripts
        ("NN⁸²", "⁽¹³⁾" for a bracketed or parenthesized "[13]") and
        author-year markers as printed, the markers citing ``number`` in
        bold, words broken across lines
        joined, and Markdown characters escaped. A sentence longer than
        ``_SHOWN_CHARACTERS`` is cut, at spaces, to that length around the
        first bold marker, with "…" where text is left out.

    """

    text = sentence.text
    citations: list[Citation] = sorted(
        (c for c in report.scan.citations if c.sentence == sentence),
        key=lambda citation: citation.start,
    )
    first, last = 0, len(text)
    if len(text) > _SHOWN_CHARACTERS:
        bold = next((c for c in citations if number in c.numbers), None)
        centre = bold.start if bold is not None else 0
        first = max(0, centre - _SHOWN_CHARACTERS // 2)
        last = min(len(text), first + _SHOWN_CHARACTERS)
        first = max(0, last - _SHOWN_CHARACTERS)
        if first:
            first = text.find(" ", first) + 1 or first
        if last < len(text):
            last = (
                text.rfind(" ", first, last)
                if " " in text[first:last]
                else last
            )
    parts: list[str] = ["… "] if first else []
    position = first
    for citation in citations:
        if citation.start < first or citation.end > last:
            continue
        if citation.start < position or citation.end <= citation.start:
            continue
        parts.append(
            _escape(_BROKEN_WORD.sub("", text[position : citation.start]))
        )
        shown = sentence.text[citation.start : citation.end]
        if citation.author_year:
            shown = _escape(shown)
        elif shown[:1] in "[(":
            inner = shown[1:-1].replace(" ", "")
            shown = f"⁽{inner.translate(_SUPERSCRIPT)}⁾"
        elif shown[:1].isdigit():
            shown = shown.replace(" ", "").translate(_SUPERSCRIPT)
        else:
            shown = _escape(shown)
        parts.append(f"**{shown}**" if number in citation.numbers else shown)
        position = citation.end
    parts.append(_escape(_BROKEN_WORD.sub("", text[position:last])))
    if last < len(text):
        parts.append(" …")
    return "".join(parts)


def _escape(text: str) -> str:
    """Return text that cannot be read as links to evidence.

    The chat reads "[12]" as a link to evidence 12 and shows backslash
    escapes as written, so bracketed numbers are rewritten instead.

    Parameters
    ----------
    text: str
        Any text from a paper.

    Returns
    -------
    str
        With bracketed numbers ("[20, 21]") written as superscripts in
        parentheses ("⁽²⁰,²¹⁾").

    """

    return _NUMBERED.sub(
        lambda match: "⁽"
        + match.group(1).replace(" ", "").translate(_SUPERSCRIPT)
        + "⁾",
        text,
    )


def _comment(text: str) -> str:
    """Return a model comment that cannot be read as links to evidence.

    Parameters
    ----------
    text: str
        The model's comment, which names references like "[40]".

    Returns
    -------
    str
        With bracketed numbers written as "ref. 40" or "refs. 5, 40".

    """

    return _NUMBERED.sub(_reference_words, text)


def _reference_words(match: re.Match[str]) -> str:
    """Return bracketed reference numbers in words.

    Parameters
    ----------
    match: re.Match[str]
        A ``_NUMBERED`` match ("[40]", "[5, 88–91]").

    Returns
    -------
    str
        "ref. 40", or "refs. 5,88–91" for several.

    """

    numbers = match.group(1).replace(" ", "")
    plural = "," in numbers or "–" in numbers or "-" in numbers
    return f"ref{'s' if plural else ''}. {numbers}"


def _where(sentence: Sentence) -> str:
    """Return where a sentence is, for the report.

    Parameters
    ----------
    sentence: Sentence
        A citing sentence.

    Returns
    -------
    str
        "Page 3, line 12" for PDF pages, whose lines restart on each page;
        "line 12" otherwise.

    """

    section = sentence.chunk.section
    return (
        f"{section}, line {sentence.line}"
        if section
        else (f"line {sentence.line}")
    )
