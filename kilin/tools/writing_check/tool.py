"""Tool ``writing_check``: check the grammar and style of a document.

"Check the grammar and style of draft.tex" is about one document of the
project, or a part of it. The tool:

1. Chooses the document (``choose_document``) and reads its selected
   source file into sections and paragraphs (``_document``): LaTeX,
   Markdown and text as written; Word and PDF through their source
   readers, as text.
2. Chooses the part the question names (``_scope``): a section, a
   paragraph, lines, or quoted text; the whole document otherwise. A part
   the document does not have is offered as a choice of its headings.
3. Runs the checks that need no model on the whole document
   (``_checks``): acronyms, terms, spelling, promotional words, repeated
   words, long sentences; their glossary goes into every model call.
4. Shows the plan (one model call per paragraph and check) when it is
   large, then checks each paragraph of the part for grammar and, at
   level ``all`` or ``style``, style (``_review``), with the document's
   card or a one-call brief. Every suggested change is checked before it
   is kept.
5. Answers with the first findings, by section, and below them with the
   first acronyms for which the document has no definition. A report is
   saved to ``outputs/`` when it has anything to list.

The tool never changes the document: it suggests changes for the author.

Key Features
------------

- **Context from the whole document**

    Glossary and card cover the whole document even when one section is
    checked; only findings in the chosen part are reported.

- **Checked suggestions**

    A model suggestion that changes a number, negation, citation or the
    authors' terms, or quotes words not in the text, is dropped.

Module Structure
----------------

- ``WritingCheckSettings`` and ``parse_settings``

    Settings of ``writing_check`` in a project type.

- ``run``

    Check the document or part a question names.

- ``report_markdown`` and ``chat_answer``

    The saved report and the chat answer.

Examples
--------
>>> from kilin.tools.writing_check import parse_settings
>>> parse_settings({"level": "grammar"}, "example").level
'grammar'

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import importlib
from itertools import groupby
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Final

from kilin._document_resolution import DocumentResolution
from kilin._evidence_provenance import _EXTRACTED_TEXT_KIND, _RAW_TEXT_KIND
from kilin.languages import MESSAGES, counted
from kilin.source_views import SourcePolicy, SourceScope
from kilin.sources import SourceFile
from kilin.sources.pdf_marks import authors_text
from kilin.tools import (
    CONFIRMATION_CHOICES,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_QUICK,
    ConfirmationPolicy,
    ToolContext,
    ToolPlan,
    ToolRequest,
    ToolResult,
    ToolSourceServices,
    ask_choice,
    check_choice,
    check_int,
    confirm_plan,
    reject_unknown,
    require_source_services,
    save_output_file,
)
from kilin.tools._shared.choose_document import choose_document
from kilin.tools._shared.model_results import (
    incomplete_notice,
    partial_result,
)
from kilin.tools._shared.planning import number_of
from kilin.tools._shared.search_sources import (
    resolve_tool_documents, record_resolution, discover_documents,
)
from kilin.tools._shared.source_access import optional_source_bytes
from . import _configuration as _config
from ._checks import (
    LEVEL_CONSISTENCY, LEVEL_GRAMMAR, LEVEL_STYLE, Finding, Glossary,
    UndefinedAcronym, check_document,
)
from ._document import (
    Document,
    Paragraph,
    read_document,
    _read_pdf_document,
)
from ._followup import (
    ShownFinding,
    option_rejection,
    parse_options,
    rewrite_prompt,
    rewrite_request,
    shown_findings,
    target_text,
)
from ._review import (
    Dropped,
    document_brief,
    document_context,
    review_paragraph,
)
from ._scope import (
    Scope,
    choose_scope,
    section_scope,
)
from .languages import MESSAGES as _WORDS

__all__ = [
    "WritingCheckSettings",
    "chat_answer",
    "parse_settings",
    "report_markdown",
    "run",
]

_COMMON: Final = MESSAGES.common_words
_TEXTS: Final = MESSAGES.incomplete_answers

# Files read through their source reader, and read as Markdown after it.
_READ_BY_EXTENSION: Final[frozenset[str]] = frozenset(
    {".docx", ".doc", ".pdf"}
)
_MARKDOWN_AFTER_READING: Final[frozenset[str]] = frozenset({".docx"})
# Order of the levels in counts.
_LEVEL_ORDER: Final[tuple[str, ...]] = (
    LEVEL_GRAMMAR, LEVEL_CONSISTENCY, LEVEL_STYLE,
)
# Acronyms without a definition that the chat shows, and the words on each
# side of them. The report has all of them, with the whole sentences.
_ACRONYMS_SHOWN: Final[int] = 10
_WORDS_AROUND: Final[int] = 6
# The numbers of references in a sentence, as in "[3, 5]". The chat would link
# them to the evidence of the answer.
_NUMBERED: Final[re.Pattern[str]] = re.compile(r"\[(\d[\d\s,–-]*)\]")
# Drops listed in the report; the others are only counted.
_UNLISTED_DROPS: Final[frozenset[str]] = frozenset(
    {"no change", "context quoted"}
)


def _prompt_limit_message(
    system: str, prompt: str, maximum: int
) -> str:
    """Explain why a model prompt exceeds the configured size limit.

    Parameters
    ----------
    system: str
        System instructions.
    prompt: str
        User prompt, including source context and requested text.
    maximum: int
        Maximum combined characters in both prompts.

    Returns
    -------
    str
        The reason for skipping the call, or an empty string if it fits.

    """

    size = len(system) + len(prompt)
    if size > maximum:
        return _WORDS.PROMPT_TOO_LONG.format(number=size, limit=maximum)
    return ""


@dataclass(frozen=True, slots=True)
class WritingCheckSettings:
    """Settings of ``writing_check`` in a project type.

    Attributes
    ----------
    level: str
        Model checks to run: ``auto`` (grammar, and style when the
        question asks about style, wording, clarity or concision),
        ``grammar``, ``style`` or ``all`` (both). The checks done in code
        always run.
    confirmation: ConfirmationPolicy
        When to show the plan first: always, when_large, or never.
    large_batches: int
        With ``when_large``, plans with more model calls than this ask
        first (0-1000).
    max_model_calls: int
        Most model calls of one check, with the one that describes the
        document (1-500), also when the user agreed to a larger plan.
    max_prompt_characters: int
        Most characters of a prompt with its instructions (2000-100000). A
        longer one is not sent, and never shortened.
    quick_paragraphs: int
        Paragraphs checked for grammar by the quick version (1-1000).
    chat_findings: int
        Findings shown in the chat; all are in the saved report (0-200).

    """

    level: str = _config.DEFAULT_LEVEL
    confirmation: ConfirmationPolicy = _config.DEFAULT_CONFIRMATION
    large_batches: int = _config.DEFAULT_LARGE_BATCHES
    max_model_calls: int = _config.DEFAULT_MAX_MODEL_CALLS
    max_prompt_characters: int = _config.DEFAULT_MAX_PROMPT_CHARACTERS
    quick_paragraphs: int = _config.DEFAULT_QUICK_PARAGRAPHS
    chat_findings: int = _config.DEFAULT_CHAT_FINDINGS


def parse_settings(data: dict, where: str) -> WritingCheckSettings:
    """Validate ``writing_check`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    WritingCheckSettings
        Validated settings.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range.

    """

    reject_unknown(
        where, data,
        ("level", "confirmation", "large_batches", "max_model_calls",
         "max_prompt_characters", "quick_paragraphs", "chat_findings"),
    )
    defaults = WritingCheckSettings()
    return WritingCheckSettings(
        level=check_choice(where, data, "level", defaults.level,
                           _config.LEVELS),
        confirmation=check_choice(
            where, data, "confirmation", defaults.confirmation,
            CONFIRMATION_CHOICES,
        ),
        large_batches=check_int(
            where, data, "large_batches", defaults.large_batches, 0, 1000
        ),
        max_model_calls=check_int(
            where, data, "max_model_calls", defaults.max_model_calls,
            1, 500,
        ),
        max_prompt_characters=check_int(
            where, data, "max_prompt_characters",
            defaults.max_prompt_characters, 2000, 100000,
        ),
        quick_paragraphs=check_int(
            where, data, "quick_paragraphs", defaults.quick_paragraphs, 1,
            1000,
        ),
        chat_findings=check_int(
            where, data, "chat_findings", defaults.chat_findings, 0, 200
        ),
    )


def run(
    settings: WritingCheckSettings,
    request: ToolRequest,
    context: ToolContext,
) -> ToolResult:
    """Check the grammar and style of the document a question names.

    Parameters
    ----------
    settings: WritingCheckSettings
        The intent's settings.
    request: ToolRequest
        The question.
    context: ToolContext
        Tool services: the project's files, the model, and the user.

    Returns
    -------
    ToolResult
        The answer with the first findings, the paragraphs they are in as
        evidence (so follow-ups can reuse them), and a summary of the
        counts; a partial result when some model calls failed.

    """

    summary: dict[str, object] = {"name": "writing_check"}
    line = rewrite_request(request.question)
    if line is not None:
        return _rewrite(settings, request, context, line, summary)
    context.progress("Finding the document")
    chosen = _choose_physical(request, context)
    if isinstance(chosen, str):
        context.done("No document chosen", evidence_count=0)
        return ToolResult(chosen, (), summary)
    path, reason = chosen
    summary.update({"document": path.as_posix(), "reason": reason})

    source = _read(path, context)
    if source is None:
        context.done("Document not readable", evidence_count=0)
        return ToolResult(
            _WORDS.NOT_READABLE.format(name=path.name),
            (), summary,
        )
    document = source.document
    scope = _scope(request.question, document, context)
    if isinstance(scope, str):
        context.done("No part chosen", evidence_count=0)
        return ToolResult(scope, (), summary)
    # A sentence supplied by the user is not part of the selected file.
    # Keep that provenance after replacing the parsed paragraphs.
    from_question = bool(scope.text)
    if from_question:
        provided = read_document(Path("question.txt"), scope.text)
        document = Document(path, (), provided.paragraphs)
        scope = Scope(tuple(range(len(document.paragraphs))), scope.label)
    summary["scope"] = scope.label
    summary["text_origin"] = "question" if from_question else "source"
    if not scope.paragraphs:
        context.done("No prose in the part", evidence_count=0)
        answer = (
            _WORDS.CHILD_FILES.format(name=path.name)
            if source.has_child_files
            else _WORDS.NO_PROSE.format(part=scope.label, name=path.name)
        )
        return ToolResult(answer, (), summary)

    context.progress("Checking acronyms, terms and spelling")
    code_findings, acronyms, glossary = check_document(document)
    in_scope = set(scope.paragraphs)
    findings = [f for f in code_findings if f.paragraph in in_scope]
    # An acronym is listed once, also if the abstract and the text have it.
    first: dict[str, UndefinedAcronym] = {}
    for acronym in acronyms:
        if acronym.paragraph in in_scope:
            first.setdefault(acronym.short, acronym)
    undefined = tuple(first.values())

    levels = _levels(settings.level, request.question)
    paragraphs = scope.paragraphs
    # Reserve a scarce request for an actual paragraph, not a brief.
    use_brief = not source.card and settings.max_model_calls > 1
    quick = min(len(paragraphs), settings.quick_paragraphs)
    choice, _asked = confirm_plan(
        _plan(settings, path, scope, levels, quick, use_brief=use_brief),
        settings.confirmation, settings.large_batches, context,
    )
    notes = []
    if path.suffix.lower() in _READ_BY_EXTENSION and not from_question:
        notes.append(_WORDS.LINES_OF_TEXT)
    if source.has_child_files:
        notes.append(_WORDS.ONE_FILE_ONLY)
    calls = _ModelCalls(
        context, settings.max_model_calls, settings.max_prompt_characters,
    )
    review = _ModelReview()
    if choice == PLAN_CHOICE_CANCEL:
        notes.append(_WORDS.CANCELLED)
    else:
        if choice == PLAN_CHOICE_QUICK:
            paragraphs, levels = paragraphs[:quick], (LEVEL_GRAMMAR,)
            notes.append(counted(
                quick, _WORDS.QUICK, total=len(scope.paragraphs)))
        review = _review(
            document, paragraphs, levels, glossary, source.card, calls,
            use_brief=use_brief,
        )
        notes += review.notes
    findings = _unique(findings + review.findings)
    if not findings:
        notes.insert(0, _checked_note(document, scope, levels, review))
    if review.dropped:
        notes.append(_dropped_note(review.dropped))

    source.raw.validate()
    # Detect an edit made while the model was reviewing the captured text.
    source.raw.read_bytes(path)
    saved = save_output_file(
        context.project_root,
        ("question_writing_check.md" if from_question else
         f"{path.stem}_writing_check.md"),
        report_markdown(
            document, scope, findings, notes, review.dropped,
            undefined=undefined, from_question=from_question,
        )
        + incomplete_notice(review.failures),
        validate=context.validate_publication,
    ) if findings or undefined or review.failures or review.dropped else None
    counts = Counter(finding.level for finding in findings)
    summary.update({
        "paragraphs": len(scope.paragraphs),
        "levels": list(levels),
        "card": bool(source.card),
        "findings": {level: counts[level] for level in _LEVEL_ORDER},
        "dropped": len(review.dropped),
        "dropped_reasons": dict(Counter(
            _why_kind(item.why) for _, _, item in review.dropped
        )),
        "model_calls": calls.used,
        "model_checks": review.checked,
        "model_attempted_checks": review.attempted,
        "prompt_skipped_checks": review.too_long,
        "brief_skipped_for_prompt_size": review.brief_too_long,
        "max_model_calls": settings.max_model_calls,
        "max_prompt_characters": settings.max_prompt_characters,
        "omitted_model_checks": review.omitted,
        "budget_omitted_checks": review.over_budget,
        "report": saved.as_posix() if saved else None,
    })
    answer, cited = chat_answer(
        document, scope, findings, settings.chat_findings, notes, saved,
        undefined=undefined, from_question=from_question,
    )
    # The paragraphs behind the findings and acronyms shown are the
    # answer's evidence, so a follow-up ("suggest a better phrasing for
    # line 75") can reuse them. Text from the question is not in the file:
    # no evidence.
    evidence = () if from_question else tuple(
        _paragraph_evidence(document, document.paragraphs[index], number)
        for number, index in enumerate(cited, start=1)
    )
    if choice == PLAN_CHOICE_CANCEL:
        completion = "Completed deterministic checks; model work cancelled"
    elif review.checked == review.requested:
        completion = f"Checked {number_of(len(paragraphs), 'paragraph')}"
    else:
        completion = (
            f"Completed {review.checked} of {review.requested} model checks"
        )
    context.done(completion, evidence_count=len(evidence))
    return partial_result(
        ToolResult(answer, evidence, summary), review.failures,
        completed=review.checked > 0,
    )


@dataclass(frozen=True, slots=True)
class _Source:
    """The document to check, with what belongs to its file.

    Attributes
    ----------
    document: Document
        The document, divided into sections and paragraphs.
    text: str
        Its text.
    raw: ToolSourceServices
        Access to the file, to detect a change while the model works.
    card: Mapping[str, str] | None
        Fields of its card, if it has one.

    """

    document: Document
    text: str
    raw: ToolSourceServices
    card: Mapping[str, str] | None

    @property
    def has_child_files(self) -> bool:
        """Return whether a LaTeX file reads other files.

        Returns
        -------
        bool
            True when the prose may stand in files that are not checked.

        """

        return self.document.path.suffix.lower() == ".tex" and bool(
            re.search(r"\\(?:input|include)\s*\{", self.text)
        )


def _read(path: Path, context: ToolContext) -> _Source | None:
    """Read the document that is checked.

    Parameters
    ----------
    path: pathlib.Path
        Its file, among the project's sources.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    _Source | None
        The document, or None when its text cannot be read.

    """

    documents = _document_context(path, context)
    raw = _raw_source(path, context, documents)
    text, read_as, cached_pdf = _source_text(path, raw)
    if raw is None or text is None:
        return None
    document = (_read_pdf_document(cached_pdf) if cached_pdf is not None
                else read_document(read_as, text))
    return _Source(
        Document(path, document.sections, document.paragraphs), text, raw,
        _source_card(path, documents),
    )


def _plan(
    settings: WritingCheckSettings, path: Path, scope: Scope,
    levels: Sequence[str], quick: int, *, use_brief: bool,
) -> ToolPlan:
    """Return the plan of a check, for the user to confirm.

    Parameters
    ----------
    settings: WritingCheckSettings
        The intent's settings.
    path: pathlib.Path
        The document.
    scope: Scope
        The paragraphs to check.
    levels: Sequence[str]
        The checks of each paragraph.
    quick: int
        Paragraphs of the quick version.
    use_brief: bool
        Whether the model describes the document first.

    Returns
    -------
    ToolPlan
        The plan.

    """

    paragraphs = len(scope.paragraphs)
    calls = paragraphs * len(levels) + int(use_brief)
    allowed_calls = min(calls, settings.max_model_calls)
    return ToolPlan(
        tool="writing_check",
        summary=(
            f"Check {number_of(paragraphs, 'paragraph')} of {scope.label} of "
            f"{path.name} for {' and '.join(levels)}, one model call per "
            "paragraph and check"
            + (", plus one to describe the document" if use_brief else "")
            + f"; at most {number_of(settings.max_model_calls, 'model call')}"
            + "."
        ),
        scope=f"{scope.label}; acronyms, terms and spelling checked "
        "without the model.",
        items=paragraphs,
        batches=calls,
        batches_to_run=allowed_calls,
        estimated_seconds=allowed_calls * _call_seconds(),
        quick_items=quick,
        quick_seconds=min(
            quick + int(use_brief), settings.max_model_calls
        ) * _call_seconds(),
        quick_label="Grammar of the first "
        + number_of(quick, "paragraph"),
    )


@dataclass(slots=True)
class _ModelCalls:
    """The calls of one run, within the limits of the settings.

    Attributes
    ----------
    context: ToolContext
        KíLín's services.
    most: int
        Most calls.
    longest_prompt: int
        Most characters of a prompt with its instructions.
    used: int, optional
        Calls made so far. Defaults to 0.
    too_long: int, optional
        Prompts that were not sent because they were too long. Defaults to
        0.

    """

    context: ToolContext
    most: int
    longest_prompt: int
    used: int = 0
    too_long: int = 0

    def ask(self, system: str, prompt: str, tokens: int | None) -> str:
        """Ask the answering model, unless a limit is reached.

        Parameters
        ----------
        system: str
            Instructions.
        prompt: str
            Prompt.
        tokens: int | None
            Most tokens of the reply, or None for the session's limit.

        Returns
        -------
        str
            The reply.

        Raises
        ------
        ValueError
            If the prompt is too long.
        RuntimeError
            If all calls are used.

        """

        message = _prompt_limit_message(system, prompt, self.longest_prompt)
        if message:
            self.too_long += 1
            raise ValueError(message)
        if self.used >= self.most:
            raise RuntimeError("writing_check model-call budget exhausted")
        self.used += 1
        return self.context.ask_model(system, prompt, tokens)


@dataclass(slots=True)
class _ModelReview:
    """What the model found, and what it did not check.

    Attributes
    ----------
    findings: list[Finding]
        Its findings, checked by code.
    dropped: list[tuple[int, str, Dropped]]
        Suggestions that the code refused: line, check and suggestion.
    failures: list[dict[str, object]]
        Checks that were not completed.
    notes: list[str]
        What the answer says about the reading.
    requested: int
        Checks to make: each paragraph for each level.
    attempted: int
        Checks for which the model was asked.
    checked: int
        Checks that were completed.
    too_long: int
        Checks left out because the paragraph made a prompt too long.
    brief_too_long: bool
        Whether the description of the document was left out for the same
        reason.

    """

    findings: list[Finding] = field(default_factory=list)
    dropped: list[tuple[int, str, Dropped]] = field(default_factory=list)
    failures: list[dict[str, object]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    requested: int = 0
    attempted: int = 0
    checked: int = 0
    too_long: int = 0
    brief_too_long: bool = False

    @property
    def omitted(self) -> int:
        """Return the number of checks that were not attempted.

        Returns
        -------
        int
            Checks without a call.

        """

        return self.requested - self.attempted

    @property
    def over_budget(self) -> int:
        """Return the number of checks beyond the limit of calls.

        Returns
        -------
        int
            Checks that were left out, but not for a long prompt.

        """

        return max(0, self.omitted - self.too_long)


def _review(
    document: Document, paragraphs: Sequence[int], levels: Sequence[str],
    glossary: Glossary, card: Mapping[str, str] | None, calls: _ModelCalls,
    *, use_brief: bool,
) -> _ModelReview:
    """Let the model check the paragraphs one by one.

    Parameters
    ----------
    document: Document
        The document.
    paragraphs: Sequence[int]
        Positions of the paragraphs to check.
    levels: Sequence[str]
        The checks of each paragraph.
    glossary: Glossary
        Acronyms and terms of the document.
    card: Mapping[str, str] | None
        Fields of its card, if it has one.
    calls: _ModelCalls
        The calls that are left.
    use_brief: bool
        Whether the model describes the document first.

    Returns
    -------
    _ModelReview
        Findings, and what was not checked.

    """

    context = calls.context
    review = _ModelReview(requested=len(paragraphs) * len(levels))
    brief = ""
    if use_brief:
        context.progress("Describing the document")
        brief = document_brief(document, calls.ask)
        review.brief_too_long = calls.too_long > 0
        if review.brief_too_long:
            review.notes.append(_WORDS.NO_DESCRIPTION)
    about = document_context(card, brief, glossary)
    for position, index in enumerate(paragraphs, start=1):
        for level in levels:
            if calls.used >= calls.most:
                break
            context.progress(
                f"Checking {level} of paragraph {position} of "
                f"{len(paragraphs)}"
            )
            used, too_long = calls.used, calls.too_long
            kept, rejected, failure = review_paragraph(
                level, document, index, about, glossary, calls.ask,
            )
            if calls.used > used:
                review.attempted += 1
                if not failure:
                    review.checked += 1
            elif calls.too_long > too_long:
                review.too_long += 1
            review.findings += kept
            line = document.paragraphs[index].start_line
            review.dropped += [(line, level, item) for item in rejected]
            if failure:
                review.failures.append({
                    "item": _WORDS.ITEM.format(
                        line=line, level=_WORDS.LEVELS[level]),
                    "message": failure,
                    "reason": ("prompt_limit" if calls.too_long > too_long
                               else "model_result"),
                })
    if review.too_long:
        review.notes.append(
            counted(review.too_long, _WORDS.PROMPTS_TOO_LONG)
        )
    if review.over_budget:
        message = counted(
            review.over_budget, _WORDS.TOO_MANY_CALLS, limit=calls.most
        )
        review.notes.append(message)
        review.failures.append({
            "item": _WORDS.NOT_CHECKED,
            "message": message,
            "reason": "model_budget",
        })
    return review


def _checked_note(
    document: Document, scope: Scope, levels: Sequence[str],
    review: _ModelReview,
) -> str:
    """Return what was checked, for an answer without findings.

    "No findings" must not read as if nothing had been checked.

    Parameters
    ----------
    document: Document
        The document.
    scope: Scope
        The paragraphs to check.
    levels: Sequence[str]
        The checks of each paragraph.
    review: _ModelReview
        What the model checked.

    Returns
    -------
    str
        Numbers of paragraphs and words, and whether the model or only the
        rules checked them.

    """

    words = sum(
        len(document.paragraphs[index].text.split())
        for index in scope.paragraphs
    )
    what = _WORDS.BY_RULES
    if review.checked and review.checked == review.requested:
        what = _WORDS.BY_MODEL.format(levels=f" {_COMMON.AND} ".join(
            _WORDS.LEVELS[level] for level in levels), rules=what)
    return counted(
        len(scope.paragraphs), _WORDS.CHECKED, words=words, what=what)


def _rewrite(
    settings: WritingCheckSettings,
    request: ToolRequest,
    context: ToolContext,
    line: int,
    summary: dict[str, object],
) -> ToolResult:
    """Rewrite the sentence or paragraph at a line, as a follow-up.

    Parameters
    ----------
    settings: WritingCheckSettings
        Resource limits for the rewrite model request.
    request: ToolRequest
        The question, naming the line, and the earlier turns.
    context: ToolContext
        Tool services.
    line: int
        The line the question names.
    summary: dict[str, object]
        The result summary, filled in here.

    Returns
    -------
    ToolResult
        Two or three checked rewrites of the finding's whole sentence (or
        of the paragraph at the line), with the paragraph as evidence; or
        why there is none.

    """

    decision = resolve_tool_documents(
        request, context, SourcePolicy(purpose="lookup"), route=False,
    )
    if not decision.resolved:
        record_resolution(context, decision)
        context.done("No document chosen", evidence_count=0)
        return ToolResult(decision.message(), (), summary)
    findings: list[ShownFinding] = []
    path = None
    for turn in request.earlier:
        shown = shown_findings(turn.answer)
        if shown or _WORDS.CHECK_ANSWER.rstrip() in turn.answer:
            findings = shown
            paths = tuple(dict.fromkeys(turn.paths))
            path = paths[0] if len(paths) == 1 else None
            break
    if decision.paths and decision.paths != (path,):
        # Another document than the one that was checked, or several.
        path = decision.paths[0] if len(decision.paths) == 1 else None
        findings = []
    if path is None:
        chosen = _choose_physical(
            request, context,
            question="In which document should I rewrite the line?",
            example=f"rephrase line {line} of draft.tex",
        )
        if isinstance(chosen, str):
            context.done("No document chosen", evidence_count=0)
            return ToolResult(chosen, (), summary)
        path = chosen[0]
    # A file of an earlier turn may no longer be selected.
    view, _, _ = discover_documents(context, SourcePolicy(purpose="lookup"))
    if path.as_posix() not in {p.as_posix() for p in view.targets}:
        negative = DocumentResolution("unavailable", (path,),
                                      _TEXTS.NOT_SELECTED.format(names=path))
        record_resolution(context, negative)
        context.done("No document chosen", evidence_count=0)
        return ToolResult(negative.message(), (), summary)
    record_resolution(context, DocumentResolution(
        "restricted", (path,), "writing-check operand",
    ))
    summary.update({"document": path.as_posix(), "rewrite_line": line})
    source = _read(path, context)
    if source is None:
        context.done("Document not readable", evidence_count=0)
        return ToolResult(
            _WORDS.NOT_READABLE.format(name=path.name), (), summary,
        )
    document = source.document
    target = target_text(document, line, findings, request.question)
    if target is None:
        context.done("No prose at the line", evidence_count=0)
        return ToolResult(
            _WORDS.NO_PROSE_AT.format(line=line, name=path.name),
            (), summary,
        )
    index, original, finding = target
    paragraph = document.paragraphs[index]
    _, _, glossary = check_document(document)
    about = document_context(source.card, "", glossary)
    context.progress(f"Rewriting line {line}")
    system, prompt = rewrite_prompt(original, paragraph.text, about, finding)
    # A rewrite is new text for the user, unlike the findings of a check.
    system = context.instruct(system)
    message = _prompt_limit_message(
        system, prompt, settings.max_prompt_characters
    )
    summary["max_prompt_characters"] = settings.max_prompt_characters
    if message:
        summary.update({
            "model_calls": 0,
            "status": "incomplete",
            "reason": "prompt_limit",
        })
        context.done("Rewrite skipped: prompt too long", evidence_count=0)
        return ToolResult(_WORDS.CANNOT_REWRITE.format(line=line, why=message),
                          (), summary)
    summary["model_calls"] = 1
    try:
        reply = context.ask_model(system, prompt, None)
    except Exception as error:  # Reported in the answer, not fatal.
        reply = ""
        summary["failure"] = str(error)
        summary["status"] = "incomplete"
    kept, dropped = [], []
    for option in parse_options(reply):
        why = option_rejection(original, option, paragraph.text, glossary)
        (dropped if why else kept).append((option, why))
    summary.update({"rewrites": len(kept), "dropped": len(dropped)})
    title = (_WORDS.REWRITING_TEXT if path.suffix.lower() in
             _READ_BY_EXTENSION else _WORDS.REWRITING)
    lines = [
        title.format(line=line, name=path.name), "",
        f"{_WORDS.OLD_TEXT.format(text=original)} [1]", "",
    ]
    if kept:
        lines += [f"{number}. “{option}”"
                  for number, (option, _) in enumerate(kept, start=1)]
    elif summary.get("failure"):
        lines.append(_WORDS.NO_CALL)
    else:
        lines.append(
            _WORDS.NONE_SAFE
            if dropped else _WORDS.NO_REWRITE
        )
    for option, why in dropped:
        note = _WORDS.DROPPED_REWRITE.format(text=option, why=why)
        lines += ["", f"*{note}*"]
    if kept:
        lines += ["", f"*{_WORDS.VERIFY_REWRITE}*"]
    if summary.get("failure"):
        completion = f"Rewrite failed at line {line}"
    elif kept:
        completion = (
            f"Proposed {number_of(len(kept), 'rewrite')} for line {line}"
        )
    else:
        completion = f"No acceptable rewrite for line {line}"
    source.raw.validate()
    source.raw.read_bytes(path)
    context.done(completion, evidence_count=1)
    evidence = (_paragraph_evidence(document, paragraph, 1),)
    return ToolResult("\n".join(lines), evidence, summary)


def _paragraph_evidence(
    document: Document, paragraph: Paragraph, citation: int,
) -> dict[str, object]:
    """Return a paragraph as evidence of the answer.

    Parameters
    ----------
    document: Document
        The document.
    paragraph: Paragraph
        The paragraph.
    citation: int
        Its citation number in the answer, from one.

    Returns
    -------
    dict[str, object]
        The paragraph as written, with its lines and the heading above it,
        marked as text of the file or as extracted text. A paragraph of a
        PDF has its page and the lines on this page instead.

    """

    kind = (
        _EXTRACTED_TEXT_KIND
        if document.path.suffix.lower() in _READ_BY_EXTENSION
        else _RAW_TEXT_KIND
    )
    result: dict[str, object] = {
        "citation": citation, "path": document.path,
        "start_line": paragraph.start_line, "end_line": paragraph.end_line,
        "symbol": None, "text": paragraph.source, "cell": None,
        "kind": kind,
    }
    if paragraph.pdf_extraction is not None:
        page = paragraph.pdf_extraction
        result.update({
            "kind": "pdf_page", "page": page.page,
            "section": f"Page {page.page}", "pdf_extraction": page,
            "start_line": paragraph.start_line - paragraph.page_line_offset,
            "end_line": paragraph.end_line - paragraph.page_line_offset,
        })
    elif paragraph.section is not None:
        heading = document.sections[paragraph.section]
        result["section"] = heading.title
    return result


def _choose_physical(
    request: ToolRequest, context: ToolContext, *,
    question: str = "Which document should I check?",
    example: str = "check the grammar and style of draft.tex",
) -> tuple[Path, str] | str:
    """Choose the file to check, without the files linked to it.

    Parameters
    ----------
    request: ToolRequest
        The question, with the earlier turns it points back to.
    context: ToolContext
        KíLín's services.
    question: str, optional
        What to ask when several files are meant. Defaults to the question
        for a check.
    example: str, optional
        A request that names one file, for the answer when none was chosen.
        Defaults to one for a check.

    Returns
    -------
    tuple[pathlib.Path, str] | str
        The file and why it was chosen, or the answer when none was. Every
        selected file can be named, also a supplement or an old version.

    """

    policy = SourcePolicy(purpose="lookup")
    decision = resolve_tool_documents(request, context, policy)
    if decision.status == "restricted" and len(decision.paths) == 1:
        record_resolution(context, decision)
        return decision.paths[0], decision.reason
    if not decision.resolved and decision.status != "ambiguous":
        record_resolution(context, decision)
        return decision.message()
    return choose_document(
        request, context, question=question, example=example,
        prefer=(".tex", ".md", ".docx", ".txt"),
        policy=policy, allow_unindexed=True, decision=decision,
    )


def _document_context(path: Path, context: ToolContext) -> ToolSourceServices:
    """Return the services that give the source card of a file.

    Parameters
    ----------
    path: pathlib.Path
        The file.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolSourceServices
        Services for this file as a document of its own; when it is none,
        such as a supplement, services for the file alone.

    """

    policy = SourcePolicy()
    view, _, _ = discover_documents(context, policy)
    if path.as_posix() not in {p.as_posix() for p in view.targets}:
        policy = SourcePolicy(purpose="lookup")
    return require_source_services(
        context, policy, SourceScope("restricted", (path,)),
    )


def _raw_source(
    path: Path, context: ToolContext, documents: ToolSourceServices,
) -> ToolSourceServices | None:
    """Return the services that give the content of a file.

    Parameters
    ----------
    path: pathlib.Path
        The file; one of an earlier turn may be gone.
    context: ToolContext
        KíLín's services.
    documents: ToolSourceServices
        Services that know the selected files.

    Returns
    -------
    ToolSourceServices | None
        Services for this file, or None when it is no longer selected.

    """

    if path.as_posix() not in {
        item.as_posix()
        for item in documents.view.operation.inventory.selected
    }:
        return None
    return require_source_services(
        context, SourcePolicy(purpose="raw"),
        SourceScope("restricted", (path,)),
    )


def _source_card(
    path: Path, documents: ToolSourceServices,
) -> Mapping[str, str] | None:
    """Return the source card of the checked document.

    Parameters
    ----------
    path: pathlib.Path
        The document.
    documents: ToolSourceServices
        Services for its card (``_document_context``).

    Returns
    -------
    Mapping[str, str] | None
        The fields of the card; None without one, and for a file that is no
        document of its own.

    """

    if path.as_posix() not in {
        p.as_posix() for p in documents.view.candidates
    }:
        return None
    return documents.card(path)


def _source_text(
    path: Path, services: ToolSourceServices | None,
) -> tuple[str | None, Path, SourceFile | None]:
    """Return the text of a file, and how it is divided into paragraphs.

    Parameters
    ----------
    path: pathlib.Path
        The file.
    services: ToolSourceServices | None
        Services that give its content, or None when it is not selected.

    Returns
    -------
    tuple[str | None, pathlib.Path, SourceFile | None]
        The text, or None when it cannot be read; a path whose suffix tells
        how to read it (``read_document``); and for a PDF, its text as it was
        indexed, with its pages, when KíLín has it.

    """

    if services is None:
        return None, path, None
    suffix = path.suffix.lower()
    if suffix == ".pdf" and services.read_pdf_text is not None:
        if any(item.path.as_posix() == path.as_posix()
               and item.reason == "raw_unavailable"
               for item in services.view.unavailable):
            return None, path, None
        cached = services.read_pdf_text(path)
        if cached is not None:
            return cached.text, path.with_suffix(".txt"), cached
    data = optional_source_bytes(services, path)
    if data is None:
        return None, path, None
    if suffix not in _READ_BY_EXTENSION:
        text = data.decode("utf-8", errors="replace")
        return (text.replace("\r\n", "\n").replace("\r", "\n"),
                path, None)
    try:
        reader = importlib.import_module(
            f"kilin.sources.extensions.sources_{suffix[1:]}"
        )
        # The readers of source files open a path. They get a copy of the
        # content that was checked, because the file itself can change.
        with TemporaryDirectory() as folder:
            file = Path(folder) / path.name
            file.write_bytes(data)
            text = authors_text(reader.read_source_file(file, path).text)
    except (OSError, ValueError, ImportError):
        return None, path, None
    kind = ".md" if suffix in _MARKDOWN_AFTER_READING else ".txt"
    return text, path.with_suffix(kind), None


def _scope(
    question: str, document: Document, context: ToolContext
) -> Scope | str:
    """Return the part to check, asking the user when it is unclear.

    Parameters
    ----------
    question: str
        The question.
    document: Document
        The document.
    context: ToolContext
        Tool services, for asking the user.

    Returns
    -------
    Scope | str
        The part to check; or, when the question names a part the
        document does not have and nobody can be asked or the user
        cancels, a message listing the headings (or, when it has none,
        how to quote the text or give its lines).

    """

    found = choose_scope(question, document)
    if isinstance(found, Scope):
        return found
    options = (*found.headings, _WORDS.WHOLE_DOCUMENT)
    if context.choose is not None and found.headings:
        # Shown on the page before waiting, as every tool's choice is.
        picked = ask_choice(
            f"{found.message} Which part should I check?", options, context,
        )
        if picked is not None and 0 <= picked < len(options):
            if options[picked] == _WORDS.WHOLE_DOCUMENT:
                return Scope(tuple(range(len(document.paragraphs))),
                             _WORDS.ALL_OF_IT)
            names = [f"{s.number} {s.title}".strip()
                     for s in document.sections]
            return section_scope(names.index(options[picked]), document)
    if not found.headings:
        text = _WORDS.GIVE_LINES.format(name=document.path.name)
    else:
        text = _WORDS.NAME_HEADING.format(
            name=document.path.name, headings="; ".join(found.headings),
            example=_example(found.headings))
    return f"{found.message} {text}"


def _example(headings: Sequence[str]) -> str:
    """Return a heading to show in an example question.

    Parameters
    ----------
    headings: Sequence[str]
        The document's headings.

    Returns
    -------
    str
        The first heading's number, else its title, else "2".

    """

    if not headings:
        return "2"
    first = headings[0]
    number = first.split(" ", 1)[0]
    return number if number[:1].isdigit() else f"“{first}”"


def _levels(level: str, question: str) -> tuple[str, ...]:
    """Return the model checks to run.

    Parameters
    ----------
    level: str
        The ``level`` setting.
    question: str
        The question.

    Returns
    -------
    tuple[str, ...]
        Grammar and style for ``all``; grammar, and style when the
        question asks about style, wording, clarity or concision, for
        ``auto``; otherwise the one level.

    """

    if level == "all" or (
            level == "auto" and _WORDS.ASKS_STYLE.search(question)):
        return LEVEL_GRAMMAR, LEVEL_STYLE
    if level == "auto":
        return (LEVEL_GRAMMAR,)
    return (level,)


def _why_kind(why: str) -> str:
    """Return the kind of reason a suggestion was dropped.

    Parameters
    ----------
    why: str
        The reason (``rejection``).

    Returns
    -------
    str
        A short name for counting: "context quoted", "words not found",
        "no change", "numbers changed", "citations changed", "negations
        changed", "hedges changed", "claim terms changed", "words left out"
        or "terms changed".

    """

    return next((kind for kind, reason in _WORDS.REASONS.items()
                 if why == reason), "terms changed")


def _dropped_note(dropped: Sequence[tuple[int, str, Dropped]]) -> str:
    """Return the note on dropped suggestions, with counts per reason.

    Parameters
    ----------
    dropped: Sequence[tuple[int, str, Dropped]]
        Each dropped suggestion with its paragraph's line and its level.

    Returns
    -------
    str
        "15 suggested changes were dropped (8 context quoted, 5 no change,
        2 numbers changed); the others are listed in the report." Drops
        that only quote the context or change nothing are counted, not
        listed.

    """

    kinds = Counter(_why_kind(item.why) for _, _, item in dropped)
    reasons = ", ".join(
        f"{count} {_WORDS.KINDS[kind]}" for kind, count in kinds.most_common()
    )
    listed = any(
        _why_kind(item.why) not in _UNLISTED_DROPS for _, _, item in dropped
    )
    where = _WORDS.OTHERS_LISTED if listed and any(
        _why_kind(item.why) in _UNLISTED_DROPS for _, _, item in dropped
    ) else (_WORDS.ALL_LISTED if listed else "")
    return counted(len(dropped), _WORDS.DROPPED, reasons=reasons) + (
        f"; {where}." if where else ".")


def _call_seconds() -> float:
    """Return the estimated time of one paragraph call, in seconds.

    Returns
    -------
    float
        A planning estimate, not a limit.

    """

    return _config.SPEED.seconds(
        _config.PROMPT_OVERHEAD_TOKENS, _config.REPLY_TOKENS
    )


def _unique(findings: Sequence[Finding]) -> list[Finding]:
    """Return findings in reading order, without repeats.

    Parameters
    ----------
    findings: Sequence[Finding]
        Findings from the code checks and the model.

    Returns
    -------
    list[Finding]
        One finding per paragraph, words and suggestion (case ignored),
        the first kept, sorted by paragraph, line and position.

    """

    seen = set()
    kept = []
    for finding in findings:
        key = (finding.paragraph, finding.original.casefold(),
               finding.suggestion.casefold())
        if key in seen:
            continue
        seen.add(key)
        kept.append(finding)
    kept.sort(key=lambda f: (f.paragraph, f.line, f.offset))
    return kept


def _section_name(document: Document, finding: Finding) -> str:
    """Return the heading a finding falls under.

    Parameters
    ----------
    document: Document
        The document.
    finding: Finding
        A finding.

    Returns
    -------
    str
        "2.1 Data" or the title alone; "Before the first heading" when
        the paragraph has no section.

    """

    index = document.paragraphs[finding.paragraph].section
    if index is None:
        return _WORDS.BEFORE_HEADINGS if document.sections else ""
    section = document.sections[index]
    return f"{section.number} {section.title}".strip()


def _counts(findings: Sequence[Finding]) -> str:
    """Return the number of findings per level, as words.

    Parameters
    ----------
    findings: Sequence[Finding]
        The findings.

    Returns
    -------
    str
        "3 grammar, 2 consistency, 5 style findings", or "No findings".

    """

    counts = Counter(finding.level for finding in findings)
    parts = [f"{counts[level]} {_WORDS.LEVELS[level]}"
             for level in _LEVEL_ORDER if counts[level]]
    if not parts:
        return _WORDS.NO_FINDINGS
    return counted(len(findings), _WORDS.FINDINGS, counts=", ".join(parts))


def _cell(text: str) -> str:
    """Return text safe in a Markdown table cell.

    Parameters
    ----------
    text: str
        Any text.

    Returns
    -------
    str
        The text on one line, with ``|`` escaped.

    """

    return " ".join(text.split()).replace("|", "\\|")


def _by_sentence(
    undefined: Sequence[UndefinedAcronym],
) -> list[tuple[UndefinedAcronym, str, str]]:
    """Return acronyms without a definition, those of a sentence together.

    Parameters
    ----------
    undefined: Sequence[UndefinedAcronym]
        The acronyms, in document order.

    Returns
    -------
    list[tuple[UndefinedAcronym, str, str]]
        For each sentence its first acronym; all of them in words ("TE,
        FOV"); and the sentence cut to the words around them.

    """

    found = []
    for _, group in groupby(
        undefined, key=lambda one: (one.paragraph, one.sentence)
    ):
        acronyms = list(group)
        near = {
            one.word + step for one in acronyms
            for step in range(-_WORDS_AROUND, _WORDS_AROUND + 1)
        }
        shown: list[str] = []
        for position, word in enumerate(acronyms[0].sentence.split()):
            if position in near:
                shown.append(word)
            elif shown[-1:] != ["…"]:
                shown.append("…")
        found.append((acronyms[0], ", ".join(one.short for one in acronyms),
                      " ".join(shown)))
    return found


def _place(document: Document, line: int, *, from_question: bool) -> str:
    """Return how an answer names a line.

    Parameters
    ----------
    document: Document
        The document.
    line: int
        The line.
    from_question: bool
        Whether the text came from the question, where lines have no number.

    Returns
    -------
    str
        "line 12", "extracted-text line 12" or "question text".

    """

    if from_question:
        return _WORDS.IN_QUESTION
    extracted = document.path.suffix.lower() in _READ_BY_EXTENSION
    return (
        _WORDS.EXTRACTED_LINE if extracted else _WORDS.ONE_LINE
    ).format(number=line)


def report_markdown(
    document: Document,
    scope: Scope,
    findings: Sequence[Finding],
    notes: Sequence[str],
    dropped: Sequence[tuple[int, str, Dropped]] = (),
    *,
    undefined: Sequence[UndefinedAcronym] = (),
    from_question: bool = False,
) -> str:
    """Return the full report, to save as Markdown.

    Parameters
    ----------
    document: Document
        The document.
    scope: Scope
        The part checked.
    findings: Sequence[Finding]
        Every finding, in reading order.
    notes: Sequence[str]
        Notes on how the check ran.
    dropped: Sequence[tuple[int, str, Dropped]], optional
        Suggestions the model made that were not kept, each with its
        paragraph's first line and its level; those quoting the context
        or changing nothing are not listed. Defaults to ``()``.
    undefined: Sequence[UndefinedAcronym], optional
        Every acronym without a definition, in reading order. Defaults to
        ``()``.
    from_question: bool, optional
        Whether this text was provided in the question, rather than read
        from the document. Defaults to False.

    Returns
    -------
    str
        A title, the part and the counts, the notes, one table per
        section (line, level, original, suggestion, reason), a table of the
        acronyms without a definition with their sentences, and one of the
        dropped suggestions with why each was dropped.

    """

    lines = [
        (_WORDS.REPORT_OF_TEXT if from_question
         else _WORDS.REPORT_OF_FILE.format(name=document.path.name)), "",
        _WORDS.PART_CHECKED.format(
            part=scope.label, findings=_counts(findings)), "",
    ]
    lines += [f"*{note}*" for note in notes]
    place = _WORDS.PLACES[
        "question" if from_question else "extracted"
        if document.path.suffix.lower() in _READ_BY_EXTENSION else "file"]
    current = None
    for finding in findings:
        name = _section_name(document, finding)
        if name != current:
            current = name
            lines += [
                "", f"## {name or _WORDS.ALL_FINDINGS}", "",
                f"| {place} | {_WORDS.COLUMNS} |",
                "| ---: | --- | --- | --- | --- |",
            ]
        lines.append(
            f"| {finding.line} | {_WORDS.LEVELS[finding.level]} | "
            f"{_cell(finding.original)} | "
            f"{_cell(finding.suggestion) or '—'} | "
            f"{_cell(finding.reason)} |"
        )
    if undefined:
        lines += [
            "", f"## {_WORDS.UNDEFINED}", "",
            counted(len(undefined), _WORDS.MAYBE_NAMES), "",
            f"| {place} | {_WORDS.UNDEFINED_COLUMNS} |",
            "| ---: | --- | --- |",
        ]
        lines += [
            f"| {first.line} | {names} | {_cell(first.sentence)} |"
            for first, names, _ in _by_sentence(undefined)
        ]
    dropped = [
        entry for entry in dropped
        if _why_kind(entry[2].why) not in _UNLISTED_DROPS
    ]
    if dropped:
        lines += [
            "", f"## {_WORDS.DROPPED_TITLE}", "", _WORDS.DROPPED_TEXT, "",
            f"| {place} | {_WORDS.DROPPED_COLUMNS} |",
            "| ---: | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {line} | {_WORDS.LEVELS[level]} | {_cell(item.original)} | "
            f"{_cell(item.suggestion) or '—'} | {_cell(item.why)} |"
            for line, level, item in dropped
        ]
    return "\n".join(lines) + "\n"


def chat_answer(
    document: Document,
    scope: Scope,
    findings: Sequence[Finding],
    limit: int,
    notes: Sequence[str],
    saved: Path | None,
    *,
    undefined: Sequence[UndefinedAcronym] = (),
    from_question: bool = False,
) -> tuple[str, tuple[int, ...]]:
    """Return the chat answer and the paragraphs it cites.

    Parameters
    ----------
    document: Document
        The document.
    scope: Scope
        The part checked.
    findings: Sequence[Finding]
        Every finding, in reading order.
    limit: int
        Findings to show; the rest are counted.
    notes: Sequence[str]
        Notes on how the check ran.
    saved: pathlib.Path | None
        The saved report, if any.
    undefined: Sequence[UndefinedAcronym], optional
        Every acronym without a definition, in reading order. Defaults to
        ``()``.
    from_question: bool, optional
        True when the text came from the user question, not the source.
        Defaults to False.

    Returns
    -------
    tuple[str, tuple[int, ...]]
        Markdown: the part and counts, then up to ``limit`` findings under
        their section headings ("line 12 · grammar: “a” → “b” (reason)
        [1]", the number citing the finding's paragraph), the first acronyms
        without a definition ("line 14 · ROV: “the ROV was lost” [2]"), the
        notes, and where the full report is; and the cited paragraphs'
        indices, in citation order.

    """

    listed = undefined[:_ACRONYMS_SHOWN]
    cited = () if from_question else tuple(dict.fromkeys(
        shown.paragraph for shown in (*findings[:limit], *listed)
    ))
    citations = {
        index: f" [{number}]" for number, index in enumerate(cited, start=1)
    }
    lines = [
        (_WORDS.CHECK_OF_TEXT if from_question else
         _WORDS.CHECK_OF_FILE.format(name=document.path.name))
        + f" ({scope.label})", "",
        f"{_counts(findings)}.",
    ]
    current = None
    for finding in findings[:limit]:
        name = _section_name(document, finding)
        if name != current:
            current = name
            lines += ["", f"**{name}**" if name else ""]
        change = f"“{finding.original}”"
        if finding.suggestion:
            change += f" → “{finding.suggestion}”"
        place = _place(document, finding.line, from_question=from_question)
        lines.append(
            f"- {place} · {_WORDS.LEVELS[finding.level]}: {change} "
            f"({finding.reason.rstrip('.')})"
            f"{citations.get(finding.paragraph, '')}"
        )
    hidden = len(findings) - min(len(findings), limit)
    if hidden:
        lines += ["", f"*{_WORDS.MORE.format(number=hidden)}*"]
    if listed:
        advice = counted(len(undefined), _WORDS.MAYBE_NAMES)
        lines += ["", f"**{_WORDS.UNDEFINED}.** {advice}"]
    for first, names, words in _by_sentence(listed):
        place = _place(document, first.line, from_question=from_question)
        words = _NUMBERED.sub(r"(\1)", words)
        lines.append(f"- {place} · {names}: “{words}”"
                     f"{citations.get(first.paragraph, '')}")
    if len(undefined) > len(listed):
        more = _WORDS.MORE.format(number=len(undefined) - len(listed))
        lines += ["", f"*{more}*"]
    for note in notes:
        lines += ["", f"*{note}*"]
    if findings:
        lines += ["", f"*{_WORDS.VERIFY}*"]
    if saved is not None:
        lines += ["", _WORDS.SAVED.format(name=saved.name)]
    return "\n".join(lines), cited
