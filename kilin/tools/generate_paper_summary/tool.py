"""Tool ``generate_paper_summary``: turn one paper into a templated report.

The tool turns one paper into a report that follows a Markdown template
from ``report_template``, such as ``research_briefing`` (the one-page
Research Briefing format of Nature-family journals), and saves it in the
project's ``outputs/`` folder. Templates live in the project's
``templates/generate_paper_summary/`` folder, which receives the required
templates on creation; the question picks one by title or name, and the
intent's default applies otherwise. It is KíLín's reference example of a
custom tool (see tutorial 190): it composes existing capabilities instead
of re-implementing them.

1. Choose the paper: a file in ``outputs/`` the question names by its
   file name or path, the only ``outputs/`` file for "my paper"
   without a named source, the sole saved PDF for "this PDF" when no
   sources are indexed, or else the indexed source
   ``choose_document`` picks (asking the user when unclear). Reports KíLín
   saved in ``outputs/`` are never taken for a paper the question names
   only by its source's name.
2. Show the plan when the confirmation setting asks for it; a paper is
   never guessed.
3. Read it in parts: the shared note-taking service writes notes with passage
   numbers, because a whole paper is too long for one small-model prompt.
4. Write the headline and each section in separate calls; Python
   assembles the headings, so sections cannot go missing or out of order.
   The citation and the reference items are copied by code: the model
   only chooses which reference entries fit, by number.
5. Check each piece against its limit (``section_problem``) and its numbers
   against the document (``numbers_problem``), and ask the model to fix
   exactly that problem; a rewrite that is too long is cut back to its
   limit. Then check the whole report (``check_report``).
6. Save it to ``outputs/<paper>_summary.md`` (never overwriting a file),
   where it is never indexed, and to a PDF next to it when the caller
   provides a PDF writer.

A template or paper that cannot be read gives an answer saying so, without
model calls. Problems that remain after the allowed fixes are recorded in
the result summary and the trace. With complete reading coverage and
successful synthesis, a report with length violations, numbers that the
document does not contain, or explicitly marked unavailable reference sections
may be saved with user approval and visible warnings.
Except for the numbers, the checks verify structure and length, not truth: the
model can still misstate what the paper says. The citation uses PDF or Word
metadata and the opening passages; without a metadata title it names the file.
Reference entries are found with layout rules, so an unusual layout can split
or join entries wrongly, but every entry is the paper's own text.

Key Features
------------

- **Template-driven**

    Sections, limits, and guidance come from Markdown templates.

- **Nothing bibliographic is invented**

    The citation comes from the file's metadata, and references are copied
    from the paper's own list.

- **Checked, then fixed per piece**

    Each piece gets a fixed number of targeted fixes; there is no
    open-ended loop.

- **No numbers from elsewhere**

    A section with a number that the document does not contain is sent for
    fixing. If the number stays, the user is asked before the report is
    saved, and the report names it.

- **Planned before running**

    The user sees the scope and the estimated time, and can continue, run
    a quick version on the first part, or cancel.

Module Structure
----------------

- ``SummarySettings``

    Settings of ``generate_paper_summary`` in a project type.

- ``parse_settings``

    Validate the settings from a project type.

- ``_choose_paper``

    Choose the paper and its authorized reading group.

- ``choose_template``

    Pick the template a question asks for, or ask which.

- ``TEMPLATE_CHOOSE``, ``routing`` and ``templates_answer``

    The setting value that lets any project template be used, the cues
    and router description built from the project's templates, and the
    answer listing them.

- ``paper_citation``

    Write a paper's citation from its metadata and first page.

- ``paper_beginning``

    Return the start of a paper, where title and authors are printed.

- ``REFERENCE_LAYOUT``

    This tool's thresholds for the shared reference-entry extractor
    (``kilin.tools._shared.references``).

- ``headline_prompt``

    Return the prompts that write a template's headline.

- ``section_prompt``

    Return the prompts that write one section from reading notes.

- ``references_prompt``

    Return the prompts that choose reference entries, by number only.

- ``fix_prompt``

    Return the prompts that fix one section's length, form or numbers.

- ``numbers_problem``

    Name the numbers of a section that the document does not contain.

- ``summary_file_text``

    Return the summary as saved: citations removed, source stated.

- ``run``

    Summarize one paper with a template and save it to ``outputs/``.

Private helpers write, fix, trim, and assemble the pieces of the report;
they are not part of the public API.

Examples
--------
>>> from kilin.tools.generate_paper_summary import (
...     choose_template,
...     parse_settings,
... )
>>> from kilin.tools.generate_paper_summary import SHIPPED_TEMPLATES_DIR
>>> settings = parse_settings({"repair_attempts": 2}, "paper_summary")
>>> template = choose_template(
...     "make a research briefing of it",
...     SHIPPED_TEMPLATES_DIR,
...     settings.template,
... )
>>> template.title
'Research Briefing'

"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from io import BytesIO
from pathlib import Path
import re
from time import perf_counter
from typing import Final

from kilin.languages import MESSAGES
from kilin.tools._shared.model_results import (
    incomplete_notice,
    partial_result,
)
from kilin._model_completion import IncompleteModelResponse
from kilin._evidence_provenance import _chunk_evidence
from kilin.chunking import Chunk
from kilin.source_views import SourceViewConflict
from kilin.retrievals.document_reading import (
    estimate_tokens,
    named_paths,
)
from kilin.tools._shared.document_notes import (
    NOTHING,
    take_notes,
)
from kilin._document_resolution import resolve_documents
from kilin.tools._shared.search_sources import discover_documents
from kilin.tools._shared.group_reading import (
    GroupReading, choose_group, reading_policy,
)
from kilin.tools import (
    SourcePolicy, check_source_ids,
)
from kilin.tools._shared.source_access import optional_source_bytes
from kilin.tools._shared.citations import inspect_citations
from kilin.tools._shared.references import (
    ReferenceLayout,
    reference_entries,
)
from kilin.tools import (
    ToolContext,
    ToolRequest,
    ToolResult,
    ToolRouting,
    check_choice,
    check_int,
    reject_unknown,
)
from kilin.tools._shared.outputs import (
    OUTPUTS_FOLDER,
    load_output,
    output_files,
    publish_output_file,
    save_output_file,
    staged_output_file,
)
from kilin.tools import (
    CONFIRMATION_ALWAYS,
    CONFIRMATION_CHOICES,
    CONFIRMATION_WHEN_LARGE,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_QUICK,
    ConfirmationPolicy,
    ToolPlan,
    ask_choice,
    confirm_plan,
)
from kilin.workspace_resources import (
    WorkspaceResource,
    template_resource,
    templates_folder,
)
from . import _configuration as _config
from ._configuration import (
    BEGINNING_CHARACTERS,
    BEGINNING_PASSAGES,
    CALL_SECONDS,
    COMMON_WORDS,
    DEFAULT_CONFIRMATION,
    DEFAULT_LARGE_BATCHES,
    DEFAULT_MAX_MODEL_CALLS,
    DEFAULT_PART_TOKENS,
    DEFAULT_REFERENCE_ITEMS,
    DEFAULT_REPAIR_ATTEMPTS,
    DEFAULT_TEMPLATE,
    EARLIER_SECTION_WORDS,
    ENTRY_MIN_WORDS,
    HEADLINE_TOKENS,
    NUMBERED_ENTRIES_MIN,
    NOTE_REPLY_TOKENS,
    SECTION_REPLY_TOKENS,
    ORGANISATION_WORDS,
    PART_PROMPT_TOKENS,
    PROMPT_TOKENS_PER_SECOND,
    REFERENCES_REPLY_TOKENS,
    REFERENCES_TOKENS,
    REFERENCE_CHARACTERS,
    REPLY_SHARE,
    REPLY_TOKENS_PER_SECOND,
    RUNNING_LINE_REPEATS,
    RUNNING_LINE_WORDS,
    SECTION_PROMPT_TOKENS,
)
from kilin.tools._registry import (
    TOOL_GENERATE_PAPER_SUMMARY,
    TOOL_PROJECT_SUMMARY,
)
from kilin.tools._shared.report_templates import (
    SCOPE_DOCUMENT, without_request,
)
from kilin.tools._shared.report_headlines import generate_headline
from kilin.tools._shared.report_numbers import DocumentNumbers
from kilin.tools._shared.report_selection import (
    ReportEntry,
    ReportSelectionMessages,
    TEMPLATE_CHOOSE,
    choose_report_template,
    report_entries,
    report_matches,
    report_routing,
    sibling_report_entries,
    without_report_references,
)
from ._report_template import (
    SECTION_SOURCE_CITATION,
    SECTION_SOURCE_NOTES,
    SECTION_SOURCE_REFERENCES,
    SHIPPED_TEMPLATES_DIR,
    TEMPLATE_RULES,
    ReportTemplate,
    TemplateSection,
    check_report,
    count_words,
    load_template,
    section_problem,
)

__all__ = [
    "source_policies",
    "REFERENCE_LAYOUT",
    "TEMPLATE_CHOOSE",
    "SummarySettings",
    "choose_template",
    "fix_prompt",
    "headline_prompt",
    "numbers_problem",
    "paper_beginning",
    "paper_citation",
    "parse_settings",
    "workspace_resources",
    "references_prompt",
    "routing",
    "run",
    "section_prompt",
    "summary_file_text",
    "templates_answer",
]

_REPORTS: Final = MESSAGES.reports

# One or more passage citations, with separators: " [1], [3]", "[2][24]".
# They are removed from the saved file, where passage numbers mean nothing.
_CITATION = re.compile(r"(?:\s*,?\s*\[\d+(?:\s*[,–-]\s*\d+)*\])+")
# Words that point at the user's own paper in outputs/. "This paper" is
# not among them: it usually means the paper the conversation is about.
_OWN_PAPER = re.compile(
    r"\b(outputs?|my (paper|manuscript|pdf|draft|article))\b",
    flags=re.I,
)
# "This PDF" can identify a sole PDF in an outputs-only workspace.
_THIS_PDF = re.compile(r"\bthis pdf\b", flags=re.I)
# An explicitly mentioned filename must prevent a loose "my paper" fallback.
_FILE_REFERENCE = re.compile(
    r"(?<![\w./-])[\w./-]+\.[a-z][a-z0-9_-]+"
    r"(?!(?:[\w/-]|\.[\w./-]))",
    flags=re.I,
)
# File types in outputs/ that can be a paper.
_SUFFIXES: Final[tuple[str, ...]] = (".pdf", ".doc", ".docx", ".md", ".txt")
# Template setting: a plain file name, so it cannot point outside templates/.
_TEMPLATE_NAME = re.compile(r"[A-Za-z0-9][\w-]*")
# Words asking to write a report, before a template's name ("write a
# journal club of smith20"); or words after it ("journal club for ...").
_WRITE_WORDS: Final[str] = (
    r"\b(?:write|prepare|make|generate|create|produce|draft|fill(?:\s+in)?|"
    r"do|give\s+me|turn)\b[^\n]{0,60}?"
)
_FOR_WORDS: Final[str] = r"\s+(?:of|for|on|from|about)\b"
# Templates described to the router, and characters of each description.
_ROUTED_TEMPLATES: Final[int] = 30
_ROUTED_DESCRIPTION: Final[int] = 120

# Numeric and vocabulary heuristics come from this tool's defaults.json.
_BEGINNING_PASSAGES: Final[int] = BEGINNING_PASSAGES
_BEGINNING_CHARACTERS: Final[int] = BEGINNING_CHARACTERS
_ORGANISATION_WORDS: Final[frozenset[str]] = ORGANISATION_WORDS

# Thresholds of the shared reference-entry extractor, from defaults.json.
REFERENCE_LAYOUT: Final[ReferenceLayout] = ReferenceLayout(
    max_characters=REFERENCE_CHARACTERS,
    numbered_entries_min=NUMBERED_ENTRIES_MIN,
    running_line_repeats=RUNNING_LINE_REPEATS,
    running_line_words=RUNNING_LINE_WORDS,
    entry_min_words=ENTRY_MIN_WORDS,
)
# Item range of a references section that has no item limit of its own.
_DEFAULT_REFERENCE_ITEMS: Final[tuple[int, int]] = DEFAULT_REFERENCE_ITEMS
# Vocabulary used to identify distinctive reference terms.
_COMMON_WORDS: Final[tuple[str, ...]] = COMMON_WORDS

# Prompt rule shared by the writing and the fixing prompts.
# Unknown numbers named in one problem; the rest are only counted.
_NUMBERS_SHOWN: Final[int] = 8

_NO_PLACEHOLDERS: Final[str] = (
    "Never write placeholders such as 'Author, A.', 'Title', 'Journal', "
    "'volume', 'pages', or '(year)'; leave out any detail the notes do not "
    "give."
)
# Words of each earlier section shown to the model, so it does not repeat
# them.
_EARLIER_SECTION_WORDS: Final[int] = EARLIER_SECTION_WORDS
# Longest replies: a one-line headline, and a few reference numbers.
_HEADLINE_TOKENS: Final[int] = HEADLINE_TOKENS
_REFERENCES_TOKENS: Final[int] = REFERENCES_TOKENS

# Rough speeds of an 8B 4-bit model on Apple silicon, for estimates only.
_PROMPT_TOKENS_PER_SECOND: Final[float] = PROMPT_TOKENS_PER_SECOND
_REPLY_TOKENS_PER_SECOND: Final[float] = REPLY_TOKENS_PER_SECOND
# Fixed time of one model call, in seconds, for estimates only.
_CALL_SECONDS: Final[float] = CALL_SECONDS
# Instruction tokens around one reading part, and around one section.
_PART_PROMPT_TOKENS: Final[int] = PART_PROMPT_TOKENS
_SECTION_PROMPT_TOKENS: Final[int] = SECTION_PROMPT_TOKENS
# Share of its reply room a reply uses on average, for estimates only.
_REPLY_SHARE: Final[float] = REPLY_SHARE
# Estimated reply of a reference choice ("4, 17").
_REFERENCES_REPLY_TOKENS: Final[int] = REFERENCES_REPLY_TOKENS


@dataclass(frozen=True, slots=True)
class SummarySettings:
    """Settings of ``generate_paper_summary`` in a project type.

    Attributes
    ----------
    template: str
        Template used when the question names none: a file name without
        ``.md`` in the tool's project template directory.
    part_tokens: int
        Estimated tokens of paper per reading part (1000-16000).
    repair_attempts: int
        Targeted fixes per nonconforming headline or section (0-4).
    max_model_calls: int
        Most reading parts (1-200).
    confirmation: "always" | "when_large" | "never"
        When to ask before running.
    large_batches: int
        With ``when_large``, plans with more parts than this ask first
        (0-100).

    target_roles: tuple[str, ...]
        Eligible anchor roles; empty means unrestricted.
    evidence_roles: tuple[str, ...]
        Eligible related evidence roles; empty means unrestricted.
    related_evidence: tuple[str, ...]
        Accepted relation identifiers to expand; empty reads only the anchor.

    """

    template: str = DEFAULT_TEMPLATE
    part_tokens: int = DEFAULT_PART_TOKENS
    repair_attempts: int = DEFAULT_REPAIR_ATTEMPTS
    max_model_calls: int = DEFAULT_MAX_MODEL_CALLS
    confirmation: ConfirmationPolicy = DEFAULT_CONFIRMATION
    large_batches: int = DEFAULT_LARGE_BATCHES
    target_roles: tuple[str, ...] = _config.DEFAULT_TARGET_ROLES
    evidence_roles: tuple[str, ...] = _config.DEFAULT_EVIDENCE_ROLES
    related_evidence: tuple[str, ...] = _config.DEFAULT_RELATED_EVIDENCE


def parse_settings(data: dict, where: str) -> SummarySettings:
    """Validate ``generate_paper_summary`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    SummarySettings
        Validated settings; missing ones take their defaults.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range, or the template name is
        not a plain file name. Whether the template exists is checked when
        the tool runs, because each project has its own templates.

    """

    names = (
        "template",
        "part_tokens",
        "repair_attempts",
        "max_model_calls",
        "confirmation",
        "large_batches",
        "target_roles", "evidence_roles", "related_evidence",
    )
    reject_unknown(where, data, names)

    defaults = SummarySettings()
    template = data.get("template", defaults.template)
    if not isinstance(template, str) or not _TEMPLATE_NAME.fullmatch(
        template
    ):
        raise ValueError(
            f"{where!r} template must be a template file name without .md."
        )

    return SummarySettings(
        template=template,
        part_tokens=check_int(
            where, data, "part_tokens", defaults.part_tokens, 1000, 16000
        ),
        repair_attempts=check_int(
            where, data, "repair_attempts", defaults.repair_attempts, 0, 4
        ),
        max_model_calls=check_int(
            where, data, "max_model_calls", defaults.max_model_calls, 1, 200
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


def source_policies(settings: SummarySettings) -> tuple[SourcePolicy, ...]:
    """Declare the reading policy for accepted vocabulary validation.

    Parameters
    ----------
    settings: SummarySettings
        Validated settings for this tool.

    """
    return (reading_policy(settings.target_roles, settings.evidence_roles,
                           settings.related_evidence),)


def workspace_resources(
    settings: SummarySettings,
) -> tuple[WorkspaceResource, ...]:
    """Declare the report templates needed by one configured intent.

    Parameters
    ----------
    settings: SummarySettings
        Validated tool configuration with a default template name.

    Returns
    -------
    tuple[WorkspaceResource, ...]
        One shipped template to install when available, otherwise
        an empty tuple for a user-provided custom template. An intent
        using any template (``TEMPLATE_CHOOSE``) installs every shipped
        template and its ``README.md`` format guide.

    Notes
    -----
    The core deduplicates resources required by multiple intents. Template
    existence and destination safety are checked during project planning.

    """

    if settings.template == TEMPLATE_CHOOSE:
        return tuple(
            template_resource(source, TOOL_GENERATE_PAPER_SUMMARY)
            for source in sorted(SHIPPED_TEMPLATES_DIR.glob("*.md"))
        )
    name = f"{settings.template}.md"
    source = SHIPPED_TEMPLATES_DIR / name
    if not source.exists():
        # A custom project-type template may be supplied by the user later.
        return ()
    return (template_resource(source, TOOL_GENERATE_PAPER_SUMMARY),)


def _mentions_output_name(text: str, name: str) -> bool:
    """Whether a question names one complete filename or relative path.

    Parameters
    ----------
    text: str
        Question normalized to forward slashes and case-folded.
    name: str
        File name or path, normalized in the same way.

    Returns
    -------
    bool
        True only for a complete name, not a suffix of a longer name
        or part of another directory path. A final sentence period is
        allowed, but an extra filename extension is not.

    """

    return bool(
        re.search(
            rf"(?<![\w./-]){re.escape(name)}"
            r"(?!(?:[\w/-]|\.[\w./-]))",
            text,
        )
    )


def _choose_paper(
    request: ToolRequest, context: ToolContext, what: str,
    settings: SummarySettings,
) -> GroupReading | str:
    """Resolve a report's explicit output operand or one logical group.

    Parameters
    ----------
    request: ToolRequest
        Question and earlier-turn context.
    context: ToolContext
        Host services for the current tool operation.
    what: str
        Description of the requested report type.
    settings: SummarySettings
        Validated settings for this tool.

    """
    root = context.project_root
    # A qualified report path names a format, never a source or output.
    question = without_report_references(request.question)
    if question != request.question:
        request = replace(
            request, question=question,
            text=without_report_references(request.text),
        )
    outputs = [
        path
        for path in output_files(root)
        if path.suffix.lower() in _SUFFIXES
    ]

    def from_outputs(
        name: Path, reason: str
    ) -> GroupReading:
        """Load an ``outputs/`` file; it is never a guess.

        Parameters
        ----------
        name: Path
            Filename or project name to use.
        reason: str
            Description of how the output file was selected.

        Returns
        -------
        GroupReading
            Separate physical output operand without a bound source view.

        """

        document = load_output(root, name)
        return GroupReading(document.path, document.passages,
                            (document.path,), (), reason, False)

    # Prefer a complete outputs/ path over an unqualified basename.
    # A full path disambiguates reports with the same name in subfolders.
    text = request.question.replace("\\", "/").casefold()
    qualified = [
        path for path in outputs
        if _mentions_output_name(
            text, f"{OUTPUTS_FOLDER}/{path.as_posix().casefold()}"
        ) or (
            path.parent != Path(".")
            and _mentions_output_name(text, path.as_posix().casefold())
        )
    ]
    bare = [
        path for path in outputs
        if _mentions_output_name(text, path.name.casefold())
    ]
    if len(qualified) > 1 or (qualified and any(
        path not in qualified for path in bare
    )):
        return "Name one saved file in outputs/, including its relative path."
    if not qualified and len(bare) > 1:
        return (
            "Several files in outputs/ have that name. Include the "
            "relative path to select one."
        )
    if qualified or bare:
        path = (qualified or bare)[0]
        # Outputs and sources occupy different namespaces. A second
        # documentary operand must not be discarded by the output shortcut.
        if (getattr(context, "source_discovery", None) is not None
                or getattr(context, "source_view", None) is not None):
            view, known, cards = discover_documents(
                context, SourcePolicy(purpose="lookup"),
            )
            selected = view.operation.inventory.selected
        else:
            # Output-only notebook hosts do not need source services.
            known = selected = tuple(dict.fromkeys(
                chunk.path for chunk in getattr(context, "chunks", ())
            ))
            cards = {}
        if not qualified and any(
            candidate.name.casefold() == path.name.casefold()
            for candidate in known
        ):
            return "Name the source or its exact outputs/ path."
        remainder = text
        for name in (
            f"{OUTPUTS_FOLDER}/{path.as_posix().casefold()}",
            path.as_posix().casefold(), path.name.casefold(),
        ):
            remainder = re.sub(
                rf"(?<![\w./-]){re.escape(name)}"
                r"(?!(?:[\w/-]|\.[\w./-]))", " ", remainder,
            )
        other = resolve_documents(
            ToolRequest(remainder, remainder),
            getattr(context, "ask_router", lambda *args: "ALL"),
            known, selected=selected,
            cards=cards, route=False, allow_revision=False,
        )
        if other.status != "project":
            return "Name one saved output or one source document to read."
        return from_outputs(path, "named in the question")

    policy = source_policies(settings)[0]
    view, _, _ = discover_documents(
        context, SourcePolicy(target_roles=policy.target_roles),
    )
    # Output shortcuts must not widen a role-restricted source request.
    sources = list(view.targets)
    has_file_name = bool(_FILE_REFERENCE.search(text))
    if (
        policy.target_roles is None
        and not has_file_name
        and _OWN_PAPER.search(request.question)
        and not named_paths(request.question, sources, authors=True)
    ):
        if len(outputs) == 1:
            return from_outputs(outputs[0], "the only outputs file")

    if (policy.target_roles is None and not sources and not has_file_name
            and _THIS_PDF.search(text)):
        pdfs = [path for path in outputs if path.suffix.lower() == ".pdf"]
        if len(pdfs) == 1:
            return from_outputs(pdfs[0], "the only outputs PDF")
        if len(pdfs) > 1:
            return "Several PDFs are in outputs/. Name the one to use."

    return choose_group(
        request, context, policy,
        question=f"Which paper should I turn into a {what}?",
        example=f"turn smith2020.pdf into a {what}",
        prefer=(".pdf",),
        paper_only=True,
    )


def choose_template(
    question: str,
    folder: Path,
    default: str,
    choose: Callable[[str, tuple[str, ...]], int | None] | None = None,
    *,
    other: list[ReportEntry] | None = None,
) -> ReportTemplate | None:
    """Pick the template a question asks for, or ask which.

    Parameters
    ----------
    question: str
        The question.
    folder: pathlib.Path
        The project's templates folder.
    default: str
        Template used when the question names none; ``TEMPLATE_CHOOSE``
        to use the project's only template or ask which.
    choose: Callable[[str, tuple[str, ...]], int | None] | None, optional
        ``ToolContext.choose``, to ask which template when the default is
        ``TEMPLATE_CHOOSE`` and the question names none. Defaults to
        ``None``.
    other: list[ReportEntry] or None, optional
        Validated whole-project entries for cross-scope diagnostics.

    Returns
    -------
    ReportTemplate | None
        The uniquely named template (by title, ID, or filename), or the
        default. With ``TEMPLATE_CHOOSE``, the only valid template or the
        user's choice; None when the user cancels or chooses an invalid
        index. A named template always takes precedence over the default.

    Raises
    ------
    ValueError
        If the chosen template does not exist or breaks a template rule,
        or with ``TEMPLATE_CHOOSE`` the project has no valid template or
        nobody can be asked, or more than one template is named; the
        message identifies the problem or lists the project's templates.

    """

    # Share selection mechanics, not the owning tool's diagnostics.
    messages = ReportSelectionMessages(
        ambiguous=(
            "Several report templates match this question: {options}. "
            "Name exactly one template by its filename."
        ),
        invalid_named="{error}",
        unreadable_default="Cannot read report template {name!r}: {error}",
        wrong_scope=(
            "Template {name!r} is for project reports, not individual "
            "papers."
        ),
        no_templates=lambda: templates_answer(folder, other=other),
        no_chooser=lambda usable: (
            "Which template? Name one in the question, for example "
            f"“write a {usable[0].title.lower()} of smith20”.\n\n"
            + templates_answer(folder, other=other)
        ),
        choice_prompt="Which template should the report use?",
    )
    return choose_report_template(
        question, TOOL_GENERATE_PAPER_SUMMARY, _templates(folder),
        other, default, choose, scope=SCOPE_DOCUMENT,
        load_default=partial(load_template, directory=folder),
        messages=messages,
    )


def _templates(folder: Path) -> list[ReportEntry]:
    """Inspect the individual-document template namespace.

    Parameters
    ----------
    folder: pathlib.Path
        The tool's template directory.

    Returns
    -------
    list[ReportEntry]
        Entries and problems in filename order, including misplaced files.

    """

    return report_entries(folder, TEMPLATE_RULES, SCOPE_DOCUMENT)


def templates_answer(
    folder: Path, *, other: list[ReportEntry] | None = None,
) -> str:
    """List report formats grouped by their owning tool.

    Parameters
    ----------
    folder: pathlib.Path
        Individual-document template directory.
    other: list[ReportEntry] or None, optional
        Whole-project entries, already checked with their own rules.

    Returns
    -------
    str
        Template names, descriptions, validation problems and guide paths.

    """

    found = _templates(folder)
    inventories = {
        TOOL_GENERATE_PAPER_SUMMARY: found,
        TOOL_PROJECT_SUMMARY: other or [],
    }
    parts = []
    broken = []
    for owner, entries in inventories.items():
        lines = [
            f"- **{template.title}** (`templates/{owner}/{name}.md`): "
            f"{template.description}"
            for name, template, _ in entries if template is not None
        ]
        broken.extend(
            f"- `templates/{owner}/{name}.md` cannot be used: {error}"
            for name, template, error in entries if template is None
        )
        if owner == TOOL_GENERATE_PAPER_SUMMARY:
            parts += [
                "**Report templates in this project**" if lines else
                "This project has no usable report template.", "", *lines,
            ]
        elif lines:
            parts += [
                "", "**Report templates for the whole project**", "",
                *lines, "", "These read every document of the project.",
            ]
    if broken:
        parts += ["", "**Templates with problems**", "", *broken]
    guide = (
        "`templates/generate_paper_summary/README.md` explains "
        "how to write one"
        if (folder / "README.md").is_file() else
        "the guide shipped with KíLín "
        "(`kilin/tools/generate_paper_summary/templates/README.md`) "
        "explains how to write one"
    )
    parts += [
        "", "Name a template by title, filename, or qualified path. "
        f"For individual-document reports, {guide}. "
        "For project reports see the `project_summary` template guide.",
    ]
    return "\n".join(parts)


def _template_check(
    question: str, folder: Path, other: list[ReportEntry],
) -> str:
    """Check a named report template in either report namespace.

    Parameters
    ----------
    question: str
        Request naming the template.
    folder: pathlib.Path
        Individual-document template directory.
    other: list[ReportEntry]
        Validated whole-project entries.

    Returns
    -------
    str
        Sections and limits, a diagnostic, or the template inventory.

    """

    named = report_matches(question, {
        TOOL_GENERATE_PAPER_SUMMARY: _templates(folder),
        TOOL_PROJECT_SUMMARY: other,
    })
    if len(named) > 1:
        paths = ", ".join(f"`templates/{owner}/{entry[0]}.md`"
                          for owner, entry in named)
        return (
            f"Several report templates match: {paths}. "
            "Name exactly one template by its qualified path."
        )
    for owner, (name, template, error) in named:
        path = f"templates/{owner}/{name}.md"
        if template is None:
            return f"`{path}` cannot be used: {error}"
        sections = []
        for section in template.sections:
            limit = (
                f"{section.words[0]}–{section.words[1]} words"
                if section.words
                else f"{section.items[0]}–{section.items[1]} items"
                if section.items
                else section.source
            )
            sections.append(f"- {section.name} ({limit})")
        return "\n".join([
            f"**{template.title}** (`{path}`) can be used.",
            "", template.description, "", *sections,
        ])
    return templates_answer(folder, other=other)


def routing(
    settings: SummarySettings,
    root: Path,
    others: tuple[SummarySettings, ...] = (),
) -> ToolRouting | None:
    """Return the routing the project's templates add to this intent.

    Parameters
    ----------
    settings: SummarySettings
        The intent's settings.
    root: pathlib.Path
        The project's workspace.
    others: tuple[SummarySettings, ...], optional
        The settings of the project type's other intents using this tool;
        templates they name keep their own intent. Defaults to none.

    Returns
    -------
    ToolRouting | None
        For an intent using any template (``TEMPLATE_CHOOSE``): a cue per
        valid template not named by another intent (``others``) whose
        title or file name has at least two words,
        matched after a word asking to write ("write a journal club of
        smith20") or before "of", "for", "on", "from" or "about" ("journal
        club for smith20"); and a description listing the templates for
        the router. None for an intent with a fixed template, or a project
        without templates.

    """

    if settings.template != TEMPLATE_CHOOSE:
        return None
    claimed = {other.template for other in others}
    return report_routing(
        _templates(templates_folder(root, TOOL_GENERATE_PAPER_SUMMARY)),
        claimed,
        write_words=_WRITE_WORDS, for_words=_FOR_WORDS,
        description_prefix="Report templates in this project",
        description_limit=_ROUTED_DESCRIPTION,
        template_limit=_ROUTED_TEMPLATES, strip_punctuation=True,
    )


def paper_citation(
    file: Path | None, passages: tuple[Chunk, ...], *,
    name: Path | None = None, original: bytes | None = None,
) -> str:
    """Write a paper's citation from its metadata and first page.

    The language model never writes or edits the citation.

    Parameters
    ----------
    file: pathlib.Path | None
        The paper on disk, for PDF or Word metadata; None when unknown.
    passages: tuple[Chunk, ...]
        The paper's passages, for the DOI, year, and author count.
    name: pathlib.Path | None, optional
        Physical anchor name when using captured bytes.
    original: bytes | None, optional
        Content-verified original bytes supplied by the source host.

    Returns
    -------
    str
        For example ``Smith, J. A. et al. A Study of
        ... https://doi.org/10.1038/... (2025).``: the first author and the
        title come from PDF or Word metadata; the DOI and year are added
        only when found in the opening passages. Without a title of at
        least three words, the file name, saying so (for example
        ``smith2020.pdf (the file has no title metadata).``).

    """

    identity = name or file
    fallback = (
        f"{identity.name if identity else 'The paper'} (the file has no title "
        "metadata)."
    )
    if identity is None or (original is None and (
        file is None or not file.is_file()
    )):
        return fallback

    suffix = identity.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            metadata = PdfReader(
                BytesIO(original) if original is not None else file
            ).metadata or {}
            raw_title = metadata.get("/Title")
            raw_author = metadata.get("/Author")
        except Exception:  # pylint: disable=broad-exception-caught
            return fallback
    elif suffix in {".doc", ".docx"}:
        from kilin.sources._word_metadata import read_word_metadata

        raw_title, raw_author = (
            read_word_metadata(identity, original=original)
            if original is not None else read_word_metadata(file)
        )
    else:
        return fallback

    title = " ".join(str(raw_title or "").split()).rstrip(".")
    if len(title.split()) < 3:
        return fallback

    first = paper_beginning(passages)
    authors = [
        name.strip()
        for name in re.split(r";|,| and ", str(raw_author or ""))
        if name.strip() and not name.strip().lower().startswith("for ")
    ]

    parts: list[str] = []
    if authors:
        surname, initials = _author(authors[0])
        # One metadata author can still be the first of many: the first
        # page then prints another name after the surname.
        many = len(authors) > 1 or bool(
            re.search(
                rf"{re.escape(surname)}[\s\S]{{0,60}}?,\s*[A-Z]", first
            )
        )
        if initials:
            etal = " et al." if many else ""
            parts.append(f"{surname}, {initials}{etal}")
        else:
            parts.append(f"{surname.rstrip('.')}.")
    parts.append(f"{title}.")

    doi = re.search(r"https?://doi\.org/\S+[0-9A-Za-z]", first)
    year = re.search(
        r"(?:Published|Accepted)[^\n]{0,30}?\b((?:19|20)\d\d)\b"
        r"|\(((?:19|20)\d\d)\)",
        first,
    )
    tail: list[str] = []
    if doi:
        tail.append(doi.group(0))
    if year:
        tail.append(f"({year.group(1) or year.group(2)})")
    if tail:
        parts.append(" ".join(tail) + ".")

    return " ".join(parts)


def _author(name: str) -> tuple[str, str]:
    """Split an author's name into surname and initials.

    Parameters
    ----------
    name: str
        One author from the PDF metadata, such as "Jane A. Smith".

    Returns
    -------
    tuple[str, str]
        For example ``("Smith", "J. A.")``; hyphenated first names give
        ``"J.-P."``. A one-word name, a name of more than four words, or an
        organisation ("The XYZ Team") keeps its whole name, without
        initials.

    """

    words = name.split()
    if len(words) == 1 or len(words) > 4 or any(
        word.isdigit() or word.casefold() in _ORGANISATION_WORDS
        for word in words
    ):
        return " ".join(words), ""

    initials = " ".join(
        "-".join(f"{part[0].upper()}." for part in word.split("-") if part)
        for word in words[:-1]
    )
    return words[-1], initials


def paper_beginning(passages: tuple[Chunk, ...]) -> str:
    """Return the start of a paper, where title and authors are printed.

    Parameters
    ----------
    passages: tuple[Chunk, ...]
        The paper's passages, in order.

    Returns
    -------
    str
        The first 1,500 characters of the first three passages.

    """

    return "\n".join(chunk.text for chunk in passages[:_BEGINNING_PASSAGES])[
        :_BEGINNING_CHARACTERS
    ]


def _distinctive(text: str) -> list[str]:
    """Return the words of four or more letters that tell texts apart.

    Parameters
    ----------
    text: str
        Any text, such as reading notes or a reference entry.

    Returns
    -------
    list[str]
        Lowercase words of at least four letters, in order, without the
        common words in ``_COMMON_WORDS``.

    """

    return [
        word
        for word in re.findall(r"[a-z]{4,}", text.casefold())
        if word not in _COMMON_WORDS
    ]


def _notes_block(notes: list[tuple[int, list[str]]]) -> str:
    """Return reading notes as prompt text, one block per part.

    Parameters
    ----------
    notes: list[tuple[int, list[str]]]
        Part numbers and note lines.

    Returns
    -------
    str
        ``Part <n>:`` followed by its note lines, or ``NOTHING`` when the
        part has none; blocks separated by a blank line.

    """

    return "\n\n".join(
        f"Part {part}:\n" + ("\n".join(lines) if lines else NOTHING)
        for part, lines in notes
    )


def headline_prompt(
    template: ReportTemplate,
    name: str,
    notes: list[tuple[int, list[str]]],
) -> tuple[str, str]:
    """Return the prompts that write a template's headline.

    Parameters
    ----------
    template: ReportTemplate
        A template with ``headline_characters``.
    name: str
        The paper's file name.
    notes: list[tuple[int, list[str]]]
        Part numbers and note lines.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt; the reply is one line.

    """

    system = (
        "You write headlines for KíLín. You reply with the headline only, "
        "on one line, without quotes, citations, or a '#'."
    )
    user = f"""Write the headline of a {template.title} of {name}.

{template.headline_guidance} At most {template.headline_characters}
characters.

Reading notes:

{_notes_block(notes)}"""
    return system, user


def section_prompt(
    template: ReportTemplate,
    section: TemplateSection,
    name: str,
    notes: list[tuple[int, list[str]]],
    written: list[tuple[str, str]],
) -> tuple[str, str]:
    """Return the prompts that write one section from reading notes.

    Parameters
    ----------
    template: ReportTemplate
        The report template.
    section: TemplateSection
        The section to write.
    name: str
        The paper's file name.
    notes: list[tuple[int, list[str]]]
        Part numbers and note lines.
    written: list[tuple[str, str]]
        Sections written so far, so they are not repeated; the prompt shows
        the first 30 words of each.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt; the reply is the section's content.

    """

    system = (
        "You write one section of a structured summary for KíLín. Use only "
        "the reading notes; distinguish their physical sources and never "
        "attribute a related finding to the anchor without support."
    )
    earlier = "\n".join(
        f"- {heading}: "
        + " ".join(content.split()[:_EARLIER_SECTION_WORDS])
        + " ..."
        for heading, content in written
    )
    user = f"""Write the "{section.name}" section of a {template.title} of
{name}.

What it contains: {section.guidance}
Length: {_length(section)}

Rules:
- Use only information in the notes. If they do not cover this section,
  write "Not established by the available reading notes."
- {_NO_PLACEHOLDERS}
- Keep names, numbers, and versions exactly as in the notes.
- Mark your own inference with "Inferred:".
- Cite passage numbers from the notes, like [12].
- Reply with the section's content only, without its heading.

Sections already written (do not repeat them):
{earlier or "none"}

Reading notes:

{_notes_block(notes)}"""
    return system, user


def references_prompt(
    template: ReportTemplate,
    section: TemplateSection,
    name: str,
    notes: list[tuple[int, list[str]]],
    entries: list[str],
) -> tuple[str, str]:
    """Return the prompts that choose reference entries, by number only.

    Parameters
    ----------
    template: ReportTemplate
        The report template.
    section: TemplateSection
        A section filled from ``{references}``, with an item limit.
    name: str
        The paper's file name.
    notes: list[tuple[int, list[str]]]
        Part numbers and note lines, for what the paper is about.
    entries: list[str]
        The paper's reference entries, from the shared
        ``reference_entries``.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt. The reply is entry numbers only;
        the entries themselves are copied by code, so the model cannot
        change or invent a reference.

    """

    low, high = section.items or _DEFAULT_REFERENCE_ITEMS
    system = (
        "You choose references for KíLín. You reply with entry numbers "
        "only, separated by commas, and nothing else."
    )
    guidance = section.guidance.replace("{references}", "the list below")
    listed = "\n".join(
        f"{number}. {entry}" for number, entry in enumerate(entries, start=1)
    )
    user = f"""For the "{section.name}" section of a {template.title} of
{name}, choose {low} to {high} entries from the paper's reference list.

What the section needs: {guidance}

Reply with the entry numbers only, for example: 4, 17

What the paper is about (reading notes):

{_notes_block(notes)}

The paper's reference list:

{listed}"""
    return system, user


def fix_prompt(
    section: TemplateSection,
    content: str,
    problem: str,
    notes: list[tuple[int, list[str]]] | None = None,
    *,
    unknown_numbers: bool = False,
) -> tuple[str, str]:
    """Return the prompts that fix one section's length, form or numbers.

    Parameters
    ----------
    section: TemplateSection
        The section.
    content: str
        Its current content.
    problem: str
        What is wrong, from ``section_problem`` and ``numbers_problem``.
    notes: list[tuple[int, list[str]]] | None, optional
        Reading notes, so a section that is too short can be extended with
        real content rather than padding. Defaults to ``None``.
    unknown_numbers: bool, optional
        The problem names numbers that the document does not contain: what
        depends on them has to go. Defaults to ``False``.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt; the reply is the fixed content.

    """

    system = (
        "You revise one section of a summary for KíLín. You keep its facts "
        "and citations and change only what the problem requires."
    )
    numbers = """
The numbers named above are not in the document, so they are not facts.
Remove every statement that gives one of them and every conclusion drawn
from it, and put no other numbers in their place. If the reading notes
report no results, say so plainly.""" if unknown_numbers else ""
    user = f"""Problem: {problem}

Rewrite the "{section.name}" section so it has {_length(section)}. Keep
its facts and passage citations. To make it longer, add relevant details
from the reading notes below, never filler; to make it shorter, keep the
most important points. Add nothing the notes do not support.{numbers}
{_NO_PLACEHOLDERS} Reply with the section's content only, without its
heading.

Current content:

{content}"""
    if notes:
        user += f"""

Reading notes:

{_notes_block(notes)}"""
    return system, user


def numbers_problem(
    part: str, content: str, known: DocumentNumbers, name: str
) -> str | None:
    """Describe numbers of a report that its document does not contain.

    Parameters
    ----------
    part: str
        The section's name, or ``The headline``.
    content: str
        Its text.
    known: DocumentNumbers
        The numbers of the document.
    name: str
        The document's file name.

    Returns
    -------
    str | None
        For example "Findings names numbers that plan.md does not contain:
        1.2, 0.6."; None when the document has them all.

    """

    missing = known.missing(content)
    if not missing:
        return None
    more = len(missing) - _NUMBERS_SHOWN
    return (
        f"{part} names numbers that {name} does not contain: "
        + ", ".join(missing[:_NUMBERS_SHOWN])
        + (f" and {more} more." if more > 0 else ".")
    )


def _length(section: TemplateSection) -> str:
    """Describe a section's length for a prompt.

    Parameters
    ----------
    section: TemplateSection
        The section.

    Returns
    -------
    str
        For example "about 135 words (120-150)": the midpoint is the
        target, so the sections together fit the page. Labelled lines are
        "one line only", and sections without limits "a few concise
        sentences".

    """

    if section.inline:
        return "one line only"

    if section.words:
        low, high = section.words
        return f"about {(low + high) // 2} words ({low}-{high})"

    if section.items:
        return (
            f"{section.items[0]}-{section.items[1]} items, one per line "
            "starting with '- '"
        )

    return "a few concise sentences"


def _content(reply: str, section: TemplateSection) -> str:
    """Return the section text from a reply, without a repeated heading.

    Parameters
    ----------
    reply: str
        The model's reply.
    section: TemplateSection
        The section the reply is for.

    Returns
    -------
    str
        The reply without leading blank lines, copied lines of the request
        (``without_request``), lines repeating the section's name (as a
        heading, in bold, or with a colon), or the name and a colon in front
        of the text. For a labelled line, only the first remaining line,
        without a repeated label.

    """

    lines = without_request(reply).splitlines()
    while lines and (
        lines[0].lstrip("#* ").strip().rstrip(":").casefold()
        == section.name.casefold()
        or not lines[0].strip()
    ):
        lines.pop(0)
    # The request can also follow a repeated heading.
    lines = without_request("\n".join(lines)).splitlines()

    if section.inline:
        # One line, without a repeated label ("This is a summary of ...").
        line = next((x.strip() for x in lines if x.strip()), "")
        line = re.sub(
            rf"^\**\s*{re.escape(section.name)}\s*:?\**\s*:?\s*",
            "",
            line,
            flags=re.I,
        )
        return line.strip()

    # The report prints the heading, so a label would repeat it ("Controls
    # and Quality Checks: Negative controls included ..."). Without a colon
    # the name is part of a sentence ("Measurements and Analysis involved
    # ...") and stays.
    label = rf"(?:#+\s*)?(\**)\s*{re.escape(section.name)}\s*(?::\s*\1|\1\s*:)"
    return re.sub(
        rf"^(?:{label}\s*)+", "", "\n".join(lines).strip(), flags=re.I
    )


def summary_file_text(summary: str, source: Path) -> str:
    """Return the summary as saved: citations removed, source stated.

    Parameters
    ----------
    summary: str
        The checked summary, with ``[n]`` citations.
    source: pathlib.Path
        The paper.

    Returns
    -------
    str
        Markdown for the file. Passage numbers only make sense inside
        KíLín, so they are removed; a closing line names the source, so
        the headline and citation stay together at the top.

    """

    text = _CITATION.sub("", summary).strip()
    note = (
        f"*Source: {source.name}. Written by KíLín from the paper's text; "
        "check important details against the paper.*"
    )
    return f"{text}\n\n{note}\n"


def run(
    settings: SummarySettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """Summarize one paper with a template and save it to ``outputs/``.

    Parameters
    ----------
    settings: SummarySettings
        The intent's settings.
    request: ToolRequest
        The question.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        One line saying where the Markdown and PDF were saved, then the
        saved Markdown itself; successfully processed passages as evidence; and
        a summary of the checks, fixes, and files. When the template or
        the paper cannot be used, or the user cancels, a message saying so
        and no evidence.

    Raises
    ------
    IncompleteModelResponse
        If no usable cited notes can be produced for a report. The
        normal template and paper-selection errors return ToolResult.

    """

    trace = context.trace
    summary: dict[str, object] = {"name": "generate_paper_summary"}
    try:
        folder = templates_folder(
            context.project_root, TOOL_GENERATE_PAPER_SUMMARY
        )
        other = sibling_report_entries(
            context.project_root, TOOL_GENERATE_PAPER_SUMMARY
        )
        action = without_report_references(request.question)
        if _REPORTS.LIST_TEMPLATES.search(action):
            context.done("Listed the templates", evidence_count=0)
            summary["listed_templates"] = True
            return ToolResult(
                templates_answer(folder, other=other), (), summary
            )
        if _REPORTS.CHECK_TEMPLATE.search(action):
            answer = _template_check(request.question, folder, other)
            context.done("Checked the template", evidence_count=0)
            summary["checked_template"] = True
            return ToolResult(answer, (), summary)
    except (ValueError, OSError) as error:
        context.done("Could not read templates", evidence_count=0)
        return ToolResult(str(error), (), summary)
    # Reuse the shared choice protocol: it emits the options to the GUI
    # before waiting for the callback, and validates the returned index.
    chooser = (
        partial(ask_choice, context=context)
        if getattr(context, "choose", None) is not None
        else None
    )
    try:
        template = choose_template(
            request.question,
            folder,
            settings.template,
            chooser,
            other=other,
        )
    except ValueError as error:
        context.done("Could not read the template", evidence_count=0)
        return ToolResult(str(error), (), summary)
    if template is None:
        context.done("No template chosen", evidence_count=0)
        return ToolResult("No template was chosen.", (), summary)
    summary["template"] = template.name

    context.progress("Choosing the paper to summarize")
    try:
        chosen = _choose_paper(
            replace(request, question=without_report_references(
                request.question, selected_name=template.name,
            )), context, template.title.lower(), settings,
        )
    except (FileNotFoundError, ValueError) as error:
        context.done("Could not load the paper", evidence_count=0)
        return ToolResult(str(error), (), summary)

    if isinstance(chosen, str):
        context.done("No paper chosen", evidence_count=0)
        return ToolResult(chosen, (), summary)

    path, passages = chosen.anchor, chosen.chunks
    reason, guessed = chosen.reason, chosen.guessed
    if not passages:
        summary["member_coverage"] = chosen.coverage(())
        context.done("No indexed passages", evidence_count=0)
        return ToolResult("No indexed passages to read. " + chosen.notice(()),
                          (), summary)
    texts = [chunk.text for chunk in passages]
    trace.emit(
        "tool.generate_paper_summary.loaded",
        component="tool",
        data={
            "paper": path.as_posix(),
            "reason": reason,
            "passages": len(passages),
            "template": template.name,
        },
        turn_id=context.trace_turn_id,
    )

    parts = chosen.parts(settings.part_tokens)
    to_read = parts[: settings.max_model_calls]
    paper_tokens = sum(estimate_tokens(text) for text in texts)
    plan = ToolPlan(
        tool="generate_paper_summary",
        summary=(
            f"Summarize {path.name} as a {template.title}: read "
            f"{len(passages)} passages in {len(parts)} parts, then write "
            f"{len(template.sections)} sections."
        ),
        scope=f"{path.as_posix()} ({reason})",
        items=len(passages),
        batches=len(parts),
        batches_to_run=len(to_read),
        estimated_seconds=round(
            _estimate(to_read, texts, template), 1
        ),
        quick_items=len(parts[0]),
        quick_seconds=round(
            _estimate(parts[:1], texts, template), 1
        ),
        details=(
            *(
                (
                    "KíLín chose this paper from your question; name the "
                    "file if it is not the right one.",
                )
                if guessed
                else ()
            ),
            f"About {paper_tokens:,} tokens",
            chosen.notice(()),
            f"Saved to {OUTPUTS_FOLDER}/{path.stem}_summary.md",
            f"Model: {context.model_id}",
        ),
    )
    # A guessed paper is always shown before any work, whatever its size.
    choice, asked = confirm_plan(
        plan,
        CONFIRMATION_ALWAYS if guessed else settings.confirmation,
        settings.large_batches,
        context,
    )
    summary.update(
        {
            "paper": path.as_posix(),
            "reason": reason,
            "passages": len(passages),
            "plan": plan.to_dict(),
            "choice": choice,
            "asked": asked,
        }
    )
    summary["member_coverage"] = chosen.coverage(())
    if choice == PLAN_CHOICE_CANCEL:
        context.done("Cancelled before reading", evidence_count=0)
        return ToolResult(
            f"Cancelled before summarizing {path.name}; no model calls "
            "were made.",
            (),
            summary,
        )

    chosen.validate()
    started = perf_counter()
    runs = parts[:1] if choice == PLAN_CHOICE_QUICK else to_read
    failures: list[dict[str, object]] = []
    notes = take_notes(
        _notes_task(template),
        path.name,
        texts,
        runs,
        context,
        what="paper",
        whole=choice != PLAN_CHOICE_QUICK and all(
            row["complete"] for row in chosen.coverage(
                i for part in runs for i in part
            )
        ),
        failures=failures,
        paths=[c.path for c in passages],
        passages=passages,
    )
    read_indices = {index for number, _ in notes for index in runs[number - 1]}
    read = len(read_indices)
    coverage = chosen.coverage(read_indices)
    summary["member_coverage"] = coverage
    reading_incomplete = any(not row["complete"] for row in coverage)
    notice = chosen.notice(read_indices)

    if not any(lines for _, lines in notes):
        if failures:
            return partial_result(
                ToolResult(
                    "No usable notes are available. No report file was saved.",
                    (), {**summary, "valid": False, "saved": None,
                         "saved_pdf": None, "passages_read": read},
                ), failures, completed=False,
            )
        raise IncompleteModelResponse(
            "No usable cited notes were produced for the report.",
            reason="no_notes",
        )

    # Label notes by member before synthesis; citation numbers stay global.
    if len(chosen.members) > 1:
        notes = [(n, [
            f"{line} (physical source: "
            f"{passages[runs[n - 1][0]].path.as_posix()})"
            for line in lines
        ]) for n, lines in notes]

    # A template asks for findings, also of a document that has none. What
    # the model then invents are mostly measured values.
    known = DocumentNumbers([
        path.name, *(" ".join(filter(None, (c.section, c.symbol, c.text)))
                     for c in passages),
    ])

    # Python owns the structure: the model writes the headline and each
    # section separately, and each piece is checked against its limit.
    try:
        headline, fixes = _write_headline(
            template, path.name, notes, context,
            repair_attempts=settings.repair_attempts,
        )
    except IncompleteModelResponse as error:
        headline, fixes = template.title, []
        failures.append({"item": "Headline", **error.to_dict()})
    # Publication metadata belongs to the anchor, not the related files.
    # Only the output operand has a separate workspace-file access path.
    anchor_passages = tuple(c for c in passages if c.path == path)
    anchor_file = None
    original = None
    if chosen.services is None:
        anchor_file = _paper_file(path, context)
    elif path.suffix.lower() in (".pdf", ".doc", ".docx"):
        original = optional_source_bytes(chosen.services, path)
    entries = reference_entries(
        anchor_passages, REFERENCE_LAYOUT,
        original if path.suffix.lower() == ".pdf" and original is not None
        else anchor_file,
    )
    written: list[tuple[str, str]] = []
    accepted: list[tuple[str, str]] = []
    reference_omissions: list[str] = []
    for section in template.sections:
        try:
            if section.source == SECTION_SOURCE_CITATION:
                # Bibliographic data is copied, not generated.
                content = paper_citation(
                    anchor_file, anchor_passages, name=path,
                    original=original,
                )
            elif section.source == SECTION_SOURCE_REFERENCES:
                context.progress(f"Choosing {section.name}")
                content, problem = _fill_references(
                    template, section, path.name, notes, entries, context
                )
                if problem:
                    # An omission belongs in the report, not in the list
                    # of completed sections or later synthesis prompts.
                    reference_omissions.append(problem)
                    written.append((section.name, content))
                    continue
            else:
                content, section_fixes = _write_section(
                    template, section, path.name, notes, accepted, settings,
                    context, known, incomplete_reading=reading_incomplete,
                )
                fixes.extend(section_fixes)
            if section.source == SECTION_SOURCE_NOTES:
                cited = inspect_citations(content, len(passages))
                invalid = set(cited.invalid_numbers) | (
                    cited.valid - {i + 1 for i in read_indices}
                )
                if invalid or cited.invalid_groups:
                    raise IncompleteModelResponse(
                        "Section cites unread or nonexistent passages.",
                        reason="invalid_output", raw_text=content,
                    )
            accepted.append((section.name, content))
        except IncompleteModelResponse as error:
            failures.append({"item": section.name, **error.to_dict()})
            content = f"*Not completed: {error}*"
        # Failed placeholders remain visible, but never feed later sections.
        written.append((section.name, content))

    if template.max_total_words:
        written = _fit_total(written, template)
    if failures:
        # A partial artifact may contain validated sections and explicit
        # omissions, never an unmarked invalid section rescued by another's
        # failure. Validate after any document-wide shortening as well.
        accepted_names = {name for name, _ in accepted}
        for index, (section, (name, content)) in enumerate(
            zip(template.sections, written)
        ):
            if name not in accepted_names:
                continue
            problem = section_problem(section, content)
            if problem:
                failures.append({
                    "item": name, "message": problem,
                    "reason": "report_validation",
                })
                written[index] = (name, f"*Not completed: {problem}*")
                accepted_names.remove(name)
        accepted = [(name, text) for name, text in accepted
                    if name in accepted_names]
    draft = _draft(headline, written, template)

    context.progress("Checking the template")
    check = check_report(draft, template)
    from_notes = {
        section.name for section in template.sections
        if section.source == SECTION_SOURCE_NOTES
    }
    unknown_numbers = [problem for problem in (
        numbers_problem(part, content, known, path.name)
        for part, content in (("The headline", headline), *(
            item for item in accepted if item[0] in from_notes
        ))
    ) if problem]
    repairs = len(fixes)
    checks = [
        fixes, check.problems(), reference_omissions, unknown_numbers,
    ]
    trace.emit(
        "tool.generate_paper_summary.checked",
        component="tool",
        data={"checks": checks, "repairs": repairs, "valid": check.valid},
        turn_id=context.trace_turn_id,
    )

    problems = check.problems() + reference_omissions + unknown_numbers
    # A missing bibliography can be disclosed without losing useful
    # synthesis. Never approve a bibliography-only omission, structural
    # errors, failed model calls, invalid citations or incomplete reading.
    accepted_names = {name for name, _ in accepted}
    has_summary = any(
        section.source == SECTION_SOURCE_NOTES
        and section.name in accepted_names
        for section in template.sections
    )
    can_approve = (
        bool(problems) and (check.valid or check.only_length_problems)
        and not failures and not reading_incomplete and bool(accepted)
        and (not reference_omissions or has_summary)
    )
    validation_override = False
    if can_approve and getattr(context, "choose", None) is not None:
        validation_override = ask_choice(
            "The report has the following validation warnings:\n\n"
            + "\n".join(f"\u2022 {problem}" for problem in problems)
            + ("\n\nUnavailable references will remain explicitly marked."
               if reference_omissions else "")
            + "\n\nSave the report despite these warnings?",
            ("Save report anyway",), context,
        ) == 0
    if can_approve:
        summary["validation_override"] = validation_override

    # A partial report names the numbers itself, without asking.
    if (not check.valid or reference_omissions or failures or (
        unknown_numbers and not reading_incomplete
    )) and not (
        (failures and accepted) or validation_override
    ):
        summary.update({
            "status": "incomplete",
            "reason": "report_validation",
            "message": "The generated report failed its template checks.",
            "valid": False,
            "problems": problems,
            "repairs": repairs,
            "passages_read": read,
            "notes": sum(len(lines) for _, lines in notes),
            "saved": None,
            "saved_pdf": None,
            "seconds": round(perf_counter() - started, 1),
            "model": context.model_id,
        })
        trace.emit(
            "tool.generate_paper_summary.incomplete", component="tool",
            data=summary, turn_id=context.trace_turn_id,
        )
        context.done(
            "Report validation failed; no file saved", evidence_count=0
        )
        return partial_result(
            ToolResult(
                "The report could not be completed because its validation "
                "failed. No report file was saved.\n\n"
                + "\n".join(f"- {problem}" for problem in problems),
                (), summary,
            ), failures, completed=False,
        )

    file_text = summary_file_text(draft, path)
    if notice:
        file_text += "\n\n" + notice + "\n"
    if len(chosen.members) > 1:
        # Keep saved reports interpretable without the conversation turn.
        sources = []
        for member in chosen.members:
            numbers = [str(i + 1) for i in sorted(read_indices)
                       if passages[i].path == member]
            if numbers:
                sources.append(f"- {member.as_posix()}: {', '.join(numbers)}")
        file_text += "\n\nPassage citation sources:\n" + "\n".join(sources)
    suffix = "_summary.md"
    if validation_override:
        suffix = "_summary_with_warnings.md"
        heading, _, body = file_text.partition("\n\n")
        file_text = (
            heading
            + "\n\n*Validation warning: this report was saved with user "
            "approval despite the following problems.*\n\n"
            + "\n".join(f"- {problem}" for problem in problems)
            + "\n\n" + body
        )
    elif failures or reading_incomplete:
        suffix = "_summary_partial.md"
        file_text = (
            "> **Partial report:** incomplete items are marked below. "
            "Do not treat omissions as negative evidence.\n\n"
            + "".join(f"> {problem}\n\n" for problem in unknown_numbers)
            + file_text + (incomplete_notice(failures) if failures else "")
            + "\n"
        )
    chosen.validate()
    saved = save_output_file(
        context.project_root, path.stem + suffix, file_text,
        validate=getattr(context, "validate_publication", None),
    )
    trace.emit(
        "tool.generate_paper_summary.saved",
        component="tool",
        data={"file": saved.as_posix()},
        turn_id=context.trace_turn_id,
    )
    # A partial draft must not replace the completed report or its PDF.
    pdf, pdf_note = (
        (None, "No PDF was produced for this partial report.")
        if failures or reading_incomplete
        else _write_pdf(file_text, saved, template, context,
                        validate=chosen.validate)
    )

    # The answer says where the files are and then shows the saved file
    # itself, so the chat and the file never differ. Checks and fixes are
    # recorded in the turn and the trace.
    files = f"`{saved.as_posix()}`" + (
        f" and `{pdf.as_posix()}`" if pdf else ""
    )
    lead_label = "Done: the "
    if failures or reading_incomplete:
        lead_label = "Partial report: the "
    elif validation_override:
        lead_label = "Saved with validation warnings: the "
    lead = [
        lead_label + f"{template.title.lower()} of {path.name} is saved as "
        f"{files}."
    ]
    if pdf_note:
        lead.append(pdf_note)
    if read < len(passages):
        lead.append(
            f"It is based on {read} of {len(passages)} passages"
            + (
                " (quick version: the first part)."
                if choice == PLAN_CHOICE_QUICK
                else " (reading coverage is incomplete)."
            )
        )

    summary.update(
        {
            "passages_read": read,
            "notes": sum(len(lines) for _, lines in notes),
            "valid": (check.valid and not reference_omissions
                      and not unknown_numbers and not failures
                      and not reading_incomplete),
            "reading_complete": not reading_incomplete,
            "problems": problems,
            "repairs": repairs,
            "saved": saved.as_posix(),
            "saved_pdf": pdf.as_posix() if pdf else None,
            "seconds": round(perf_counter() - started, 1),
            "model": context.model_id,
        }
    )
    if failures or reading_incomplete:
        summary.update({
            "status": "partial", "reason": "item_completion",
            "message": "Report reading or report items are incomplete.",
            "incomplete_items": failures,
        })
    elif validation_override:
        summary.update({
            "status": "partial", "reason": "report_validation",
            "message": "Report saved with approved validation warnings.",
        })
    trace.emit(
        "tool.generate_paper_summary.result",
        component="tool",
        data={
            key: value
            for key, value in summary.items()
            if key not in ("name", "plan")
        },
        turn_id=context.trace_turn_id,
    )
    context.done(
        f"Saved {saved.as_posix()}"
        + (" with validation warnings" if validation_override else ""),
        evidence_count=read,
    )

    evidence = tuple(
        _chunk_evidence(chunk, index + 1)
        for index, chunk in enumerate(passages)
        if index in read_indices
    )
    answer = " ".join(lead) + "\n\n---\n\n" + file_text.strip()
    return ToolResult(answer, evidence, summary)


def _notes_task(template: ReportTemplate) -> str:
    """Return the note-taking task for a template.

    Parameters
    ----------
    template: ReportTemplate
        The report template.

    Returns
    -------
    str
        What the notes must capture: bibliographic details, figure
        captions, key references, and the guidance of every section the
        model writes from notes.

    """

    return (
        f"Notes for a {template.title} of this paper. Copy the paper's "
        "title, authors, journal, and year when they appear, every figure "
        "caption with its figure number, and the references the paper "
        "relies on most. Note what each section needs:\n"
        + "\n".join(
            f"- {section.name}: {section.guidance}"
            for section in template.sections
            if section.source == SECTION_SOURCE_NOTES
        )
    )


def _write_headline(
    template: ReportTemplate,
    name: str,
    notes: list[tuple[int, list[str]]],
    context: ToolContext,
    *,
    repair_attempts: int = DEFAULT_REPAIR_ATTEMPTS,
) -> tuple[str, list[str]]:
    """Write a headline and perform bounded repairs of its length or form.

    Parameters
    ----------
    template: ReportTemplate
        The report template.
    name: str
        The paper's file name.
    notes: list[tuple[int, list[str]]]
        Part numbers and note lines.
    context: ToolContext
        KíLín's services.
    repair_attempts: int, optional
        Maximum number of targeted rewrites after the initial generation.

    Returns
    -------
    tuple[str, list[str]]
        The headline and problems sent for repair. A template without a
        headline limit gives its title without a model call. A usable
        overlong headline remains eligible for final warning approval.

    """

    if not template.headline_characters:
        return template.title, []

    system, prompt = headline_prompt(template, name, notes)
    return generate_headline(
        context.instruct(system), prompt, template.headline_characters,
        repair_attempts, context.ask_model, context.progress,
        max_tokens=_HEADLINE_TOKENS,
    )


def _write_section(
    template: ReportTemplate,
    section: TemplateSection,
    name: str,
    notes: list[tuple[int, list[str]]],
    written: list[tuple[str, str]],
    settings: SummarySettings,
    context: ToolContext,
    known: DocumentNumbers,
    *,
    incomplete_reading: bool = False,
) -> tuple[str, list[str]]:
    """Write one section from the notes, then fix it toward its limits.

    Parameters
    ----------
    template: ReportTemplate
        The report template.
    section: TemplateSection
        A section written from notes.
    name: str
        The paper's file name.
    notes: list[tuple[int, list[str]]]
        Part numbers and note lines.
    written: list[tuple[str, str]]
        Sections written so far, so they are not repeated.
    settings: SummarySettings
        The intent's repair-attempt setting.
    context: ToolContext
        KíLín's services.
    known: DocumentNumbers
        The numbers of the document. A section with others is sent for
        fixing, too.
    incomplete_reading: bool, optional
        Warn that failed reading parts are not evidence of absence.

    Returns
    -------
    tuple[str, list[str]]
        The content and the problems that were sent for fixing. Each fix
        names the exact problem; a section that is too short, or that has
        numbers from elsewhere, also gets the notes, so it can be filled
        with real content. A rewrite that is too long
        loses whole trailing sentences instead of being sent again, and so
        does a draft that is too long when no fix is allowed.

    """

    def fitted(text: str) -> str:
        """Cut a section above its word limit back to it.

        Parameters
        ----------
        text: str
            The section's content.

        Returns
        -------
        str
            The content without the trailing sentences above the limit;
            unchanged within the limits' tolerance.

        """

        if section.words and section_problem(section, text) and (
            count_words(text) > section.words[1]
        ):
            return _trim_words(text, section.words[1])
        return text

    context.progress(f"Writing {section.name}")
    system, prompt = section_prompt(template, section, name, notes, written)
    coverage = (
        "\n\nSome reading material was omitted or unavailable. "
        "Use only the supplied notes. "
        "When these do not cover a topic, say it could not be established "
        "from the available notes, not that it is absent from the paper."
        if incomplete_reading else ""
    )
    content = _content(
        context.ask_model(
            context.instruct(system), prompt + coverage, None
        ), section
    )
    problem = section_problem(section, content)
    unknown = numbers_problem(section.name, content, known, name)

    fixes: list[str] = []
    for _ in range(settings.repair_attempts):
        if problem is None and unknown is None:
            break

        described = " ".join(filter(None, (problem, unknown)))
        context.progress(f"Fixing: {described}")
        fixes.append(described)
        short = bool(
            section.words and count_words(content) < section.words[0]
        )
        system, prompt = fix_prompt(
            section, content, described, notes if short or unknown else None,
            unknown_numbers=unknown is not None,
        )
        # A longer rewrite often overshoots, with the added text at its end.
        # Asked to shorten it, Qwen3-8B nearly always repeats it unchanged.
        content = fitted(_content(
            context.ask_model(
                context.instruct(system), prompt + coverage, None
            ), section
        ))
        problem = section_problem(section, content)
        unknown = numbers_problem(section.name, content, known, name)

    return fitted(content), fixes


def _fill_references(
    template: ReportTemplate,
    section: TemplateSection,
    name: str,
    notes: list[tuple[int, list[str]]],
    entries: list[str],
    context: ToolContext,
) -> tuple[str, str | None]:
    """Fill a ``{references}`` section with entries copied verbatim.

    Parameters
    ----------
    template: ReportTemplate
        The report template.
    section: TemplateSection
        A section filled from ``{references}``.
    name: str
        The paper's file name.
    notes: list[tuple[int, list[str]]]
        Part numbers and note lines.
    entries: list[str]
        The paper's reference entries, from the shared
        ``reference_entries``.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    tuple[str, str | None]
        The content (one ``- `` line per entry) and a problem when the
        paper has no readable reference list. In that case the content is
        a visible omission, not a list item, and no model call is made.

    Notes
    -----
    The model replies with entry numbers; numbers outside the list and
    repeated numbers are ignored, and at most the item maximum is kept.
    When it gives too few, the entries sharing the most distinctive words
    with the notes complete the list.

    """

    low, high = section.items or _DEFAULT_REFERENCE_ITEMS
    if not entries:
        return (
            "*Not available: the paper's reference list could not be read.*",
            f"{section.name}: the paper's reference list could not be read.",
        )

    system, prompt = references_prompt(
        template, section, name, notes, entries
    )
    reply = context.ask_model(system, prompt, _REFERENCES_TOKENS)
    chosen: list[int] = []
    for number in re.findall(r"\d+", reply):
        index = int(number) - 1
        if 0 <= index < len(entries) and index not in chosen:
            chosen.append(index)
    chosen = chosen[:high]

    if len(chosen) < low:
        vocabulary = set(_distinctive(_notes_block(notes)))
        ranked = sorted(
            (i for i in range(len(entries)) if i not in chosen),
            key=lambda i: -sum(
                w in vocabulary for w in set(_distinctive(entries[i]))
            ),
        )
        chosen += ranked[: low - len(chosen)]

    context.trace.emit(
        "tool.generate_paper_summary.references",
        component="tool",
        data={"entries": len(entries), "reply": reply, "chosen": chosen},
        turn_id=context.trace_turn_id,
    )
    return "\n".join(f"- {entries[i]}" for i in chosen), None


def _draft(
    headline: str, written: list[tuple[str, str]], template: ReportTemplate
) -> str:
    """Assemble the report's Markdown from its pieces.

    Parameters
    ----------
    headline: str
        The headline, or the template's title.
    written: list[tuple[str, str]]
        Section names and contents, in the template's order.
    template: ReportTemplate
        The report template, for which sections are labelled lines.

    Returns
    -------
    str
        ``# headline``, then each labelled line as ``**Name:** content`` on
        one line and each section as ``## Name`` with its content, separated
        by blank lines.

    """

    inline = {s.name for s in template.sections if s.inline}
    return "\n\n".join(
        [f"# {headline}"]
        + [
            f"**{name}:** " + " ".join(content.split())
            if name in inline
            else f"## {name}\n{content}"
            for name, content in written
        ]
    )


def _trim_words(content: str, limit: int) -> str:
    """Drop whole trailing sentences until the content has ``limit`` words.

    Parameters
    ----------
    content: str
        Section content.
    limit: int
        Most words.

    Returns
    -------
    str
        The content when it fits; otherwise its leading sentences, joined
        by single spaces. The first sentence is always kept, so the result
        can still be over the limit. A sentence ends at ``.``, ``!``, or
        ``?`` followed by a capital letter, ``[``, or ``(``.

    """

    if count_words(content) <= limit:
        return content

    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z\[(])", content.strip())
    while len(pieces) > 1 and count_words(" ".join(pieces)) > limit:
        pieces.pop()

    return " ".join(pieces)


def _write_pdf(
    text: str, saved: Path, template: ReportTemplate, context: ToolContext,
    *, validate: Callable[[], None] | None = None,
) -> tuple[Path | None, str | None]:
    """Write the PDF next to the Markdown when a PDF writer is available.

    Parameters
    ----------
    text: str
        The saved Markdown.
    saved: pathlib.Path
        The Markdown's project path (``outputs/...``).
    template: ReportTemplate
        The report template, for the PDF's label.
    context: ToolContext
        KíLín's services (``write_pdf``).
    validate: callable or None, optional
        Verify the operation before publishing the rendered output.

    Returns
    -------
    tuple[pathlib.Path | None, str | None]
        The PDF's project path, or None when there is no writer or it
        failed; and a note for the answer when the PDF is longer than one
        page or could not be written.

    """

    if context.write_pdf is None:
        return None, None

    try:
        with staged_output_file(
            context.project_root, suffix=".pdf"
        ) as staged:
            pages = context.write_pdf(
                text, staged, label=template.title
            )
            if staged.stat().st_size == 0:
                raise ValueError("The PDF renderer produced an empty file.")
            if validate is not None:
                validate()
            publication_check = getattr(context, "validate_publication", None)
            if publication_check is not None:
                publication_check()
            pdf = publish_output_file(
                context.project_root, f"{saved.stem}.pdf", staged
            )
    except SourceViewConflict:
        raise
    except Exception as error:  # The Markdown is saved either way.
        return None, f"The PDF could not be written: {error}"

    context.trace.emit(
        "tool.generate_paper_summary.pdf",
        component="tool",
        data={"file": pdf.as_posix(), "pages": pages},
        turn_id=context.trace_turn_id,
    )
    if pages > 1:
        return pdf, f"The PDF needed {pages} pages, even at a small font."

    return pdf, None


def _paper_file(path: Path, context: ToolContext) -> Path | None:
    """Return an explicitly chosen output, never an indexed source alias.

    Parameters
    ----------
    path: Path
        Project-relative explicit output path.
    context: ToolContext
        Host services for the current tool operation.

    """
    root = context.project_root
    candidate = root / path
    folder = root / OUTPUTS_FOLDER
    if (path.parts and path.parts[0] == OUTPUTS_FOLDER
            and candidate.is_file() and not candidate.is_symlink()
            and candidate.resolve().is_relative_to(folder.resolve())
            and not folder.is_symlink()):
        return candidate
    return None


def _fit_total(
    written: list[tuple[str, str]], template: ReportTemplate
) -> list[tuple[str, str]]:
    """Trim the longest prose sections toward their midpoints to fit.

    Parameters
    ----------
    written: list[tuple[str, str]]
        Section names and contents, in the template's order.
    template: ReportTemplate
        A template with ``max_total_words``.

    Returns
    -------
    list[tuple[str, str]]
        The sections, in the same order. While the total is over
        ``max_total_words``, the section furthest above the middle of its
        word range loses its last sentence. A section that would then be
        outside its limits is passed over, as its last sentence can be
        longer than what it has to spare. Reference lists and one-line
        sections are left alone. The total can therefore stay over the
        limit.

    """

    prose = {s.name: s for s in template.sections if s.words}
    sections = dict(written)
    while sum(map(count_words, sections.values())) > template.max_total_words:
        spare = sorted((
            (count_words(text) - sum(prose[name].words) // 2, name)
            for name, text in sections.items() if name in prose
        ), reverse=True)
        for words, name in spare:
            shorter = _trim_words(
                sections[name], count_words(sections[name]) - 1
            )
            if words > 0 and shorter != sections[name] and (
                section_problem(prose[name], shorter) is None
            ):
                sections[name] = shorter
                break
        else:
            break

    return [(name, sections[name]) for name, _ in written]


def _section_reply_estimate(section: TemplateSection) -> int:
    """Estimate section output for the plan, not generation control.

    Parameters
    ----------
    section: TemplateSection
        The section.

    Returns
    -------
    int
        Two tokens per word of the word maximum plus 80; else 90 tokens
        per item of the item maximum plus 40; otherwise the packaged section
        estimate.

    """

    if section.words:
        return 2 * section.words[1] + 80

    if section.items:
        return 90 * section.items[1] + 40

    return SECTION_REPLY_TOKENS


def _estimate(
    parts: list[list[int]],
    texts: list[str],
    template: ReportTemplate,
) -> float:
    """Return the approximate seconds of a run, for the plan.

    Parameters
    ----------
    parts: list[list[int]]
        Passage indices of the parts to read.
    texts: list[str]
        Every passage's text.
    template: ReportTemplate
        The report template.

    Returns
    -------
    float
        Seconds to read the parts (as ``batch_review`` estimates them),
        then one call for the headline and one per written section, each
        with all the notes in its prompt.

    """

    total = 0.0
    for part in parts:
        prompt = _PART_PROMPT_TOKENS + sum(
            estimate_tokens(texts[index]) for index in part
        )
        total += _CALL_SECONDS + prompt / _PROMPT_TOKENS_PER_SECOND
        # Planning estimates are independent of generation limits.
        total += NOTE_REPLY_TOKENS / _REPLY_TOKENS_PER_SECOND

    notes = len(parts) * NOTE_REPLY_TOKENS * _REPLY_SHARE
    written = [
        section
        for section in template.sections
        if section.source != SECTION_SOURCE_CITATION
    ]
    calls = len(written) + (1 if template.headline_characters else 0)
    for section in written:
        reply = (
            _REFERENCES_REPLY_TOKENS
            if section.source == SECTION_SOURCE_REFERENCES
            else _section_reply_estimate(section) * _REPLY_SHARE
        )
        total += _CALL_SECONDS + reply / _REPLY_TOKENS_PER_SECOND
    total += (
        calls * (notes + _SECTION_PROMPT_TOKENS) / _PROMPT_TOKENS_PER_SECOND
    )

    return total
