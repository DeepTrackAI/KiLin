"""Tool ``generate_paper_summary``: turn one paper into a templated report.

The tool turns one paper into a report that follows a Markdown template,
such as ``research_briefing`` (the one-page Research Briefing format of
Nature-family journals), and saves it in the project's ``outputs/`` folder.
Templates live in the project's ``templates/generate_paper_summary/``
folder, which receives the required templates on creation; the question
picks one by title or name, and the intent's default applies otherwise.
Tutorial 190 explains how a tool is made with this one as the example.

1. Choose the paper: a file in ``outputs/`` that the question names by its
   file name or path; the only file in ``outputs/`` for "my paper" without a
   named source; the only PDF there for "this PDF" in a project without
   sources; or else the source that the question names or points back to.
   When that is unclear, the user chooses; a paper is never guessed. A
   report in ``outputs/`` is never taken for the paper when the question
   names only the source.
2. Show the plan when the confirmation setting asks for it.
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
the result summary and the trace. When everything was read and written, but
a length is wrong, a number is not in the document, or the list of
references could not be read, the user is asked whether to save the report;
the file then names these problems. When a part could not be read or written,
the report is saved as a partial one with the gaps marked, as long as one
section is complete.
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

- ``SummarySettings`` and ``parse_settings``

    Settings of ``generate_paper_summary`` in a project type.

- ``source_policies`` and ``workspace_resources``

    Declare which files the tool may read, and which templates a new project
    gets.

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

from kilin._document_resolution import resolve_documents
from kilin._evidence_provenance import _chunk_evidence
from kilin._model_completion import IncompleteModelResponse
from kilin._paths import is_linked
from kilin.chunking import Chunk
from kilin.languages import DOCUMENTS, MESSAGES
from kilin.retrievals.document_reading import (
    estimate_tokens,
    named_paths,
)
from kilin.source_views import SourceViewConflict
from kilin.tools import (
    CONFIRMATION_CHOICES,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_QUICK,
    ConfirmationPolicy,
    SourcePolicy,
    ToolContext,
    ToolPlan,
    ToolRequest,
    ToolResult,
    ToolRouting,
    ask_choice,
    check_choice,
    check_int,
    confirm_plan,
    reject_unknown,
)
from kilin.tools._registry import (
    TOOL_GENERATE_PAPER_SUMMARY,
    TOOL_PROJECT_SUMMARY,
)
from kilin.tools._shared.citations import inspect_citations
from kilin.tools._shared.document_notes import (
    NOTHING,
    take_notes,
)
from kilin.tools._shared.group_reading import (
    GroupReading, choose_group, reading_policy, role_fields,
)
from kilin.tools._shared.model_results import (
    incomplete_notice,
    partial_result,
)
from kilin.tools._shared.outputs import (
    OUTPUTS_FOLDER,
    load_output,
    output_files,
    publish_output_file,
    save_output_file,
    staged_output_file,
)
from kilin.tools._shared.planning import number_of
from kilin.tools._shared.references import (
    reference_entries,
)
from kilin.tools._shared.report_headlines import generate_headline
from kilin.tools._shared.report_numbers import DocumentNumbers
from kilin.tools._shared.report_selection import (
    TEMPLATE_CHOOSE, ReportEntry, ReportSelectionMessages,
    choose_report_template, report_entries, report_matches, report_routing,
    shipped_templates, sibling_report_entries, without_report_references,
)
from kilin.tools._shared.report_templates import (
    SCOPE_DOCUMENT,
    SECTION_SOURCE_CITATION,
    SECTION_SOURCE_NOTES,
    SECTION_SOURCE_REFERENCES,
    ReportCheck,
    ReportTemplate,
    TemplateSection,
    check_template_name,
    count_words,
    length_target,
    without_request,
)
from kilin.tools._shared.search_sources import discover_documents
from kilin.tools._shared.source_access import optional_source_bytes
from kilin.workspace_resources import (
    WorkspaceResource,
    templates_folder,
)
from . import _configuration as _config
from ._configuration import REFERENCE_LAYOUT, TEMPLATE_RULES
from ._report_template import (
    SHIPPED_TEMPLATES_DIR,
    check_report,
    load_template,
    section_problem,
)
from .languages import MESSAGES as _WORDS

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
_COMMON: Final = DOCUMENTS.common_words
_TEXTS: Final = MESSAGES.incomplete_answers

# One or more passage citations, with separators: " [1], [3]", "[2][24]".
# They are removed from the saved file, where passage numbers mean nothing.
_CITATION = re.compile(r"(?:\s*,?\s*\[\d+(?:\s*[,–-]\s*\d+)*\])+")
# An explicitly mentioned filename must prevent a loose "my paper" fallback.
_FILE_REFERENCE = re.compile(
    r"(?<![\w./-])[\w./-]+\.[a-z][a-z0-9_-]+"
    r"(?!(?:[\w/-]|\.[\w./-]))",
    flags=re.I,
)
# File types in outputs/ that can be a paper.
_SUFFIXES: Final[tuple[str, ...]] = (".pdf", ".doc", ".docx", ".md", ".txt")
# Templates described to the router, and characters of each description.
_ROUTED_TEMPLATES: Final[int] = 30
_ROUTED_DESCRIPTION: Final[int] = 120

# Unknown numbers named in one problem; the rest are only counted.
_NUMBERS_SHOWN: Final[int] = 8

# Prompt rule shared by the writing and the fixing prompts.
_NO_PLACEHOLDERS: Final[str] = (
    "Never write placeholders such as 'Author, A.', 'Title', 'Journal', "
    "'volume', 'pages', or '(year)'; leave out any detail the notes do not "
    "give."
)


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
        Roles that the paper may have; empty permits all.
    evidence_roles: tuple[str, ...]
        Roles that files linked to it may have; empty permits all.
    related_evidence: tuple[str, ...]
        Relations of the linked files that are read too; empty reads only
        the paper.

    """

    template: str = _config.DEFAULT_TEMPLATE
    part_tokens: int = _config.DEFAULT_PART_TOKENS
    repair_attempts: int = _config.DEFAULT_REPAIR_ATTEMPTS
    max_model_calls: int = _config.DEFAULT_MAX_MODEL_CALLS
    confirmation: ConfirmationPolicy = _config.DEFAULT_CONFIRMATION
    large_batches: int = _config.DEFAULT_LARGE_BATCHES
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
    return SummarySettings(
        template=check_template_name(
            where, data, "template", defaults.template
        ),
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
        **role_fields(
            data, where, defaults,
            "target_roles", "evidence_roles", "related_evidence",
        ),
    )


def source_policies(settings: SummarySettings) -> tuple[SourcePolicy, ...]:
    """Declare which files the tool may read with these settings.

    KíLín checks the roles and relations against those of the project.

    Parameters
    ----------
    settings: SummarySettings
        The validated settings.

    Returns
    -------
    tuple[SourcePolicy, ...]
        One policy, for the paper with its linked files.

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

    return shipped_templates(
        SHIPPED_TEMPLATES_DIR, settings.template, TOOL_GENERATE_PAPER_SUMMARY,
    )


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
    """Choose a file in ``outputs/``, or a source with its linked files.

    Parameters
    ----------
    request: ToolRequest
        The question, with the earlier turns it points back to.
    context: ToolContext
        KíLín's services.
    what: str
        Kind of report, for a question to the user: "research briefing".
    settings: SummarySettings
        The intent's settings.

    Returns
    -------
    GroupReading | str
        The paper with its passages, or the answer when none was chosen.

    Raises
    ------
    FileNotFoundError
        If a named file in ``outputs/`` is gone.
    ValueError
        If it cannot be read or has no text.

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
        """Load an ``outputs/`` file.

        Parameters
        ----------
        name: Path
            Its path in ``outputs/``.
        reason: str
            How it was chosen.

        Returns
        -------
        GroupReading
            The file with its passages. It is no source of the project, so
            it has no source services.

        """

        document = load_output(root, name)
        return GroupReading(document.path, document.passages,
                            (document.path,), (), reason)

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
        return _WORDS.NAME_OUTPUT
    if not qualified and len(bare) > 1:
        return _WORDS.SAME_NAME
    if qualified or bare:
        path = (qualified or bare)[0]
        # A question that names a source as well asks for something else
        # than a report on this file.
        view, known, cards = discover_documents(
            context, SourcePolicy(purpose="lookup"),
        )
        if not qualified and any(
            candidate.name.casefold() == path.name.casefold()
            for candidate in known
        ):
            return _WORDS.SOURCE_OR_OUTPUT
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
            ToolRequest(remainder, remainder), context.ask_router, known,
            selected=view.operation.inventory.selected,
            cards=cards, route=False, allow_revision=False,
        )
        if other.status != "project":
            return _WORDS.ONE_FILE
        return from_outputs(path, "named in the question")

    policy = source_policies(settings)[0]
    view, _, _ = discover_documents(
        context, SourcePolicy(target_roles=policy.target_roles),
    )
    # Files in outputs/ have no role: with required roles, "my paper" and
    # "this PDF" do not stand for them.
    sources = list(view.targets)
    has_file_name = bool(_FILE_REFERENCE.search(text))
    if (
        policy.target_roles is None
        and not has_file_name
        and _WORDS.OWN_PAPER.search(request.question)
        and not named_paths(request.question, sources, authors=True)
    ):
        if len(outputs) == 1:
            return from_outputs(outputs[0], "the only outputs file")

    if (policy.target_roles is None and not sources and not has_file_name
            and _WORDS.THIS_PDF.search(text)):
        pdfs = [path for path in outputs if path.suffix.lower() == ".pdf"]
        if len(pdfs) == 1:
            return from_outputs(pdfs[0], "the only outputs PDF")
        if len(pdfs) > 1:
            return _WORDS.SEVERAL_PDFS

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
    other: list[ReportEntry] | None, optional
        The templates of ``project_summary``, so that the answer can say
        that a named one is for the whole project. Defaults to ``None``.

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

    messages = ReportSelectionMessages(
        ambiguous=_WORDS.SEVERAL_TEMPLATES,
        invalid_named="{error}",
        unreadable_default=_WORDS.UNREADABLE_TEMPLATE,
        wrong_scope=_WORDS.PROJECT_TEMPLATE,
        no_templates=lambda: templates_answer(folder, other=other),
        no_chooser=lambda usable: "\n\n".join((
            _WORDS.WHICH_TEMPLATE.format(title=usable[0].title.lower()),
            templates_answer(folder, other=other),
        )),
        choice_prompt="Which template should the report use?",
    )
    return choose_report_template(
        question, TOOL_GENERATE_PAPER_SUMMARY, _templates(folder),
        other, default, choose, scope=SCOPE_DOCUMENT,
        load_default=partial(load_template, directory=folder),
        messages=messages,
    )


def _templates(folder: Path) -> list[ReportEntry]:
    """Read the project's templates for one paper.

    Parameters
    ----------
    folder: pathlib.Path
        The tool's templates folder in the project.

    Returns
    -------
    list[ReportEntry]
        Every template in the order of the file names, or what is wrong
        with it.

    """

    return report_entries(folder, TEMPLATE_RULES, SCOPE_DOCUMENT)


def templates_answer(
    folder: Path, *, other: list[ReportEntry] | None = None,
) -> str:
    """List report formats grouped by their owning tool.

    Parameters
    ----------
    folder: pathlib.Path
        The tool's templates folder in the project.
    other: list[ReportEntry] | None, optional
        The templates of ``project_summary``. Defaults to ``None``.

    Returns
    -------
    str
        The templates with their descriptions, those with a problem, and
        where the guide to the format is.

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
            "- " + _WORDS.NOT_USABLE.format(
                path=f"templates/{owner}/{name}.md", error=error)
            for name, template, error in entries if template is None
        )
        if owner == TOOL_GENERATE_PAPER_SUMMARY:
            parts += [
                _WORDS.TEMPLATES if lines else
                _WORDS.NO_TEMPLATES, "", *lines,
            ]
        elif lines:
            parts += [
                "", _WORDS.PROJECT_TEMPLATES, "",
                *lines, "", _WORDS.READ_EVERYTHING,
            ]
    if broken:
        parts += ["", _WORDS.BROKEN, "", *broken]
    parts += ["", _WORDS.HOW_TO if (folder / "README.md").is_file()
              else _WORDS.HOW_TO_SHIPPED]
    return "\n".join(parts)


def _template_check(
    question: str, folder: Path, other: list[ReportEntry],
) -> str:
    """Answer whether a template can be used.

    Parameters
    ----------
    question: str
        The question, which names the template.
    folder: pathlib.Path
        The tool's templates folder in the project.
    other: list[ReportEntry]
        The templates of ``project_summary``.

    Returns
    -------
    str
        Its sections and limits, or what is wrong with it; the list of all
        templates when the question names none.

    """

    named = report_matches(question, {
        TOOL_GENERATE_PAPER_SUMMARY: _templates(folder),
        TOOL_PROJECT_SUMMARY: other,
    })
    if len(named) > 1:
        paths = ", ".join(f"`templates/{owner}/{entry[0]}.md`"
                          for owner, entry in named)
        return _WORDS.SEVERAL_MATCH.format(paths=paths)
    for owner, (name, template, error) in named:
        path = f"templates/{owner}/{name}.md"
        if template is None:
            return _WORDS.NOT_USABLE.format(path=path, error=error)
        sections = []
        for section in template.sections:
            limit = (
                _WORDS.LIMIT_WORDS.format(
                    low=section.words[0], high=section.words[1])
                if section.words
                else _WORDS.LIMIT_ITEMS.format(
                    low=section.items[0], high=section.items[1])
                if section.items
                else section.source
            )
            sections.append(f"- {section.name} ({limit})")
        return "\n".join([
            _WORDS.USABLE.format(title=template.title, path=path),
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
        write_words=_WORDS.WRITE_WORDS, for_words=_WORDS.FOR_WORDS,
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
        The paper's path in the project, for its name and type. Defaults to
        ``file``.
    original: bytes | None, optional
        The paper's content, when it is a source of the project. Defaults to
        ``None``, which reads ``file``.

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
    fallback = _WORDS.NO_TITLE.format(
        name=identity.name if identity else _WORDS.THE_PAPER)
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
        for name in re.split(
            rf";|,| {_COMMON.AND} ", str(raw_author or ""))
        if name.strip() and not name.strip().lower().startswith(
            _WORDS.FOR_SOMEBODY)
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
    year = _WORDS.PUBLISHED.search(first)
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
        word.isdigit() or word.casefold() in _config.ORGANISATION_WORDS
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
        The first ``BEGINNING_CHARACTERS`` characters of the first
        ``BEGINNING_PASSAGES`` passages.

    """

    opening = passages[:_config.BEGINNING_PASSAGES]
    return "\n".join(chunk.text for chunk in opening)[
        :_config.BEGINNING_CHARACTERS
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
        common words in ``COMMON_WORDS``.

    """

    return [
        word
        for word in re.findall(r"[a-z]{4,}", text.casefold())
        if word not in _config.COMMON_WORDS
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
        the first ``EARLIER_SECTION_WORDS`` words of each.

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
        + " ".join(content.split()[:_config.EARLIER_SECTION_WORDS])
        + " ..."
        for heading, content in written
    )
    user = f"""Write the "{section.name}" section of a {template.title} of
{name}.

What it contains: {section.guidance}
Length: {length_target(section)}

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

    low, high = section.items or _config.DEFAULT_REFERENCE_ITEMS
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

Rewrite the "{section.name}" section so it has {length_target(section)}. Keep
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
    note = f"*{_WORDS.WRITTEN_BY.format(name=source.name)}*"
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
        If every part was read, but none gave a note that cites a passage.

    """

    summary: dict[str, object] = {"name": "generate_paper_summary"}
    template = _requested_template(settings, request, context, summary)
    if isinstance(template, ToolResult):
        return template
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
    if not passages:
        summary["member_coverage"] = chosen.coverage(())
        context.done("No indexed passages", evidence_count=0)
        return ToolResult(_TEXTS.NO_PASSAGES + " " + chosen.notice(()),
                          (), summary)
    context.trace.emit(
        "tool.generate_paper_summary.loaded",
        component="tool",
        data={
            "paper": path.as_posix(),
            "reason": chosen.reason,
            "passages": len(passages),
            "template": template.name,
        },
        turn_id=context.trace_turn_id,
    )

    parts = chosen.parts(settings.part_tokens)
    to_read = parts[: settings.max_model_calls]
    plan = _plan(chosen, template, parts, to_read, context)
    choice, asked = confirm_plan(
        plan, settings.confirmation, settings.large_batches, context
    )
    summary.update(
        {
            "paper": path.as_posix(),
            "reason": chosen.reason,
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
            _WORDS.CANCELLED.format(name=path.name),
            (),
            summary,
        )

    chosen.validate()
    started = perf_counter()
    quick = choice == PLAN_CHOICE_QUICK
    reading = _read(
        chosen, template, parts[:1] if quick else to_read, context,
        quick=quick,
    )
    read = len(reading.indices)
    summary["member_coverage"] = reading.coverage
    if not reading.note_count:
        if reading.failures:
            return partial_result(
                ToolResult(
                    _WORDS.NO_NOTES,
                    (), {**summary, "valid": False, "saved": None,
                         "saved_pdf": None, "passages_read": read},
                ), reading.failures, completed=False,
            )
        raise IncompleteModelResponse(
            _WORDS.NO_CITED_NOTES,
            reason="no_notes",
        )

    # A template asks for findings, also of a document that has none. What
    # the model then invents are mostly measured values.
    known = DocumentNumbers([
        path.name, *(" ".join(filter(None, (c.section, c.symbol, c.text)))
                     for c in passages),
    ])
    report = _write_report(chosen, template, reading, known, settings, context)
    checks = _check(report, template, known, path.name, context)
    if checks.approved is not None:
        summary["validation_override"] = checks.approved
    # A partial report names the numbers itself, without asking.
    if (not checks.structure.valid or checks.omissions or report.failures or (
        checks.numbers and not reading.incomplete
    )) and not (
        (report.failures and report.accepted) or checks.approved
    ):
        return _not_saved(
            report, reading, checks, perf_counter() - started, context,
            summary,
        )

    saved = _save(report, chosen, template, reading, checks, context)
    summary.update(
        {
            "passages_read": read,
            "notes": reading.note_count,
            "valid": not checks.problems and not report.partial,
            "reading_complete": not reading.incomplete,
            "problems": checks.problems,
            "repairs": len(report.fixes),
            "saved": saved.file.as_posix(),
            "saved_pdf": saved.pdf.as_posix() if saved.pdf else None,
            "seconds": round(perf_counter() - started, 1),
            "model": context.model_id,
        }
    )
    if report.partial:
        summary.update({
            "status": "partial", "reason": "item_completion",
            "message": "Report reading or report items are incomplete.",
            "incomplete_items": report.failures,
        })
    elif checks.approved:
        summary.update({
            "status": "partial", "reason": "report_validation",
            "message": "Report saved with approved validation warnings.",
        })
    context.trace.emit(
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
        f"Saved {saved.file.as_posix()}"
        + (" with validation warnings" if checks.approved else ""),
        evidence_count=read,
    )

    # The answer says where the files are and then shows the saved file
    # itself, so the chat and the file never differ. Checks and fixes are
    # recorded in the turn and the trace.
    lead = saved.note
    if read < len(passages):
        lead += " " + (_WORDS.QUICK if quick else _WORDS.READ_PART).format(
            read=read, number=len(passages))
    evidence = tuple(
        _chunk_evidence(chunk, index + 1)
        for index, chunk in enumerate(passages)
        if index in reading.indices
    )
    return ToolResult(
        f"{lead}\n\n---\n\n{saved.text.strip()}", evidence, summary
    )


def _requested_template(
    settings: SummarySettings, request: ToolRequest, context: ToolContext,
    summary: dict[str, object],
) -> ReportTemplate | ToolResult:
    """Return the template to use, or the answer when there is none.

    A question about the templates themselves is answered here, too: which
    ones the project has, and whether one can be used.

    Parameters
    ----------
    settings: SummarySettings
        The intent's settings.
    request: ToolRequest
        The question.
    context: ToolContext
        KíLín's services.
    summary: dict[str, object]
        The result summary, which notes what was answered.

    Returns
    -------
    ReportTemplate | ToolResult
        The template, or the tool's result without one.

    """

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
        if context.choose is not None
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
        return ToolResult(_WORDS.NO_TEMPLATE, (), summary)
    return template


def _plan(
    chosen: GroupReading, template: ReportTemplate, parts: list[list[int]],
    to_read: list[list[int]], context: ToolContext,
) -> ToolPlan:
    """Describe the work for the user, with estimated times.

    Parameters
    ----------
    chosen: GroupReading
        The paper with its passages.
    template: ReportTemplate
        The template.
    parts: list[list[int]]
        Passage indices of every part of the paper.
    to_read: list[list[int]]
        The parts that the settings allow to read.
    context: ToolContext
        KíLín's services (``model_id``).

    Returns
    -------
    ToolPlan
        What is read and written; the quick version reads the first part.

    """

    path = chosen.anchor
    texts = [chunk.text for chunk in chosen.chunks]
    paper_tokens = sum(estimate_tokens(text) for text in texts)
    return ToolPlan(
        tool="generate_paper_summary",
        summary=(
            f"Summarize {path.name} as a {template.title}: read "
            f"{number_of(len(texts), 'passage')} in "
            f"{number_of(len(parts), 'part')}, then write "
            f"{number_of(len(template.sections), 'section')}."
        ),
        scope=f"{path.as_posix()} ({chosen.reason})",
        items=len(texts),
        batches=len(parts),
        batches_to_run=len(to_read),
        estimated_seconds=round(
            _estimate(to_read, texts, template), 1
        ),
        quick_items=len(parts[0]),
        quick_seconds=round(
            _estimate(parts[:1], texts, template), 1
        ),
        details=tuple(filter(None, (
            f"About {paper_tokens:,} tokens",
            chosen.files(),
            f"Saved to {OUTPUTS_FOLDER}/{path.stem}_summary.md",
            f"Model: {context.model_id}",
        ))),
    )


@dataclass(frozen=True, slots=True)
class _Reading:
    """The notes of a paper, and what they come from.

    Attributes
    ----------
    notes: list[tuple[int, list[str]]]
        Number and cited notes of each part that was read.
    indices: set[int]
        Indices of the passages that were read.
    coverage: list[dict[str, object]]
        How much was read of each file of the reading group.
    notice: str
        The same as a sentence; empty when all was read.
    failures: list[dict[str, object]]
        Parts without a complete reply.

    """

    notes: list[tuple[int, list[str]]]
    indices: set[int]
    coverage: list[dict[str, object]]
    notice: str
    failures: list[dict[str, object]]

    @property
    def incomplete(self) -> bool:
        """Whether some of the files was not read.

        Returns
        -------
        bool
            True when a file of the reading group is not complete.

        """

        return any(not row["complete"] for row in self.coverage)

    @property
    def note_count(self) -> int:
        """Return the number of notes.

        Returns
        -------
        int
            The notes of all parts.

        """

        return sum(len(lines) for _, lines in self.notes)


def _read(
    chosen: GroupReading, template: ReportTemplate, parts: list[list[int]],
    context: ToolContext, *, quick: bool,
) -> _Reading:
    """Take notes for the template's sections from the parts of a paper.

    Parameters
    ----------
    chosen: GroupReading
        The paper with its passages.
    template: ReportTemplate
        The template.
    parts: list[list[int]]
        Passage indices of the parts to read.
    context: ToolContext
        KíLín's services.
    quick: bool
        Whether only the first part is read.

    Returns
    -------
    _Reading
        The notes, with the numbers of the paper's passages.

    """

    passages = chosen.chunks
    failures: list[dict[str, object]] = []
    notes = take_notes(
        _notes_task(template),
        chosen.anchor.name,
        [chunk.text for chunk in passages],
        parts,
        context,
        what="paper",
        whole=not quick and all(
            row["complete"] for row in chosen.coverage(
                i for part in parts for i in part
            )
        ),
        failures=failures,
        paths=[c.path for c in passages],
        passages=passages,
    )
    read = {index for number, _ in notes for index in parts[number - 1]}
    # Label notes by member before synthesis; citation numbers stay global.
    if len(chosen.members) > 1:
        notes = [(n, [
            f"{line} (physical source: "
            f"{passages[parts[n - 1][0]].path.as_posix()})"
            for line in lines
        ]) for n, lines in notes]
    return _Reading(
        notes, read, chosen.coverage(read), chosen.notice(read), failures
    )


@dataclass(slots=True)
class _Report:
    """The pieces of a report.

    Attributes
    ----------
    headline: str
        The headline, or the template's title without one.
    sections: list[tuple[str, str]]
        Name and text of every section. One that could not be written says
        why.
    accepted: list[tuple[str, str]]
        The sections that the model or the code completed, with the text
        that they have in ``sections``.
    fixes: list[str]
        The problems that the model was asked to fix.
    omissions: list[str]
        Why a list of references is missing.
    failures: list[dict[str, object]]
        Parts of the paper and pieces of the report that are not complete.
    partial: bool
        Whether something of the paper or the report is missing.
    draft: str
        The report's text.

    """

    headline: str
    sections: list[tuple[str, str]]
    accepted: list[tuple[str, str]]
    fixes: list[str]
    omissions: list[str]
    failures: list[dict[str, object]]
    partial: bool = False
    draft: str = ""


def _write_report(
    chosen: GroupReading, template: ReportTemplate, reading: _Reading,
    known: DocumentNumbers, settings: SummarySettings, context: ToolContext,
) -> _Report:
    """Write the headline and each section from the notes.

    Python owns the structure: the model writes the headline and each
    section separately, and each piece is checked against its limit.

    Parameters
    ----------
    chosen: GroupReading
        The paper with its passages.
    template: ReportTemplate
        The template.
    reading: _Reading
        The notes.
    known: DocumentNumbers
        The numbers that the paper contains.
    settings: SummarySettings
        The intent's settings.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    _Report
        The pieces and what is missing.

    """

    path, passages, notes = chosen.anchor, chosen.chunks, reading.notes
    report = _Report(template.title, [], [], [], [], [*reading.failures])
    try:
        report.headline, report.fixes = _write_headline(
            template, path.name, notes, context,
            repair_attempts=settings.repair_attempts,
        )
    except IncompleteModelResponse as error:
        report.failures.append({"item": _WORDS.HEADLINE, **error.to_dict()})
    # The citation and the references are those of the paper, not those of
    # the files linked to it. A source gives its content through its
    # services; only a file in outputs/ is opened by its path.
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
                    report.omissions.append(problem)
                    report.sections.append((section.name, content))
                    continue
            else:
                content, section_fixes = _write_section(
                    template, section, path.name, notes, report.accepted,
                    settings, context, known,
                    incomplete_reading=reading.incomplete,
                )
                report.fixes.extend(section_fixes)
            if section.source == SECTION_SOURCE_NOTES:
                cited = inspect_citations(content, len(passages))
                invalid = set(cited.invalid_numbers) | (
                    cited.valid - {i + 1 for i in reading.indices}
                )
                if invalid or cited.invalid_groups:
                    raise IncompleteModelResponse(
                        _WORDS.UNREAD_CITED,
                        reason="invalid_output", raw_text=content,
                    )
            report.accepted.append((section.name, content))
        except IncompleteModelResponse as error:
            report.failures.append({"item": section.name, **error.to_dict()})
            content = f"*{_WORDS.NOT_COMPLETED.format(why=error)}*"
        # The report shows what is missing; later sections do not see it.
        report.sections.append((section.name, content))

    if template.max_total_words:
        report.sections = _fit_total(report.sections, template)
        # No check reads what was cut.
        saved = dict(report.sections)
        report.accepted = [(name, saved[name]) for name, _ in report.accepted]
    if report.failures:
        _drop_invalid(report, template)
    report.partial = bool(report.failures) or reading.incomplete
    report.draft = _draft(report.headline, report.sections, template)
    return report


def _drop_invalid(report: _Report, template: ReportTemplate) -> None:
    """Replace the sections outside their limits in a report with failures.

    A partial report may contain validated sections and explicit omissions,
    never an unmarked invalid section rescued by another's failure.

    Parameters
    ----------
    report: _Report
        The report after any document-wide shortening; it is changed.
    template: ReportTemplate
        The template.

    """

    accepted = {name for name, _ in report.accepted}
    for index, (section, (name, content)) in enumerate(
        zip(template.sections, report.sections)
    ):
        if name not in accepted:
            continue
        problem = section_problem(section, content)
        if problem:
            report.failures.append({
                "item": name, "message": problem,
                "reason": "report_validation",
            })
            report.sections[index] = (
                name, f"*{_WORDS.NOT_COMPLETED.format(why=problem)}*")
            accepted.remove(name)
    report.accepted = [(name, text) for name, text in report.accepted
                       if name in accepted]


@dataclass(frozen=True, slots=True)
class _Checks:
    """What the checks found in a report.

    Attributes
    ----------
    structure: ReportCheck
        Its headline, its sections and their limits.
    omissions: list[str]
        Why a list of references is missing.
    numbers: list[str]
        Per piece, the numbers that the paper does not contain.
    approved: bool | None
        Whether the user wants the report saved despite its problems;
        None when it has none or cannot be saved with them.

    """

    structure: ReportCheck
    omissions: list[str]
    numbers: list[str]
    approved: bool | None = None

    @property
    def problems(self) -> list[str]:
        """Return all problems, one sentence each.

        Returns
        -------
        list[str]
            Of the structure, the references and the numbers.

        """

        return self.structure.problems() + self.omissions + self.numbers


def _check(
    report: _Report, template: ReportTemplate, known: DocumentNumbers,
    name: str, context: ToolContext,
) -> _Checks:
    """Check the whole report and ask about problems that can be accepted.

    Parameters
    ----------
    report: _Report
        The report.
    template: ReportTemplate
        The template.
    known: DocumentNumbers
        The numbers that the paper contains.
    name: str
        The paper's file name.
    context: ToolContext
        KíLín's services (``choose``, ``progress``, ``trace``).

    Returns
    -------
    _Checks
        The problems and what the user decided.

    """

    context.progress("Checking the template")
    structure = check_report(report.draft, template)
    from_notes = {
        section.name for section in template.sections
        if section.source == SECTION_SOURCE_NOTES
    }
    numbers = [problem for problem in (
        numbers_problem(part, content, known, name)
        for part, content in (("The headline", report.headline), *(
            item for item in report.accepted if item[0] in from_notes
        ))
    ) if problem]
    context.trace.emit(
        "tool.generate_paper_summary.checked",
        component="tool",
        data={
            "checks": [report.fixes, structure.problems(), report.omissions,
                       numbers],
            "repairs": len(report.fixes),
            "valid": structure.valid,
        },
        turn_id=context.trace_turn_id,
    )

    checks = _Checks(structure, report.omissions, numbers)
    # A missing bibliography can be disclosed without losing useful
    # synthesis. Never approve a bibliography-only omission, structural
    # errors, failed model calls, invalid citations or incomplete reading.
    has_summary = any(part in from_notes for part, _ in report.accepted)
    can_approve = (
        bool(checks.problems)
        and (structure.valid or structure.only_length_problems)
        and not report.partial and bool(report.accepted)
        and (not checks.omissions or has_summary)
    )
    if not can_approve:
        return checks
    return replace(checks, approved=context.choose is not None and ask_choice(
        "The report has the following validation warnings:\n\n"
        + "\n".join(f"\u2022 {problem}" for problem in checks.problems)
        + ("\n\nUnavailable references will remain explicitly marked."
           if checks.omissions else "")
        + "\n\nSave the report despite these warnings?",
        ("Save report anyway",), context,
    ) == 0)


def _not_saved(
    report: _Report, reading: _Reading, checks: _Checks, seconds: float,
    context: ToolContext, summary: dict[str, object],
) -> ToolResult:
    """Return the result of a report that is not good enough to save.

    Parameters
    ----------
    report: _Report
        The report.
    reading: _Reading
        The notes that it was written from.
    checks: _Checks
        Its problems.
    seconds: float
        Time since the reading began.
    context: ToolContext
        KíLín's services.
    summary: dict[str, object]
        The result summary, which gets the problems.

    Returns
    -------
    ToolResult
        The problems, without evidence and files.

    """

    read = len(reading.indices)
    summary.update({
        "status": "incomplete",
        "reason": "report_validation",
        "message": "The generated report failed its template checks.",
        "valid": False,
        "problems": checks.problems,
        "repairs": len(report.fixes),
        "passages_read": read,
        "notes": reading.note_count,
        "saved": None,
        "saved_pdf": None,
        "seconds": round(seconds, 1),
        "model": context.model_id,
    })
    context.trace.emit(
        "tool.generate_paper_summary.incomplete", component="tool",
        data=summary, turn_id=context.trace_turn_id,
    )
    context.done(
        "Report validation failed; no file saved", evidence_count=0
    )
    return partial_result(
        ToolResult(
            _WORDS.NOT_VALID + "\n\n"
            + "\n".join(f"- {problem}" for problem in checks.problems),
            (), summary,
        ), report.failures, completed=False,
    )


@dataclass(frozen=True, slots=True)
class _Saved:
    """A saved report.

    Attributes
    ----------
    file: Path
        The Markdown file in the project.
    text: str
        Its text.
    pdf: Path | None
        The PDF next to it, if any.
    note: str
        What the answer says about the files.

    """

    file: Path
    text: str
    pdf: Path | None
    note: str


def _save(
    report: _Report, chosen: GroupReading, template: ReportTemplate,
    reading: _Reading, checks: _Checks, context: ToolContext,
) -> _Saved:
    """Save the report, with a PDF when it is complete.

    The file says itself what is missing or wrong, and its name does, too.

    Parameters
    ----------
    report: _Report
        The report.
    chosen: GroupReading
        The paper with its passages.
    template: ReportTemplate
        The template.
    reading: _Reading
        The notes that the report was written from.
    checks: _Checks
        Its problems and what the user decided.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    _Saved
        The files.

    """

    path = chosen.anchor
    text = summary_file_text(report.draft, path)
    if reading.notice:
        text += "\n\n" + reading.notice + "\n"
    if len(chosen.members) > 1:
        # Keep saved reports interpretable without the conversation turn.
        sources = []
        for member in chosen.members:
            numbers = [str(i + 1) for i in sorted(reading.indices)
                       if chosen.chunks[i].path == member]
            if numbers:
                sources.append(f"- {member.as_posix()}: {', '.join(numbers)}")
        text += f"\n\n{_WORDS.CITED_FILES}\n" + "\n".join(sources)
    suffix, done = "_summary.md", _WORDS.DONE
    if checks.approved:
        suffix, done = "_summary_with_warnings.md", _WORDS.DONE_WITH_WARNINGS
        heading, _, body = text.partition("\n\n")
        text = (
            heading
            + f"\n\n*{_WORDS.SAVED_ANYWAY}*\n\n"
            + "\n".join(f"- {problem}" for problem in checks.problems)
            + "\n\n" + body
        )
    elif report.partial:
        suffix, done = "_summary_partial.md", _WORDS.DONE_IN_PART
        text = (
            f"> {_WORDS.PARTIAL}\n\n"
            + "".join(f"> {problem}\n\n" for problem in checks.numbers)
            + text + (incomplete_notice(report.failures)
                      if report.failures else "")
            + "\n"
        )
    chosen.validate()
    saved = save_output_file(
        context.project_root, path.stem + suffix, text,
        validate=context.validate_publication,
    )
    context.trace.emit(
        "tool.generate_paper_summary.saved",
        component="tool",
        data={"file": saved.as_posix()},
        turn_id=context.trace_turn_id,
    )
    # A partial draft must not replace the completed report or its PDF.
    pdf, pdf_note = (
        (None, _WORDS.NO_PDF)
        if report.partial
        else _write_pdf(text, saved, template, context,
                        validate=chosen.validate)
    )
    files = f"`{saved.as_posix()}`"
    if pdf:
        files = _WORDS.TWO_FILES.format(
            file=saved.as_posix(), pdf=pdf.as_posix())
    note = done.format(
        report=template.title.lower(), name=path.name, files=files)
    return _Saved(
        saved, text, pdf, f"{note} {pdf_note}" if pdf_note else note
    )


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
    repair_attempts: int = _config.DEFAULT_REPAIR_ATTEMPTS,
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
        Most rewrites after the first draft. Defaults to the packaged
        setting.

    Returns
    -------
    tuple[str, list[str]]
        The headline and the problems that were sent for fixing. A template
        without a headline limit gives its title without a model call. A
        headline that is still too long is returned as well: the user can
        accept it.

    Raises
    ------
    IncompleteModelResponse
        If there is no usable headline.

    """

    if not template.headline_characters:
        return template.title, []

    system, prompt = headline_prompt(template, name, notes)
    return generate_headline(
        context.instruct(system), prompt, template.headline_characters,
        repair_attempts, context.ask_model, context.progress,
        max_tokens=_config.HEADLINE_TOKENS,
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
        Whether parts of the paper were not read: the prompt then says that
        missing notes do not mean that the paper is silent. Defaults to
        ``False``.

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

    low, high = section.items or _config.DEFAULT_REFERENCE_ITEMS
    if not entries:
        return (
            f"*{_WORDS.NO_REFERENCES}*",
            _WORDS.NO_REFERENCES_FOR.format(section=section.name),
        )

    system, prompt = references_prompt(
        template, section, name, notes, entries
    )
    reply = context.ask_model(system, prompt, _config.REFERENCES_TOKENS)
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
    validate: Callable[[], None] | None, optional
        Checks that the sources are still the same, before the PDF gets its
        name. Defaults to ``None``.

    Returns
    -------
    tuple[pathlib.Path | None, str | None]
        The PDF's project path, or None when there is no writer or it
        failed; and a note for the answer when the PDF is longer than one
        page or could not be written.

    Raises
    ------
    SourceViewConflict
        If the sources have changed in the meantime.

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
            if context.validate_publication is not None:
                context.validate_publication()
            pdf = publish_output_file(
                context.project_root, f"{saved.stem}.pdf", staged
            )
    except SourceViewConflict:
        raise
    except Exception as error:  # The Markdown is saved either way.
        return None, _WORDS.PDF_FAILED.format(error=error)

    context.trace.emit(
        "tool.generate_paper_summary.pdf",
        component="tool",
        data={"file": pdf.as_posix(), "pages": pages},
        turn_id=context.trace_turn_id,
    )
    if pages > 1:
        return pdf, _WORDS.LONG_PDF.format(pages=pages)

    return pdf, None


def _paper_file(path: Path, context: ToolContext) -> Path | None:
    """Return the file on the disk of a chosen file in ``outputs/``.

    Parameters
    ----------
    path: Path
        Its path in the project.
    context: ToolContext
        KíLín's services (``project_root``).

    Returns
    -------
    Path | None
        The file; None when it is not in ``outputs/``, or a link is on the
        way.

    """

    root = context.project_root
    candidate = root / path
    folder = root / OUTPUTS_FOLDER
    if (path.parts and path.parts[0] == OUTPUTS_FOLDER
            and candidate.is_file() and not candidate.is_symlink()
            and candidate.resolve().is_relative_to(folder.resolve())
            and not is_linked(folder)):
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
    """Estimate the length of a section's reply, for the plan.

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

    return _config.SECTION_REPLY_TOKENS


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
        Seconds to read the parts, then one call for the headline and one
        per written section, each with all the notes in its prompt. No call
        is limited by them.

    """

    reading = _config.SPEED.seconds(
        len(parts) * _config.PART_PROMPT_TOKENS
        + sum(estimate_tokens(texts[index]) for part in parts
              for index in part),
        len(parts) * _config.NOTE_REPLY_TOKENS,
        calls=len(parts),
    )
    notes = len(parts) * _config.NOTE_REPLY_TOKENS * _config.REPLY_SHARE
    written = [
        section
        for section in template.sections
        if section.source != SECTION_SOURCE_CITATION
    ]
    # The headline is written from the notes, too; its reply is short.
    prompts = len(written) + (1 if template.headline_characters else 0)
    return reading + _config.SPEED.seconds(
        prompts * (notes + _config.SECTION_PROMPT_TOKENS),
        sum(
            _config.REFERENCES_REPLY_TOKENS
            if section.source == SECTION_SOURCE_REFERENCES
            else _section_reply_estimate(section) * _config.REPLY_SHARE
            for section in written
        ),
        calls=len(written),
    )
