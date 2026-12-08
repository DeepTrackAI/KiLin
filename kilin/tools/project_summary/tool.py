"""Tool ``project_summary``: one report on all the documents of a project.

A project template (``scope: project``) says what the report holds:
sections written from all documents, and per-document sections listing the
documents that meet a condition. The tool:

1. Chooses the uniquely named project template or asks the user through
   the shared GUI choice protocol, validating the returned choice.
2. Plans the work (one call per document, one per section) and asks
   before a large run; the quick version reads a shorter excerpt of each
   logical group (anchor card and original physical passages).
3. Maps each selected logical group (``_documents``, ``_mapping``):
   notes for each section, and checked per-document answers.
4. Writes the report (``_reduce``), checks its structure and completeness,
   and saves it to ``outputs/``. Failed or omitted documents make the result
   partial, with coverage disclosed in the saved report and result metadata.

Key Features
------------

- **Whole-project scope**

    Accepted independent anchors are enumerated before report limits.
    Related evidence shares an anchor budget; unread members are disclosed.

- **Any project template**

    Shipped or written by the user, chosen by name or from a list.

- **Checked**

    Per-document entries need evidence; sections are checked against
    their limits.

Module Structure
----------------

- ``ProjectSummarySettings`` and ``parse_settings``

    The settings of ``project_summary`` in a project type.

- ``SHIPPED_TEMPLATES_DIR``, ``TEMPLATE_CHOOSE`` and
  ``workspace_resources``

    The project templates shipped with KíLín, and their installation.

- ``project_templates``, ``choose_template`` and ``routing``

    The project's project templates, the one a question asks for, and the
    routing they add.

- ``run``

    Write the report and save it.

Examples
--------
>>> from kilin.tools.project_summary import parse_settings
>>> parse_settings({"template": "project_overview"}, "x").template
'project_overview'

"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import re
from typing import Final

from kilin._model_completion import strip_thinking
from kilin.chunking import Chunk
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools import (
    ToolContext,
    ToolRequest,
    ToolResult,
    ToolRouting,
    SourcePolicy,
    check_source_ids,
    require_source_services,
    check_choice,
    check_int,
    reject_unknown,
)
from kilin.tools import save_output_file
from kilin.tools import (
    CONFIRMATION_CHOICES,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_QUICK,
    ToolPlan,
    ask_choice,
    confirm_plan,
)
from kilin.tools._registry import TOOL_PROJECT_SUMMARY
from kilin.tools._shared.group_reading import reading_policy
from kilin.tools._shared.report_selection import (
    ReportEntry,
    report_entries,
    select_report_matches,
    sibling_report_entries,
)
from kilin.tools._shared.report_templates import (
    SCOPE_PROJECT,
    SECTION_SOURCE_DOCUMENTS,
    SECTION_SOURCE_KEY_DOCUMENTS,
    SECTION_SOURCE_NOTES,
    SECTION_SOURCE_PER_DOCUMENT,
    ReportTemplate,
    TemplateSection,
    check_report,
    load_template,
    section_problem,
)
from . import _configuration as _config
from ._documents import (
    DocumentExcerpt,
    ProjectDocument,
    group_documents,
    physical_citations,
    prepare_excerpt,
    query_words,
)
from ._mapping import (
    CHECK_NO,
    CHECK_UNCLEAR,
    CHECK_YES,
    DocumentNotes,
    map_prompt,
    parse_notes,
    quote_found,
    template_texts,
    topics,
)
from ._reduce import (
    agreement_problem,
    chosen_numbers,
    citation_problem,
    statement_citation_problem,
    cite_document_names,
    clean_citations,
    support_problem,
    condense_prompt,
    coverage_problem,
    documents_line,
    documents_list,
    fix_prompt,
    fitted_headline,
    headline_fix_prompt,
    headline_prompt,
    key_documents_prompt,
    note_groups,
    numeric_support_problem,
    per_document_markdown,
    physical_marker,
    section_prompt,
)
from kilin.workspace_resources import (
    WorkspaceResource,
    template_resource,
    templates_folder,
)

__all__ = [
    "SHIPPED_TEMPLATES_DIR",
    "TEMPLATE_CHOOSE",
    "ProjectSummarySettings",
    "source_policies",
    "choose_template",
    "parse_settings",
    "project_templates",
    "routing",
    "run",
    "workspace_resources",
]

# Project templates shipped with KíLín.
SHIPPED_TEMPLATES_DIR: Final[Path] = Path(__file__).parent / "templates"
# The ``template`` value using any project template of the project.
TEMPLATE_CHOOSE: Final[str] = "choose"
_TEMPLATE_NAME = re.compile(r"[A-Za-z0-9][\w-]*")
_WRITE_WORDS: Final[str] = (
    r"\b(?:write|prepare|make|generate|create|produce|draft|fill(?:\s+in)?|"
    r"do|give\s+me|build)\b[^\n]{0,60}?"
)
_FOR_WORDS: Final[str] = r"\s+(?:of|for|on|from|about|across)\b"
_ROUTED_DESCRIPTION: Final[int] = 120
# Characters of a document's other notes standing in for a missing note in
# a section covering all documents.
_FALLBACK_NOTE: Final[int] = 400
# Bound the filenames and unresolved evidence shown in a saved report.
_OMITTED_NAMES_SHOWN: Final[int] = 10
_UNCERTAIN_SHOWN: Final[int] = 10


@dataclass(frozen=True, slots=True)
class ProjectSummarySettings:
    """Settings of ``project_summary`` in a project type.

    Attributes
    ----------
    template: str
        The project template's file name without ``.md``, or
        ``TEMPLATE_CHOOSE`` to use the one the question names or the user
        chooses.
    document_tokens: int
        Aggregate approximate excerpt tokens per logical group (300-16000).
    max_documents: int
        Most independent anchors (1-2000); others are reported as omitted.
    repair_attempts: int
        Rewrites of a section that misses its limits (0-4).
    confirmation: str
        ``always``, ``when_large`` or ``never``.
    large_batches: int
        With ``when_large``, plans with more model calls than this ask
        first (0-1000).
    target_roles: tuple[str, ...]
        Eligible independent anchors; empty imposes no role filter.
    evidence_roles: tuple[str, ...]
        Eligible supporting member roles; empty imposes no role filter.
    related_evidence: tuple[str, ...]
        Accepted relations to expand; empty reads only each anchor.

    """

    template: str = _config.DEFAULT_TEMPLATE
    document_tokens: int = _config.DEFAULT_DOCUMENT_TOKENS
    max_documents: int = _config.DEFAULT_MAX_DOCUMENTS
    repair_attempts: int = _config.DEFAULT_REPAIR_ATTEMPTS
    confirmation: str = _config.DEFAULT_CONFIRMATION
    large_batches: int = _config.DEFAULT_LARGE_BATCHES
    target_roles: tuple[str, ...] = _config.DEFAULT_TARGET_ROLES
    evidence_roles: tuple[str, ...] = _config.DEFAULT_EVIDENCE_ROLES
    related_evidence: tuple[str, ...] = _config.DEFAULT_RELATED_EVIDENCE


def parse_settings(data: dict, where: str) -> ProjectSummarySettings:
    """Validate ``project_summary`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    ProjectSummarySettings
        Validated settings.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range, or the template is not a
        plain file name.

    """

    reject_unknown(
        where, data,
        ("template", "document_tokens", "max_documents", "repair_attempts",
         "confirmation", "large_batches", "target_roles",
         "evidence_roles", "related_evidence"),
    )
    defaults = ProjectSummarySettings()
    template = data.get("template", defaults.template)
    if not isinstance(template, str) or not _TEMPLATE_NAME.fullmatch(
        template
    ):
        raise ValueError(
            f"{where!r} template must be a template file name without .md."
        )
    return ProjectSummarySettings(
        template=template,
        document_tokens=check_int(
            where, data, "document_tokens", defaults.document_tokens,
            300, 16000,
        ),
        max_documents=check_int(
            where, data, "max_documents", defaults.max_documents, 1, 2000
        ),
        repair_attempts=check_int(
            where, data, "repair_attempts", defaults.repair_attempts, 0, 4
        ),
        confirmation=check_choice(
            where, data, "confirmation", defaults.confirmation,
            CONFIRMATION_CHOICES,
        ),
        large_batches=check_int(
            where, data, "large_batches", defaults.large_batches, 0, 1000
        ),
        target_roles=check_source_ids(
            where, data, "target_roles", defaults.target_roles,
        ),
        evidence_roles=check_source_ids(
            where, data, "evidence_roles", defaults.evidence_roles,
        ),
        related_evidence=check_source_ids(
            where, data, "related_evidence", defaults.related_evidence,
        ),
    )


def source_policies(
    settings: ProjectSummarySettings,
) -> tuple[SourcePolicy, ...]:
    """Declare the report policy for accepted vocabulary validation.

    Parameters
    ----------
    settings: ProjectSummarySettings
        Validated report tool settings.

    """
    return (reading_policy(settings.target_roles, settings.evidence_roles,
                           settings.related_evidence),)


def workspace_resources(
    settings: ProjectSummarySettings,
) -> tuple[WorkspaceResource, ...]:
    """Declare the project templates one configured intent needs.

    Parameters
    ----------
    settings: ProjectSummarySettings
        Validated tool configuration.

    Returns
    -------
    tuple[WorkspaceResource, ...]
        Every shipped project template for ``TEMPLATE_CHOOSE``; otherwise
        the named one when it is shipped, else none (a template the user
        provides).

    """

    if settings.template == TEMPLATE_CHOOSE:
        sources = sorted(SHIPPED_TEMPLATES_DIR.glob("*.md"))
    else:
        source = SHIPPED_TEMPLATES_DIR / f"{settings.template}.md"
        sources = [source] if source.exists() else []
    return tuple(
        template_resource(source, TOOL_PROJECT_SUMMARY)
        for source in sources
    )


def project_templates(folder: Path) -> list[ReportEntry]:
    """Inspect the whole-project report namespace.

    Parameters
    ----------
    folder: pathlib.Path
        The tool's project-owned template directory.

    Returns
    -------
    list[ReportEntry]
        Entries and validation problems, including misplaced templates.

    """

    return report_entries(folder, _config.TEMPLATE_RULES, SCOPE_PROJECT)


def _ambiguous_templates(
    named: list[tuple[str, ReportTemplate | None, str]],
) -> str:
    """Explain a request naming more than one project template.

    Parameters
    ----------
    named: list[tuple[str, ReportTemplate | None, str]]
        Matching templates.

    Returns
    -------
    str
        Instructions to identify exactly one template by filename.

    """

    options = ", ".join(f"`{name}.md`" for name, _, _ in named)
    return (
        f"Several project report templates match this question: {options}. "
        "Name exactly one template by its filename."
    )


def choose_template(
    question: str,
    folder: Path,
    default: str,
    choose: Callable[[str, tuple[str, ...]], int | None] | None = None,
    *,
    other: list[ReportEntry] | None = None,
) -> ReportTemplate | None:
    """Pick the project template a question asks for, or ask which.

    Parameters
    ----------
    question: str
        The question.
    folder: pathlib.Path
        The project's templates folder.
    default: str
        The template used when the question names none, or
        ``TEMPLATE_CHOOSE``.
    choose: Callable[[str, tuple[str, ...]], int | None] | None, optional
        ``ToolContext.choose``. Defaults to ``None``.
    other: list[ReportEntry] or None, optional
        Validated individual-document entries for cross-scope diagnostics.

    Returns
    -------
    ReportTemplate | None
        The uniquely named project template or the fixed default; with
        ``TEMPLATE_CHOOSE``, the only usable template or the user's choice.
        None if the user cancels or returns an invalid index.

    Raises
    ------
    ValueError
        If a named template is invalid, several are named, the default
        is not project-scoped, there is no usable template, or nobody can
        choose among several; the message explains the problem.

    """

    found = project_templates(folder)
    named = select_report_matches(
        question, TOOL_PROJECT_SUMMARY, found, other or []
    )
    if len(named) > 1:
        raise ValueError(_ambiguous_templates(named))
    if named:
        name, template, error = named[0]
        if template is None:
            raise ValueError(f"`{name}.md` cannot be used: {error}")
        return template
    if default != TEMPLATE_CHOOSE:
        try:
            template = load_template(default, folder, _config.TEMPLATE_RULES)
        except (UnicodeError, OSError) as error:
            raise ValueError(
                f"Cannot read project report template {default!r}: {error}"
            ) from error
        if template.scope != SCOPE_PROJECT:
            raise ValueError(
                f"Template {template.name!r} is for individual documents, "
                "not a report on the whole project."
            )
        return template
    usable = [template for _, template, _ in found if template is not None]
    if not usable:
        raise ValueError(
            "This project has no project report template. A project "
            "template is a Markdown file in "
            "`templates/project_summary/` with `scope: project` in its "
            "front matter; see that tool's template guide."
        )
    if len(usable) == 1:
        return usable[0]
    if choose is None:
        raise ValueError(
            "Which project report? Name one in the question, for example "
            f"“write a {usable[0].title.lower()} of the project”: "
            + ", ".join(f"{t.title} (`{t.name}.md`)" for t in usable) + "."
        )
    index = choose(
        "Which report on the whole project?",
        tuple(f"{t.title} ({t.name})" for t in usable),
    )
    if type(index) is not int or not 0 <= index < len(usable):
        return None
    return usable[index]


def routing(
    settings: ProjectSummarySettings,
    root: Path,
    others: tuple[ProjectSummarySettings, ...] = (),
) -> ToolRouting | None:
    """Return the routing the project's project templates add.

    Parameters
    ----------
    settings: ProjectSummarySettings
        The intent's settings.
    root: pathlib.Path
        The project's workspace.
    others: tuple[ProjectSummarySettings, ...], optional
        Other intents using this tool; templates they name are left to
        them. Defaults to none.

    Returns
    -------
    ToolRouting | None
        For ``TEMPLATE_CHOOSE``: a cue per valid project template whose
        title or file name has at least two words, after a word asking to
        write ("write a lab overview of the project") or before "of",
        "for", "on", "from", "about" or "across"; and a description of the
        templates for the router. None otherwise, or without templates.

    """

    if settings.template != TEMPLATE_CHOOSE:
        return None
    claimed = {other.template for other in others}
    usable = [
        template for name, template, _ in
        project_templates(templates_folder(root, TOOL_PROJECT_SUMMARY))
        if template is not None and name not in claimed
    ]
    if not usable:
        return None
    cues: list[str] = []
    for template in usable:
        phrases = {
            " ".join(phrase.casefold().split())
            for phrase in (template.title, template.name.replace("_", " "))
            if len(phrase.replace("_", " ").split()) >= 2
        }
        if not phrases:
            continue
        alternatives = "|".join(
            r"[\s_-]+".join(re.escape(word) for word in phrase.split())
            for phrase in sorted(phrases)
        )
        cues.append(rf"{_WRITE_WORDS}\b(?:{alternatives})\b")
        cues.append(rf"\b(?:{alternatives})\b{_FOR_WORDS}")

    def short(text: str) -> str:
        """Return a description cut for the router.

        Parameters
        ----------
        text: str
            A template's description.

        Returns
        -------
        str
            Without its final full stop, cut at a word with "…" when long.

        """

        text = " ".join(text.split()).rstrip(". ")
        if len(text) <= _ROUTED_DESCRIPTION:
            return text
        return text[:_ROUTED_DESCRIPTION].rsplit(" ", 1)[0] + "…"

    described = "; ".join(
        f"{t.title} ({t.name}): {short(t.description)}" for t in usable
    )
    return ToolRouting(
        tuple(cues),
        f"Project report templates in this project: {described}.",
    )


def _seconds(prompt_tokens: int, reply_tokens: int) -> float:
    """Return the estimated duration of one model call.

    Parameters
    ----------
    prompt_tokens: int
        Tokens sent.
    reply_tokens: int
        Tokens written.

    Returns
    -------
    float
        Seconds, from the tool's estimates.

    """

    return (
        _config.CALL_SECONDS
        + prompt_tokens / _config.PROMPT_TOKENS_PER_SECOND
        + reply_tokens / _config.REPLY_TOKENS_PER_SECOND
    )


def _plan(
    template: ReportTemplate,
    documents: Sequence[ProjectDocument],
    settings: ProjectSummarySettings,
    left_out: int,
    full_excerpts: Mapping[int, DocumentExcerpt],
    quick_excerpts: Mapping[int, DocumentExcerpt],
) -> ToolPlan:
    """Return the plan of one project report.

    Parameters
    ----------
    template: ReportTemplate
        The project template.
    documents: Sequence[ProjectDocument]
        The documents to read.
    settings: ProjectSummarySettings
        The settings, for the excerpt size.
    left_out: int
        Documents beyond ``max_documents``.
    full_excerpts: Mapping[int, DocumentExcerpt]
        Prepared full excerpts, by logical group.
    quick_excerpts: Mapping[int, DocumentExcerpt]
        Prepared smaller excerpts for the confirmation alternative.

    Returns
    -------
    ToolPlan
        One call per document and one per written section, with estimated
        times for full and shorter (quick) reading.

    """

    count = len(documents)
    readable = sum(bool(excerpt.passages)
                   for excerpt in full_excerpts.values())
    quick_readable = sum(bool(excerpt.passages)
                         for excerpt in quick_excerpts.values())
    writing = len(topics(template)) + sum(
        s.source == SECTION_SOURCE_KEY_DOCUMENTS for s in template.sections
    ) + (1 if template.headline_characters else 0)
    write_seconds = writing * _seconds(
        _config.SECTION_PROMPT_TOKENS + _config.GROUP_TOKENS // 2,
        _config.SECTION_REPLY_TOKENS,
    )
    read = sum(_seconds(
        _config.MAP_PROMPT_TOKENS + estimate_tokens(excerpt.text),
        _config.MAP_REPLY_TOKENS,
    ) for excerpt in full_excerpts.values() if excerpt.passages)
    quick = sum(_seconds(
        _config.MAP_PROMPT_TOKENS + estimate_tokens(excerpt.text),
        _config.MAP_REPLY_TOKENS,
    ) for excerpt in quick_excerpts.values() if excerpt.passages)
    cards = sum(document.card is not None for document in documents)
    scope = f"{count} documents of the project, {cards} with a card"
    physical = {path.as_posix() for doc in documents for path in doc.paths}
    if any(len(doc.paths) > 1 or doc.unavailable for doc in documents):
        scope += f"; {len(physical)} distinct physical evidence files"
    if readable != count:
        scope += f"; {count - readable} without a fitting excerpt"
    if left_out:
        scope += f"; {left_out} more are left out (the limit is {count})"
    summary = f"Write a {template.title} from every document."
    if left_out:
        summary = (
            f"Write a partial {template.title}: {count} of "
            f"{count + left_out} documents."
        )
    return ToolPlan(
        tool="project_summary",
        summary=summary,
        scope=scope + ".",
        items=count,
        batches=readable + (writing if readable else 0),
        batches_to_run=readable + (writing if readable else 0),
        estimated_seconds=read + (write_seconds if readable else 0),
        quick_items=count,
        quick_seconds=quick + (write_seconds if quick_readable else 0),
        details=(
            f"Reads about {settings.document_tokens} tokens of each "
            "logical document, then writes each section from their notes. "
            "Shared evidence may occur in multiple map prompts.",
        ),
        quick_label="Shorter reading",
        quick_note=(f"Smaller aggregate excerpts; {quick_readable} "
                    f"of {count} groups with fitting passages"),
    )


def _clean(content: str, section: TemplateSection) -> str:
    """Return a model-written section without a repeated heading.

    Parameters
    ----------
    content: str
        The model's reply.
    section: TemplateSection
        The section it writes.

    Returns
    -------
    str
        Without thinking, a leading heading or label naming the section,
        and surrounding blank lines; a labelled line is its first line.

    """

    lines = strip_thinking(content).strip().splitlines()
    name = re.escape(section.name)
    while lines and (
        re.match(r"^\s*#+\s", lines[0])
        or re.match(rf"^\**\s*{name}\s*:?\**\s*:?\s*$", lines[0], re.I)
    ):
        lines.pop(0)
    text = "\n".join(lines).strip()
    if section.inline:
        first = next((line.strip() for line in lines if line.strip()), "")
        text = re.sub(rf"^\**\s*{name}\s*:?\**\s*:?\s*", "", first,
                      flags=re.I)
    return text


def _write_section(
    template: ReportTemplate,
    section: TemplateSection,
    notes: dict[int, DocumentNotes],
    documents: Sequence[ProjectDocument],
    source_texts: Mapping[int, str],
    settings: ProjectSummarySettings,
    ask_model: Callable[[str, str, int | None], str],
    failures: list[str],
    *, logical: bool, memberships: Mapping[int, set[int]],
    read_memberships: Mapping[int, set[int]],
) -> str:
    """Write one section from all documents' notes, fixing its problems.

    Parameters
    ----------
    template: ReportTemplate
        The project template.
    section: TemplateSection
        A ``notes`` section.
    notes: dict[int, DocumentNotes]
        Each read document's notes, by number.
    documents: Sequence[ProjectDocument]
        The documents.
    source_texts: Mapping[int, str]
        Original indexed source text, assembled once per report run.
    settings: ProjectSummarySettings
        The settings, for repair attempts.
    ask_model: Callable[[str, str, int | None], str]
        Counted model call adapter.
    logical: bool
        Distinguish logical groups from physical evidence IDs.
    memberships: Mapping[int, set[int]]
        Physical evidence IDs and their declared logical memberships.
    read_memberships: Mapping[int, set[int]]
        Actual successful map inputs and their group memberships.
    failures: list[str]
        Problems left after the repairs, appended for the report's check
        line.

    Returns
    -------
    str
        The section's content; when the notes do not fit one call, written
        from each group's condensed facts. In a section covering all
        documents, a document read without a note for it is represented by
        its title and its other notes, and must be cited. A section
        outside its limits,
        citing documents wrongly (``citation_problem``), citing a document
        that lacks the claim in its original source passages, or inventing
        a numerical value (``numeric_support_problem``),
        calling one document's view an agreement or disagreement
        (``agreement_problem``) or, when marked ``all documents``, leaving
        out documents with notes (``coverage_problem``) is rewritten up to
        ``repair_attempts`` times; then documents still named in the text
        ("Document 4") are written as citations ("[4]"), and brackets
        still citing no document are removed.

    """

    lines = []
    for number, found in sorted(notes.items()):
        if found.failure or section.name not in found.notes:
            continue
        note = found.notes[section.name]
        if logical and not any(len(d.paths) > 1 for d in documents
                               if d.number == number):
            note += " " + physical_marker(found.note_citations[section.name])
        lines.append((number, note))
    if section.all_documents:
        titles_by_number = {d.number: d.title for d in documents}
        noted_numbers = {number for number, _ in lines}
        for number, found in sorted(notes.items()):
            if found.failure or number in noted_numbers:
                continue
            other = " ".join(found.notes.values())[:_FALLBACK_NOTE]
            if logical:
                # A shared supplement alone is not an independent anchor.
                # Do not attach a parent's title to a supplement citation.
                if number not in read_memberships.get(number, set()):
                    continue
                other = f"{titles_by_number[number]} [{number}]. {other}"
                lines.append((number, other.strip()))
            else:
                lines.append((number, (
                    f"{titles_by_number.get(number, '')}. {other}".strip()
                )))
        lines.sort()
    groups = note_groups(lines, _config.GROUP_TOKENS)
    if len(groups) > 1:
        condensed = [
            strip_thinking(ask_model(
                *condense_prompt(section, group, logical=logical), None
            )).strip()
            for group in groups
        ]
        text = "\n".join(condensed)
    else:
        text = "\n".join(
            f"G{n}: {note}" if logical else f"[{n}] {note}"
            for n, note in lines
        )
    content = _clean(ask_model(
        *section_prompt(template, section, text, len(documents),
                        logical=logical), None
    ), section)
    cite = bool(lines) and not section.inline
    noted = ([number for number, found in sorted(notes.items())
              if not found.failure] if logical and section.all_documents
             else [number for number, _ in lines])
    # Only actual successful excerpt passages may validate a claim.
    texts = source_texts
    allowed = (len(documents) if not logical and
               set(texts) == set(range(1, len(documents) + 1)) else texts)
    group_memberships = memberships if logical else None

    def problem_of(text: str) -> str:
        """Return the section's first problem, or ``""``.

        Parameters
        ----------
        text: str
            The section's content.

        Returns
        -------
        str
            Its citation problem, else a citation of a document that does
            not mention what it is cited for, else an agreement citing one
            document, else documents a section covering all of them leaves
            out, else its length or form problem.

        """

        return (
            citation_problem(text, allowed, cite)
            or statement_citation_problem(text, allowed)
            or agreement_problem(text, group_memberships)
            or (coverage_problem(text, noted, group_memberships)
                if section.all_documents else "")
            or section_problem(section, text, _config.TEMPLATE_RULES)
            or numeric_support_problem(text, texts)
            or support_problem(text, texts, strict=True)
            or ""
        )

    for _ in range(settings.repair_attempts):
        problem = problem_of(content)
        if not problem:
            break
        content = _clean(ask_model(
            *fix_prompt(section, content, problem), None
        ), section) or content
    if not logical:
        content, _ = cite_document_names(content, len(documents))
    content, removed = clean_citations(content, allowed)
    if removed:
        failures.append(
            f"{section.name}: {removed} citation(s) of no document removed."
        )
    left = (
        citation_problem(content, allowed, cite)
        or statement_citation_problem(content, allowed)
        or agreement_problem(content, group_memberships)
        or (coverage_problem(content, noted, group_memberships)
            if section.all_documents else "")
        or numeric_support_problem(content, texts)
        or support_problem(content, texts, strict=True)
    )
    if left:
        failures.append(f"{section.name}: {left}")
        if logical:
            return "(This section has unresolved source attribution.)"
    return content


def _evidence_passage(
    number: int, passages: Sequence[Chunk], notes: Sequence[DocumentNotes],
) -> Chunk:
    """Choose an actual supplied passage of one physical source.

    Parameters
    ----------
    number: int
        Physical citation ID, not a logical document number.
    passages: Sequence[Chunk]
        Successful original excerpt passages for this physical file.
    notes: Sequence[DocumentNotes]
        Checked mapping results from groups which read the file.

    """
    for found in notes:
        if found.failure:
            continue
        for check in found.checks.values():
            if check.answer not in (CHECK_YES, CHECK_NO):
                continue
            if number in check.quote_citations:
                for passage in passages:
                    if quote_found(check.quote, passage.text):
                        return passage
                # An ellipsis may join ordered passages of this one file.
                first = re.split(r"\.\.\.|…", check.quote)[0]
                for passage in passages:
                    if first.strip() and quote_found(first, passage.text):
                        return passage
            if number in check.entry_citations:
                for passage in passages:
                    if quote_found(check.entry.rstrip("…"), passage.text):
                        return passage
            for value, cited in zip(check.cells, check.cell_citations):
                if number in cited:
                    for passage in passages:
                        if quote_found(value, passage.text):
                            return passage
    return passages[0]


def _member_coverage(
    document: ProjectDocument, excerpt: DocumentExcerpt | None,
    failed: bool,
) -> list[dict[str, object]]:
    """Report selected and successfully supplied passages per member.

    Parameters
    ----------
    document: ProjectDocument
        Logical target and its authorized physical evidence.
    excerpt: DocumentExcerpt | None
        Planned excerpt, or None if no reading could take place.
    failed: bool
        Whether the map failed, so planned input is not accepted as read.

    """
    paths = tuple(dict.fromkeys((*document.paths, *(
        item.path for item in document.unavailable
    ))))
    rows = []
    for path in paths:
        indexed = sum(c.path.as_posix() == path.as_posix()
                      for c in document.passages)
        selected = sum(c.path.as_posix() == path.as_posix()
                       for c in excerpt.passages) if excerpt else 0
        unavailable = [item.reason for item in document.unavailable
                       if item.path.as_posix() == path.as_posix()]
        read = 0 if failed else selected
        rows.append({
            "path": path.as_posix(), "anchor": path == document.path,
            "indexed_passages": indexed, "selected_passages": selected,
            "read_passages": read, "unavailable": unavailable,
            "status": ("unavailable" if unavailable or not indexed else
                       "failed" if failed and selected else
                       "read" if read else "omitted"),
        })
    return rows


def run(
    settings: ProjectSummarySettings,
    request: ToolRequest,
    context: ToolContext,
) -> ToolResult:
    """Write one report on all the documents of a project and save it.

    Parameters
    ----------
    settings: ProjectSummarySettings
        Validated settings.
    request: ToolRequest
        The question.
    context: ToolContext
        Tool services: the project's passages, cards, model, confirmation
        and progress.

    Returns
    -------
    ToolResult
        The report, citing physical sources as ``[n]``, with an original
        passage as representative evidence per successfully read file and
        the saved output location; or why the report could not be written.

    """

    summary: dict[str, object] = {"name": "project_summary"}
    # Emit the choice event to the GUI before blocking for its reply.
    chooser = (
        partial(ask_choice, context=context)
        if getattr(context, "choose", None) is not None
        else None
    )
    try:
        folder = templates_folder(context.project_root, TOOL_PROJECT_SUMMARY)
        other = sibling_report_entries(
            context.project_root, TOOL_PROJECT_SUMMARY
        )
        template = choose_template(
            request.question, folder, settings.template, chooser,
            other=other,
        )
    except (ValueError, OSError) as error:
        context.done("No project template", evidence_count=0)
        return ToolResult(str(error), (), summary)
    if template is None:
        context.done("No template chosen", evidence_count=0)
        return ToolResult("No template was chosen.", (), summary)
    summary["template"] = template.name

    # Template validation must complete before any source service is used.
    sources = require_source_services(context, source_policies(settings)[0])
    documents = group_documents(sources, card_limit=settings.max_documents)
    if not documents:
        context.done("No documents", evidence_count=0)
        return ToolResult(
            "The project has no indexed documents to report on.", (),
            summary,
        )
    total_documents = len(documents)
    indexed_documents = sum(any(c.path == doc.path for c in doc.passages)
                            for doc in documents)
    omitted = documents[settings.max_documents:]
    left_out = len(omitted)
    documents = documents[:settings.max_documents]
    citations = physical_citations(documents)
    logical = any(len(doc.paths) > 1 or doc.unavailable for doc in documents)
    words = query_words(template_texts(template))
    full_excerpts = {doc.number: prepare_excerpt(
        doc, words, settings.document_tokens, citations,
    ) for doc in documents}
    quick_excerpts = {doc.number: prepare_excerpt(
        doc, words, _config.QUICK_DOCUMENT_TOKENS, citations,
    ) for doc in documents}
    plan = _plan(template, documents, settings, left_out,
                 full_excerpts, quick_excerpts)
    choice, asked = confirm_plan(
        plan, settings.confirmation, settings.large_batches, context
    )
    summary.update({"documents": len(documents), "left_out": left_out,
                    "asked": asked, "choice": choice})
    if choice == PLAN_CHOICE_CANCEL:
        context.done("Cancelled", evidence_count=0)
        return ToolResult(
            f"The {template.title} was not written (cancelled).", (),
            summary,
        )
    excerpts = (quick_excerpts if choice == PLAN_CHOICE_QUICK
                else full_excerpts)
    sources.validate()
    notes: dict[int, DocumentNotes] = {}
    work = {"model_calls": 0, "map_calls": 0, "prompt_tokens": 0}

    def ask(system: str, prompt: str, limit: int | None) -> str:
        """Count actual prompt work, including repeated shared evidence.

        Parameters
        ----------
        system: str
            System instructions for the call.
        prompt: str
            User prompt actually sent to the model.
        limit: int | None
            Optional reply limit.

        """
        work["model_calls"] += 1
        work["prompt_tokens"] += estimate_tokens(system + "\n" + prompt)
        return context.ask_model(system, prompt, limit)

    for document in documents:
        context.progress(
            f"Reading document {document.number} of {len(documents)}"
        )
        excerpt = excerpts[document.number]
        if not excerpt.passages:
            notes[document.number] = DocumentNotes(
                document.number, failure="No original passage fits the read",
            )
            continue
        incomplete = any(row["status"] != "read" for row in
                         _member_coverage(document, excerpt, False))
        try:
            work["map_calls"] += 1
            reply = ask(*map_prompt(template, document, excerpt.text), None)
            if not strip_thinking(reply).strip():
                raise ValueError("Empty map response")
            notes[document.number] = parse_notes(
                reply, template, document.number, excerpt.text,
                tuple(c.text for c in excerpt.passages),
                source_ids=tuple(citations[c.path.as_posix()]
                                 for c in excerpt.passages),
                grouped=len(document.paths) > 1,
                incomplete_members=incomplete,
            )
        except Exception as error:  # Cancellation is not a document failure.
            notes[document.number] = DocumentNotes(
                document.number, failure=str(error) or type(error).__name__
            )
    failed = [n for n, found in notes.items() if found.failure]
    member_coverage = {
        doc.number: _member_coverage(doc, excerpts[doc.number],
                                     doc.number in failed)
        for doc in documents
    }
    incomplete_groups = [n for n, rows in member_coverage.items()
                         if any(row["status"] != "read" for row in rows)]
    uncertain = [
        {"document": number, "section": section, "reason": check.why
         or "the evidence does not establish the condition"}
        for number, found in sorted(notes.items()) if not found.failure
        for section, check in found.checks.items()
        if check.answer == CHECK_UNCLEAR
    ]
    summary["failed"] = failed
    summary["uncertain_checks"] = uncertain
    # Shared preparation is reused, but each map's actual input and cost
    # are independent. Failed maps contribute no evidence or source IDs.
    by_id: dict[int, dict[str, Chunk]] = defaultdict(dict)
    memberships: dict[int, set[int]] = defaultdict(set)
    for document in documents:
        if document.number in failed:
            continue
        for passage in excerpts[document.number].passages:
            n = citations[passage.path.as_posix()]
            by_id[n][passage.identifier] = passage
            memberships[n].add(document.number)
    source_texts = {n: "\n".join(c.text for c in passages.values())
                    for n, passages in by_id.items()}
    representatives = {
        n: _evidence_passage(n, tuple(passages.values()), tuple(
            notes[group] for group in sorted(memberships[n])
        )) for n, passages in by_id.items()
    }
    # Membership for independence is declared, not inferred from which
    # shared member happened to be read successfully in a particular map.
    declared_memberships = defaultdict(set)
    for doc in documents:
        for path in doc.paths:
            n = citations[path.as_posix()]
            if n in by_id:
                declared_memberships[n].add(doc.number)
    # Incomplete single-file reports also need explicit group labels for
    # missing IDs. Preserve the compact historical format for full reads.
    report_logical = logical or bool(incomplete_groups)
    written: dict[str, str] = {}
    failures = [f"G{n}: {issue}" for n, found in notes.items()
                for issue in found.issues]
    for section in template.sections:
        context.progress(f"Writing {section.name}")
        try:
            if section.source == SECTION_SOURCE_NOTES:
                if not source_texts:
                    written[section.name] = "No original evidence was read."
                    continue
                written[section.name] = _write_section(
                    template, section, notes, documents, source_texts,
                    settings, ask, failures, logical=logical,
                    memberships=declared_memberships,
                    read_memberships=memberships,
                )
            elif section.source == SECTION_SOURCE_PER_DOCUMENT:
                written[section.name] = per_document_markdown(
                    section, documents, notes, logical=report_logical
                )
            elif section.source == SECTION_SOURCE_DOCUMENTS:
                written[section.name] = documents_line(
                    documents, logical=report_logical
                )
            elif section.source == SECTION_SOURCE_KEY_DOCUMENTS:
                eligible = [doc for doc in documents
                            if member_coverage[doc.number][0]["status"]
                            == "read"]
                lines = {n: " ".join(found.notes.values())
                         for n, found in notes.items() if not found.failure}
                if not eligible:
                    written[section.name] = "No anchor was read."
                    continue
                reply = ask(*key_documents_prompt(
                    section, eligible, lines, logical=report_logical,
                ), None)
                most = section.items[1] if section.items else 3
                titles = {d.number: d.title for d in eligible}
                written[section.name] = "\n".join(
                    f"- {titles[n]} [{n}]"
                    for n in chosen_numbers(reply, titles.keys(), most)
                )
        except Exception as error:  # Reported; the other sections go on.
            failures.append(f"{section.name}: {error}")
            written[section.name] = "(This section could not be written.)"

    headline = template.title
    if template.headline_characters and source_texts:
        try:
            reply = ask(*headline_prompt(
                template,
                [(name, text) for name, text in written.items()],
            ), None)
            line = next((x.strip() for x in strip_thinking(reply)
                         .splitlines() if x.strip()), "")
            line = line.lstrip("# ").strip().rstrip(".")
            line = re.sub(r"\s*\[[^\[\]]*\]", "", line)  # No citations.
            limit = template.headline_characters
            if len(line) > limit:
                shorter = next((x.strip() for x in strip_thinking(
                    ask(
                        *headline_fix_prompt(template, line), None
                    )
                ).splitlines() if x.strip()), "")
                line = shorter.lstrip("# ").strip().rstrip(".") or line
            if line:
                headline = fitted_headline(line, limit)
        except Exception as error:  # The title stands in.
            failures.append(f"headline: {error}")

    parts = [f"# {headline}"]
    for section in template.sections:
        text = written.get(section.name, "")
        if section.inline:
            parts.append(f"**{section.name}:** {text}")
        else:
            parts.append(f"## {section.name}\n\n{text}")
    report = "\n\n".join(parts)
    check = check_report(report, template, _config.TEMPLATE_RULES)
    problems = [*check.lengths, *failures]
    if failed:
        problems.append(
            "Not read: " + ", ".join(f"G{n}" for n in failed) + "."
        )
    if uncertain:
        shown = uncertain[:_UNCERTAIN_SHOWN]
        details = "; ".join(
            (f"G{item['document']}" if report_logical
             else f"[{item['document']}]")
            + f" {item['section']} ({item['reason']})"
            for item in shown
        )
        remainder = len(uncertain) - len(shown)
        if remainder:
            details += f"; and {remainder} more (see result metadata)"
        problems.append(
            f"{len(uncertain)} unresolved evidence check(s): {details}."
        )
    # Coverage is a separate contract from structural template checks.
    # Omitted files have no report citation because they were never read.
    coverage = ""
    if omitted:
        shown = omitted[:_OMITTED_NAMES_SHOWN]
        names = ", ".join(f"`{doc.path.as_posix()}`" for doc in shown)
        remaining = left_out - len(shown)
        if remaining:
            names += f", and {remaining} more (all paths in result metadata)"
        coverage = (
            "**Coverage**\n\n"
            f"Partial report: {len(documents)} of {total_documents} "
            + ("eligible logical documents" if logical or
               indexed_documents != total_documents else "indexed documents")
            + " were selected "
            f"(`max_documents={settings.max_documents}`). "
            f"The following {left_out} were not analyzed: {names}.\n\n"
        )
    if incomplete_groups or logical:
        if not coverage:
            coverage = "**Coverage**\n\n"
        coverage += (
            f"{len(documents) - len(failed)} of {len(documents)} selected "
            f"logical groups mapped; {len(representatives)} distinct "
            "physical evidence files read. Unread material is not negative "
            "evidence.\n\n"
        )
        for n, rows in member_coverage.items():
            members = "; ".join(
                f"`{row['path']}`: {row['status']} "
                f"({row['read_passages']}/{row['indexed_passages']} passages)"
                + (" " + ", ".join(row["unavailable"])
                   if row["unavailable"] else "")
                for row in rows
            )
            coverage += f"- G{n}: {members}\n"
        coverage += "\n"
    # What the checks still found is kept with the report, for whoever
    # reads the file later.
    checked = (
        "**Check**\n\n"
        + "\n".join(f"- {problem}" for problem in problems) + "\n\n"
        if problems else ""
    )
    valid = (
        check.valid and not failures and not failed and not omitted
        and not uncertain and not incomplete_groups
    )
    # The saved artifact must disclose its status without requiring the
    # reader to find the checks at the end or inspect result metadata.
    if not valid:
        parts.insert(
            1,
            "> **Partial report:** Evidence, validation, or document "
            "coverage remains unresolved. Review the **Check** and "
            "**Coverage** sections below where present.",
        )
        report = "\n\n".join(parts)
    final = (
        f"{report}\n\n---\n\n"
        f"{checked}{coverage}" + documents_list(
            documents, sources=representatives, logical=report_logical,
            memberships=memberships,
        ) + "\n"
    )
    sources.validate()
    saved = save_output_file(
        context.project_root, f"{template.name}_project_report.md", final
    )
    summary.update({
        "report": saved.as_posix(),
        "valid": valid,
        "status": "complete" if valid else "partial",
        "coverage": {
            "indexed": indexed_documents,
            "selected": len(documents),
            "read": len(documents) - len(failed),
            "omitted": [doc.path.as_posix() for doc in omitted],
            "failed": failed,
        },
        "eligible_documents": total_documents,
        "member_coverage": [{"group": doc.number,
                             "anchor": doc.path.as_posix(),
                             "members": member_coverage[doc.number]}
                            for doc in documents],
        "incomplete_groups": incomplete_groups,
        "physical_sources": {
            str(n): passage.path.as_posix()
            for n, passage in sorted(representatives.items())
        },
        "physical_locations": {str(n): {
            "path": passage.path.as_posix(),
            "start_line": passage.start_line, "end_line": passage.end_line,
            "section": passage.section, "cell": passage.cell,
        } for n, passage in sorted(representatives.items())},
        "work": {**work,
                 "mapped_passages": sum(len(excerpts[n].passages)
                                        for n in notes if n not in failed),
                 "unique_physical_passages": sum(
                     len(p) for p in by_id.values()
                 )},
        "estimated_tokens": estimate_tokens(final),
    })
    note = f"\n\n*Saved to `{saved.as_posix()}`.*"
    evidence_items: list[dict[str, object]] = []
    for number, passage in sorted(representatives.items()):
        evidence_items.append({
            "citation": number,
            "path": passage.path,
            "start_line": passage.start_line,
            "end_line": passage.end_line,
            "symbol": passage.symbol or passage.section,
            "text": passage.text,
            "cell": passage.cell,
        })
    evidence = tuple(evidence_items)
    context.done(
        f"Wrote the {template.title}", evidence_count=len(evidence)
    )
    return ToolResult(final.rstrip() + note, evidence, summary)
