"""Tool ``project_summary``: one report on all the documents of a project.

A project template (``scope: project``) says what the report holds:
sections written from all documents, and per-document sections listing the
documents that meet a condition. The tool:

1. Takes the project template that the question names, the only one there
   is, or the one that the user chooses.
2. Plans the work (one call per document, one per section) and asks
   before a large run; the quick version reads a shorter excerpt of each
   document.
3. Reads an excerpt of each document (``_documents``) and lets the model
   take notes for each section and answer the per-document conditions;
   the answers are checked against the passages (``_mapping``, ``_facts``).
4. Writes the report (``_reduce``), checks its structure and completeness,
   and saves it to ``outputs/``. A document that failed or was left out
   makes the report partial; the report says so and names the document.

A document can consist of several files, such as a paper with its
supplement, when the settings permit files that are linked to it. It has a
number in the report, shown as ``G1``, and each of its files has a citation
number, shown as ``[1]``. In a project of single files both are the same.

Key Features
------------

- **Whole-project scope**

    Every document of the project contributes, up to ``max_documents``. The
    files of one document share its token budget. The report says which
    documents and files were not read.

- **Any project template**

    Shipped or written by the user, chosen by name or from a list.

- **Checked**

    Per-document entries need evidence; sections are checked against
    their limits, their citations and the numbers in the passages.

Module Structure
----------------

- ``ProjectSummarySettings`` and ``parse_settings``

    The settings of ``project_summary`` in a project type.

- ``source_policies``

    Declare which files the tool may read.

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
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
import re
from typing import Final

from kilin._document_resolution import DocumentResolutionError
from kilin._evidence_provenance import _chunk_evidence
from kilin._model_completion import strip_thinking
from kilin.chunking import Chunk
from kilin.languages import counted
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools import (
    CONFIRMATION_CHOICES,
    PLAN_CHOICE_CANCEL,
    PLAN_CHOICE_QUICK,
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
    save_output_file,
)
from kilin.tools._registry import TOOL_PROJECT_SUMMARY
from kilin.tools._shared.group_reading import (
    reading_policy, role_fields, why_unavailable,
)
from kilin.tools._shared.planning import number_of
from kilin.tools._shared.report_headlines import generate_headline
from kilin.tools._shared.report_selection import (
    TEMPLATE_CHOOSE, ReportEntry, ReportSelectionMessages,
    choose_report_template, report_entries, report_routing, shipped_templates,
    sibling_report_entries, without_report_references,
)
from kilin.tools._shared.report_templates import (
    SCOPE_PROJECT,
    SECTION_SOURCE_DOCUMENTS,
    SECTION_SOURCE_KEY_DOCUMENTS,
    SECTION_SOURCE_NOTES,
    SECTION_SOURCE_PER_DOCUMENT,
    ReportCheck,
    ReportTemplate,
    TemplateSection,
    check_report,
    check_template_name,
    load_template,
    section_problem,
    without_request,
)
from kilin.tools._shared.search_sources import resolved_search_sources
from kilin.workspace_resources import (
    WorkspaceResource,
    templates_folder,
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
from ._facts import confirm, source_passage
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
    headline_prompt,
    key_documents_prompt,
    note_groups,
    notes_text,
    numeric_support_problem,
    per_document_markdown,
    physical_marker,
    section_prompt,
)
from .languages import MESSAGES as _WORDS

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
        Estimated tokens that are read of one document, with all its files
        (300-16000).
    max_documents: int
        Most documents (1-2000); the report names the others as left out.
    repair_attempts: int
        Rewrites per nonconforming headline or section (0-4).
    confirmation: str
        ``always``, ``when_large`` or ``never``.
    large_batches: int
        With ``when_large``, plans with more model calls than this ask
        first (0-1000).
    target_roles: tuple[str, ...]
        Roles that a document may have; empty permits all.
    evidence_roles: tuple[str, ...]
        Roles that files linked to it may have; empty permits all.
    related_evidence: tuple[str, ...]
        Relations of the linked files that are read too; empty reads only
        the document.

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
    return ProjectSummarySettings(
        template=check_template_name(
            where, data, "template", defaults.template
        ),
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
        **role_fields(
            data, where, defaults,
            "target_roles", "evidence_roles", "related_evidence",
        ),
    )


def source_policies(
    settings: ProjectSummarySettings,
) -> tuple[SourcePolicy, ...]:
    """Declare which files the tool may read with these settings.

    KíLín checks the roles and relations against those of the project.

    Parameters
    ----------
    settings: ProjectSummarySettings
        The validated settings.

    Returns
    -------
    tuple[SourcePolicy, ...]
        One policy, for the documents with their linked files.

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

    return shipped_templates(
        SHIPPED_TEMPLATES_DIR, settings.template, TOOL_PROJECT_SUMMARY,
    )


def project_templates(folder: Path) -> list[ReportEntry]:
    """Read the project's templates for the whole project.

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

    return report_entries(folder, _config.TEMPLATE_RULES, SCOPE_PROJECT)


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
    other: list[ReportEntry] | None, optional
        The templates of ``generate_paper_summary``, so that the answer can
        say that a named one is for a single paper. Defaults to ``None``.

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

    messages = ReportSelectionMessages(
        ambiguous=_WORDS.SEVERAL_TEMPLATES,
        invalid_named=_WORDS.NOT_USABLE,
        unreadable_default=_WORDS.UNREADABLE_TEMPLATE,
        wrong_scope=_WORDS.DOCUMENT_TEMPLATE,
        no_templates=lambda: _WORDS.NO_TEMPLATES,
        no_chooser=lambda usable: _WORDS.WHICH_TEMPLATE.format(
            title=usable[0].title.lower(),
            templates=", ".join(
                f"{t.title} (`{t.name}.md`)" for t in usable)),
        choice_prompt="Which report on the whole project?",
    )
    return choose_report_template(
        question, TOOL_PROJECT_SUMMARY, project_templates(folder),
        other, default, choose, scope=SCOPE_PROJECT,
        load_default=partial(
            load_template, directory=folder, rules=_config.TEMPLATE_RULES,
        ),
        messages=messages,
    )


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
    return report_routing(
        project_templates(templates_folder(root, TOOL_PROJECT_SUMMARY)),
        claimed,
        write_words=_WORDS.WRITE_WORDS, for_words=_WORDS.FOR_WORDS,
        description_prefix="Project report templates in this project",
        description_limit=_ROUTED_DESCRIPTION,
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
        What is read of each document, by its number.
    quick_excerpts: Mapping[int, DocumentExcerpt]
        What the quick version reads of it.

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
    write_seconds = writing * _config.SPEED.seconds(
        _config.SECTION_PROMPT_TOKENS + _config.GROUP_TOKENS // 2,
        _config.SECTION_REPLY_TOKENS,
    )
    read, quick = (
        sum(_config.SPEED.seconds(
            _config.MAP_PROMPT_TOKENS + estimate_tokens(excerpt.text),
            _config.MAP_REPLY_TOKENS,
        ) for excerpt in excerpts.values() if excerpt.passages)
        for excerpts in (full_excerpts, quick_excerpts)
    )
    cards = sum(document.card is not None for document in documents)
    scope = (f"{number_of(count, 'document')} of the project, {cards} with a "
             "source card")
    physical = {path.as_posix() for doc in documents for path in doc.paths}
    if any(len(doc.paths) > 1 or doc.unavailable for doc in documents):
        scope += f"; {number_of(len(physical), 'file')} with the linked ones"
    if readable != count:
        scope += (f"; {count - readable} without text that fits the reading "
                  "limit")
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
            f"Reads about {settings.document_tokens} tokens of each document "
            "with its linked files, then writes each section from the notes.",
        ),
        quick_label="Shorter reading",
        quick_note=(f"Shorter excerpts; {quick_readable} of "
                    f"{number_of(count, 'document')} with text that fits"),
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
        Without thinking, copied lines of the request, a leading heading or
        label naming the section, and surrounding blank lines; a labelled
        line is its first line.

    """

    lines = without_request(strip_thinking(content)).splitlines()
    name = re.escape(section.name)
    while lines and (
        re.match(r"^\s*#+\s", lines[0])
        or re.match(rf"^\**\s*{name}\s*:?\**\s*:?\s*$", lines[0], re.I)
    ):
        lines.pop(0)
    # The request can also follow a repeated heading.
    text = without_request("\n".join(lines)).strip()
    lines = text.splitlines()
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
    ask_notes: Callable[[str, str, int | None], str],
    ask_writing: Callable[[str, str, int | None], str],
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
        Per file number, the text of the passages that were read.
    settings: ProjectSummarySettings
        The settings, for repair attempts.
    ask_notes: Callable[[str, str, int | None], str]
        Asks the model to condense notes (``_ModelCalls.ask``).
    ask_writing: Callable[[str, str, int | None], str]
        Asks it to write and repair the section (``_ModelCalls.write``).
    failures: list[str]
        Gets the problems that are left after the repairs.
    logical: bool
        Whether a document has several files, so that the numbers of
        documents and files differ.
    memberships: Mapping[int, set[int]]
        Per file number, the documents it belongs to.
    read_memberships: Mapping[int, set[int]]
        Per file number, the documents it was read for.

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
        ``repair_attempts`` times, from the same notes (``fix_prompt``);
        then documents still named in the text ("Document 4") are written
        as citations ("[4]"), and brackets still citing no document are
        removed.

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
            strip_thinking(ask_notes(
                *condense_prompt(section, group, logical=logical), None
            )).strip()
            for group in groups
        ]
        text = "\n".join(condensed)
    else:
        text = notes_text(lines, logical=logical)
    content = _clean(ask_writing(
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

    def problem_of(text: str, *, limits: bool = True) -> str:
        """Return the section's first problem, or ``""``.

        Parameters
        ----------
        text: str
            The section's content.
        limits: bool, optional
            Whether its length and form count. Defaults to True.

        Returns
        -------
        str
            The first problem in this order: a citation of nothing, a
            statement without a citation, an agreement citing one document,
            documents that a section about all of them leaves out, its
            length or form, a number that the cited file does not have, and
            a file that does not mention what it is cited for.

        """

        return (
            citation_problem(text, allowed, cite)
            or statement_citation_problem(text, allowed)
            or agreement_problem(text, group_memberships)
            or (coverage_problem(text, noted, group_memberships)
                if section.all_documents else "")
            or (section_problem(section, text, _config.TEMPLATE_RULES)
                if limits else "")
            or numeric_support_problem(text, texts)
            or support_problem(text, texts, strict=True)
            or ""
        )

    for _ in range(settings.repair_attempts):
        problem = problem_of(content)
        if not problem:
            break
        content = _clean(ask_writing(
            *fix_prompt(section, content, problem, text, logical=logical),
            None,
        ), section) or content
    if not logical:
        content, _ = cite_document_names(content, len(documents))
    content, removed = clean_citations(content, allowed)
    if removed:
        failures.append(counted(
            removed, _WORDS.CITATIONS_REMOVED, section=section.name))
    # The check of the whole report names what is missing or too long.
    left = problem_of(content, limits=False)
    if left:
        failures.append(f"{section.name}: {left}")
        if logical:
            return _WORDS.NOT_TRACED
    return content


def _evidence_passage(
    number: int, passages: Sequence[Chunk], notes: Sequence[DocumentNotes],
) -> Chunk:
    """Choose the passage that stands for a file as evidence.

    Parameters
    ----------
    number: int
        The file's citation number.
    passages: Sequence[Chunk]
        Its passages that were read.
    notes: Sequence[DocumentNotes]
        The notes of the documents it was read for.

    Returns
    -------
    Chunk
        The first passage with a quoted text, else the one that supports a
        summary, else the first passage.

    """

    texts: list[str] = []
    for found in notes:
        if found.failure:
            continue
        for check in found.checks.values():
            if check.answer not in (CHECK_YES, CHECK_NO):
                continue
            texts.extend(text for text, cited in (
                (check.quote, check.quote_citations),
                (check.entry, check.entry_citations),
                *zip(check.cells, check.cell_citations),
            ) if number in cited)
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
    supplied = [source_passage(place, passage.text)
                for place, passage in enumerate(passages)]
    places = (place for text in texts for place in confirm(text, supplied)[1])
    return passages[next(places, 0)]


def _member_coverage(
    document: ProjectDocument, excerpt: DocumentExcerpt | None,
    failed: bool,
) -> list[dict[str, object]]:
    """Say for each file of a document how much of it was read.

    Parameters
    ----------
    document: ProjectDocument
        The document with its files.
    excerpt: DocumentExcerpt | None
        What was to be read of it, if anything.
    failed: bool
        Whether its notes failed, so that nothing counts as read.

    Returns
    -------
    list[dict[str, object]]
        Per file its path, whether it is the main one, the number of its
        indexed, selected and read passages, why it is unavailable, and its
        status: ``read``, ``omitted``, ``failed`` or ``unavailable``.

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


def _requested_template(
    settings: ProjectSummarySettings, request: ToolRequest,
    context: ToolContext, summary: dict[str, object],
) -> ReportTemplate | ToolResult:
    """Return the template to use, or the answer when there is none.

    Parameters
    ----------
    settings: ProjectSummarySettings
        Validated settings.
    request: ToolRequest
        The question.
    context: ToolContext
        Tool services.
    summary: dict[str, object]
        The result summary.

    Returns
    -------
    ReportTemplate | ToolResult
        The template, or the tool's result without one.

    """

    # Emit the choice event to the GUI before blocking for its reply.
    chooser = (
        partial(ask_choice, context=context)
        if context.choose is not None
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
        return ToolResult(_WORDS.NO_TEMPLATE, (), summary)
    return template


@dataclass(slots=True)
class _ModelCalls:
    """The model calls of one report, with their number and size.

    Attributes
    ----------
    context: ToolContext
        Tool services (``ask_model``, ``instruct``).
    count: int
        The calls so far.
    prompt_tokens: int
        Estimated tokens of their prompts. Evidence that several documents
        share counts each time.

    """

    context: ToolContext
    count: int = 0
    prompt_tokens: int = 0

    def ask(self, system: str, prompt: str, limit: int | None) -> str:
        """Ask for notes, checks or a choice, with the local prompt only.

        Parameters
        ----------
        system: str
            System instructions for the call.
        prompt: str
            User prompt actually sent to the model.
        limit: int | None
            Optional reply limit.

        Returns
        -------
        str
            Completed model reply.

        """

        self.count += 1
        self.prompt_tokens += estimate_tokens(system + "\n" + prompt)
        return self.context.ask_model(system, prompt, limit)

    def write(self, system: str, prompt: str, limit: int | None) -> str:
        """Ask for report text, with the project and intent instructions.

        Parameters
        ----------
        system: str
            Local writing instructions.
        prompt: str
            Model input for the operation.
        limit: int | None
            Optional reply limit.

        Returns
        -------
        str
            Completed model reply.

        """

        return self.ask(self.context.instruct(system), prompt, limit)


def _take_notes(
    template: ReportTemplate, documents: Sequence[ProjectDocument],
    excerpts: Mapping[int, DocumentExcerpt], citations: Mapping[str, int],
    calls: _ModelCalls,
) -> dict[int, DocumentNotes]:
    """Let the model note and check every document on its own.

    Parameters
    ----------
    template: ReportTemplate
        The project template.
    documents: Sequence[ProjectDocument]
        The documents to read.
    excerpts: Mapping[int, DocumentExcerpt]
        What is read of each document, by its number.
    citations: Mapping[str, int]
        The number of each physical file.
    calls: _ModelCalls
        The model.

    Returns
    -------
    dict[int, DocumentNotes]
        The notes of every document, by its number. A document that could
        not be read has the reason as ``failure``.

    """

    notes: dict[int, DocumentNotes] = {}
    for document in documents:
        calls.context.progress(
            f"Reading document {document.number} of {len(documents)}"
        )
        excerpt = excerpts[document.number]
        if not excerpt.passages:
            notes[document.number] = DocumentNotes(
                document.number, failure=_WORDS.NOTHING_FITS,
            )
            continue
        incomplete = any(row["status"] != "read" for row in
                         _member_coverage(document, excerpt, False))
        try:
            reply = calls.ask(
                *map_prompt(template, document, excerpt.text), None
            )
            if not strip_thinking(reply).strip():
                raise ValueError("Empty map response")
            # The source card in the excerpt also covers passages that did
            # not fit. Their files were read, so they can confirm it.
            opened = {c.path for c in excerpt.passages}
            originals = [c for c in document.passages if c.path in opened]
            notes[document.number] = parse_notes(
                reply, template, document.number, excerpt.text,
                tuple(c.text for c in originals),
                source_ids=tuple(citations[c.path.as_posix()]
                                 for c in originals),
                grouped=len(document.paths) > 1,
                incomplete_members=incomplete,
            )
        except Exception as error:  # Cancellation is not a document failure.
            notes[document.number] = DocumentNotes(
                document.number, failure=str(error) or type(error).__name__
            )
    return notes


@dataclass(frozen=True, slots=True)
class _Reading:
    """What was read of the documents, and what the notes can cite.

    Attributes
    ----------
    notes: dict[int, DocumentNotes]
        Notes and checks of every document, by its number.
    failed: list[int]
        Documents that could not be read.
    coverage: dict[int, list[dict[str, object]]]
        Per document, what was read of each of its files.
    incomplete: list[int]
        Documents with a file that was not read.
    uncertain: list[dict[str, object]]
        Checks without a clear answer: document, section and reason.
    passages: dict[int, dict[str, Chunk]]
        Per file number, the passages that were read.
    representatives: dict[int, Chunk]
        Per file number, the passage that stands for the file as evidence.
    memberships: dict[int, set[int]]
        Per file number, the documents it was read for.
    declared: dict[int, set[int]]
        Per file number, the documents it belongs to.

    """

    notes: dict[int, DocumentNotes]
    failed: list[int]
    coverage: dict[int, list[dict[str, object]]]
    incomplete: list[int]
    uncertain: list[dict[str, object]]
    passages: dict[int, dict[str, Chunk]]
    representatives: dict[int, Chunk]
    memberships: dict[int, set[int]]
    declared: dict[int, set[int]]


def _reading(
    documents: Sequence[ProjectDocument],
    excerpts: Mapping[int, DocumentExcerpt], citations: Mapping[str, int],
    notes: dict[int, DocumentNotes],
) -> _Reading:
    """Collect what the notes were taken from.

    Parameters
    ----------
    documents: Sequence[ProjectDocument]
        The documents.
    excerpts: Mapping[int, DocumentExcerpt]
        What was read of each document, by its number.
    citations: Mapping[str, int]
        The number of each physical file.
    notes: dict[int, DocumentNotes]
        The documents' notes.

    Returns
    -------
    _Reading
        The notes with their files and passages.

    """

    failed = [n for n, found in notes.items() if found.failure]
    coverage = {
        doc.number: _member_coverage(doc, excerpts[doc.number],
                                     doc.number in failed)
        for doc in documents
    }
    uncertain = [
        {"document": number, "section": section, "reason": check.why
         or _WORDS.NOT_ESTABLISHED}
        for number, found in sorted(notes.items()) if not found.failure
        for section, check in found.checks.items()
        if check.answer == CHECK_UNCLEAR
        or check.answer == CHECK_YES and check.why
    ]
    # Shared preparation is reused, but each map's actual input and cost
    # are independent. Failed maps contribute no evidence or source IDs.
    passages: dict[int, dict[str, Chunk]] = defaultdict(dict)
    memberships: dict[int, set[int]] = defaultdict(set)
    for document in documents:
        if document.number in failed:
            continue
        for passage in excerpts[document.number].passages:
            n = citations[passage.path.as_posix()]
            passages[n][passage.identifier] = passage
            memberships[n].add(document.number)
    # Two documents that share a supplement stay two documents that agree,
    # also when only one of them could be read with it.
    declared: dict[int, set[int]] = defaultdict(set)
    for doc in documents:
        for path in doc.paths:
            n = citations[path.as_posix()]
            if n in passages:
                declared[n].add(doc.number)
    return _Reading(
        notes=notes,
        failed=failed,
        coverage=coverage,
        incomplete=[n for n, rows in coverage.items()
                    if any(row["status"] != "read" for row in rows)],
        uncertain=uncertain,
        passages=passages,
        representatives={
            n: _evidence_passage(n, tuple(found.values()), tuple(
                notes[group] for group in sorted(memberships[n])
            )) for n, found in passages.items()
        },
        memberships=memberships,
        declared=declared,
    )


def _write_sections(
    template: ReportTemplate, documents: Sequence[ProjectDocument],
    reading: _Reading, settings: ProjectSummarySettings, calls: _ModelCalls,
    failures: list[str], *, logical: bool, labels: bool,
) -> dict[str, str]:
    """Write every section of the report; a failed one says so.

    Parameters
    ----------
    template: ReportTemplate
        The project template.
    documents: Sequence[ProjectDocument]
        The documents.
    reading: _Reading
        Their notes.
    settings: ProjectSummarySettings
        Validated settings.
    calls: _ModelCalls
        The model.
    failures: list[str]
        Gets what could not be written or stays wrong after the repairs.
    logical: bool
        Whether a document has several files.
    labels: bool
        Whether the report names documents by their group, such as ``G1``.

    Returns
    -------
    dict[str, str]
        The text of the sections, by their name.

    """

    texts = {n: "\n".join(c.text for c in passages.values())
             for n, passages in reading.passages.items()}
    written: dict[str, str] = {}
    for section in template.sections:
        calls.context.progress(f"Writing {section.name}")
        try:
            if section.source == SECTION_SOURCE_NOTES:
                written[section.name] = _write_section(
                    template, section, reading.notes, documents, texts,
                    settings, calls.ask, calls.write, failures,
                    logical=logical, memberships=reading.declared,
                    read_memberships=reading.memberships,
                ) if texts else _WORDS.NOTHING_READ
            elif section.source == SECTION_SOURCE_PER_DOCUMENT:
                written[section.name] = per_document_markdown(
                    section, documents, reading.notes, logical=labels
                )
            elif section.source == SECTION_SOURCE_DOCUMENTS:
                written[section.name] = documents_line(
                    documents, logical=labels
                )
            elif section.source == SECTION_SOURCE_KEY_DOCUMENTS:
                written[section.name] = _key_documents(
                    section, documents, reading, calls, labels=labels
                )
        except Exception as error:  # Reported; the other sections go on.
            failures.append(f"{section.name}: {error}")
            written[section.name] = _WORDS.NOT_WRITTEN
    return written


def _key_documents(
    section: TemplateSection, documents: Sequence[ProjectDocument],
    reading: _Reading, calls: _ModelCalls, *, labels: bool,
) -> str:
    """Let the model choose documents and list them with their titles.

    Parameters
    ----------
    section: TemplateSection
        The section, with its number of items.
    documents: Sequence[ProjectDocument]
        The documents; those whose main file was read can be chosen.
    reading: _Reading
        Their notes.
    calls: _ModelCalls
        The model.
    labels: bool
        Whether the report names documents by their group.

    Returns
    -------
    str
        One line per chosen document.

    """

    eligible = [doc for doc in documents
                if reading.coverage[doc.number][0]["status"] == "read"]
    if not eligible:
        return _WORDS.NO_MAIN_FILE_READ
    lines = {n: " ".join(found.notes.values())
             for n, found in reading.notes.items() if not found.failure}
    reply = calls.ask(*key_documents_prompt(
        section, eligible, lines, logical=labels,
    ), None)
    most = section.items[1] if section.items else 3
    titles = {d.number: d.title for d in eligible}
    return "\n".join(
        f"- {titles[n]} [{n}]"
        for n in chosen_numbers(reply, titles.keys(), most)
    )


def _write_headline(
    template: ReportTemplate, written: Mapping[str, str], attempts: int,
    calls: _ModelCalls, failures: list[str],
) -> str:
    """Write the headline from the sections.

    Parameters
    ----------
    template: ReportTemplate
        The project template, with a character limit for its headline.
    written: Mapping[str, str]
        The text of the sections.
    attempts: int
        Rewrites of a headline that is too long.
    calls: _ModelCalls
        The model.
    failures: list[str]
        Gets why there is no headline.

    Returns
    -------
    str
        The headline, or the template's title when it fails.

    """

    try:
        system, prompt = headline_prompt(template, list(written.items()))
        line, _ = generate_headline(
            system, prompt, template.headline_characters,
            attempts, calls.write, calls.context.progress,
        )
        return fitted_headline(line, template.headline_characters)
    except Exception as error:  # The title stands in.
        failures.append(_WORDS.NO_HEADLINE.format(error=error))
        return template.title


def _problems(
    check: ReportCheck, failures: Sequence[str], reading: _Reading,
    *, labels: bool,
) -> list[str]:
    """List what is wrong with the report, for its last section.

    Parameters
    ----------
    check: ReportCheck
        The report compared with its template.
    failures: Sequence[str]
        What could not be read or written.
    reading: _Reading
        The notes, with failed documents and unclear checks.
    labels: bool
        Whether the report names documents by their group.

    Returns
    -------
    list[str]
        One sentence each; the first of many unclear checks by name.

    """

    problems = [*check.problems(), *failures]
    if reading.failed:
        problems.append(_WORDS.NOT_READ.format(
            names=", ".join(f"G{n}" for n in reading.failed)))
    if reading.uncertain:
        shown = reading.uncertain[:_UNCERTAIN_SHOWN]
        details = "; ".join(
            (f"G{item['document']}" if labels else f"[{item['document']}]")
            + f" {item['section']} ({item['reason']})"
            for item in shown
        )
        remainder = len(reading.uncertain) - len(shown)
        if remainder:
            details = _WORDS.MORE_CHECKS.format(
                checks=details, number=remainder)
        problems.append(counted(
            len(reading.uncertain), _WORDS.UNRESOLVED, checks=details))
    return problems


def _coverage(
    documents: Sequence[ProjectDocument], omitted: Sequence[ProjectDocument],
    reading: _Reading, *, logical: bool,
) -> str:
    """Write the section saying which documents and files were read.

    Coverage is a separate contract from structural template checks.

    Parameters
    ----------
    documents: Sequence[ProjectDocument]
        The documents of the report.
    omitted: Sequence[ProjectDocument]
        Documents beyond the limit. They have no citation, because they
        were never read.
    reading: _Reading
        What was read of each file.
    logical: bool
        Whether a document has several files.

    Returns
    -------
    str
        The section, or an empty string when every document is one file
        that was read.

    """

    texts = []
    if omitted:
        shown = omitted[:_OMITTED_NAMES_SHOWN]
        names = ", ".join(f"`{doc.path.as_posix()}`" for doc in shown)
        remaining = len(omitted) - len(shown)
        if remaining:
            names = _WORDS.AND_MORE.format(names=names, number=remaining)
        texts.append(_WORDS.LEFT_OUT.format(
            selected=len(documents), number=len(documents) + len(omitted),
            names=names))
    if reading.incomplete or logical:
        text = counted(
            len(reading.representatives), _WORDS.GROUPS_READ,
            read=len(documents) - len(reading.failed), total=len(documents))
        if any(row["status"] == "unavailable"
               or row["read_passages"] < row["indexed_passages"]
               for rows in reading.coverage.values() for row in rows):
            text += f" {_WORDS.PARTS_UNREAD}"
        texts.append(text)
        lines = []
        for n, rows in reading.coverage.items():
            members = "; ".join(
                _WORDS.FILE_UNAVAILABLE.format(
                    path=row["path"],
                    why=why_unavailable(row["unavailable"] or ["unindexed"]),
                ) if row["status"] == "unavailable" else
                _WORDS.FILE_READ.format(
                    path=row["path"], status=_WORDS.STATUSES[row["status"]],
                    read=row["read_passages"],
                    passages=row["indexed_passages"])
                for row in rows
            )
            lines.append(f"- G{n}: {members}")
        texts.append("\n".join(lines))
    if not texts:
        return ""
    return "\n\n".join((_WORDS.COVERAGE, *texts)) + "\n\n"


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
    template = _requested_template(settings, request, context, summary)
    if isinstance(template, ToolResult):
        return template
    summary["template"] = template.name

    # Template validation must complete before any source service is used.
    try:
        sources, _ = resolved_search_sources(
            replace(request, question=without_report_references(
                request.question, selected_name=template.name,
            )), context, policy=source_policies(settings)[0],
        )
    except DocumentResolutionError as error:
        context.done("Unresolved document", evidence_count=0)
        return ToolResult(error.decision.message(), (), {
            **summary, "source_resolution": error.decision.record(),
        })
    eligible = group_documents(sources, card_limit=settings.max_documents)
    if not eligible:
        context.done("No documents", evidence_count=0)
        return ToolResult(
            _WORDS.NO_DOCUMENTS, (),
            summary,
        )
    indexed = sum(any(c.path == doc.path for c in doc.passages)
                  for doc in eligible)
    documents = eligible[:settings.max_documents]
    omitted = eligible[settings.max_documents:]

    citations = physical_citations(documents)
    words = query_words(template_texts(template))
    full_excerpts, quick_excerpts = (
        {doc.number: prepare_excerpt(doc, words, tokens, citations)
         for doc in documents}
        for tokens in (settings.document_tokens,
                       _config.QUICK_DOCUMENT_TOKENS)
    )
    plan = _plan(template, documents, settings, len(omitted),
                 full_excerpts, quick_excerpts)
    choice, asked = confirm_plan(
        plan, settings.confirmation, settings.large_batches, context
    )
    summary.update({"documents": len(documents), "left_out": len(omitted),
                    "asked": asked, "choice": choice})
    if choice == PLAN_CHOICE_CANCEL:
        context.done("Cancelled", evidence_count=0)
        return ToolResult(
            _WORDS.CANCELLED.format(report=template.title), (),
            summary,
        )

    excerpts = (quick_excerpts if choice == PLAN_CHOICE_QUICK
                else full_excerpts)
    sources.validate()
    calls = _ModelCalls(context)
    notes = _take_notes(template, documents, excerpts, citations, calls)
    map_calls = calls.count
    reading = _reading(documents, excerpts, citations, notes)
    representatives = reading.representatives
    summary["failed"] = reading.failed
    summary["uncertain_checks"] = reading.uncertain

    logical = any(len(doc.paths) > 1 or doc.unavailable for doc in documents)
    # Also a report on single files needs group labels when one of them has
    # no citation number, because it was not read.
    labels = logical or bool(reading.incomplete)
    failures = [f"G{n}: {issue}" for n, found in notes.items()
                for issue in found.issues]
    written = _write_sections(
        template, documents, reading, settings, calls, failures,
        logical=logical, labels=labels,
    )
    headline = template.title
    if template.headline_characters and reading.passages:
        headline = _write_headline(
            template, written, settings.repair_attempts, calls, failures
        )

    parts = [f"# {headline}"]
    for section in template.sections:
        text = written.get(section.name, "")
        if section.inline:
            parts.append(f"**{section.name}:** {text}")
        else:
            parts.append(f"## {section.name}\n\n{text}")
    problems = _problems(
        check_report("\n\n".join(parts), template, _config.TEMPLATE_RULES),
        failures, reading, labels=labels,
    )
    valid = not (problems or omitted or reading.incomplete)
    # The saved artifact must disclose its status without requiring the
    # reader to find the checks at the end or inspect result metadata.
    if not valid:
        parts.insert(1, f"> {_WORDS.PARTIAL}")
    # What the checks still found is kept with the report, for whoever
    # reads the file later.
    checked = (
        f"{_WORDS.CHECK}\n\n"
        + "\n".join(f"- {problem}" for problem in problems) + "\n\n"
        if problems else ""
    )
    final = (
        "\n\n".join(parts) + "\n\n---\n\n" + checked
        + _coverage(documents, omitted, reading, logical=logical)
        + documents_list(
            documents, sources=representatives, logical=labels,
            memberships=reading.memberships,
        ) + "\n"
    )
    sources.validate()
    saved = save_output_file(
        context.project_root, f"{template.name}_project_report.md", final,
        validate=context.validate_publication,
    )
    summary.update({
        "report": saved.as_posix(),
        "valid": valid,
        "status": "complete" if valid else "partial",
        "coverage": {
            "indexed": indexed,
            "selected": len(documents),
            "read": len(documents) - len(reading.failed),
            "omitted": [doc.path.as_posix() for doc in omitted],
            "failed": reading.failed,
        },
        "eligible_documents": len(eligible),
        "member_coverage": [{"group": doc.number,
                             "anchor": doc.path.as_posix(),
                             "members": reading.coverage[doc.number]}
                            for doc in documents],
        "incomplete_groups": reading.incomplete,
        "physical_sources": {
            str(n): passage.path.as_posix()
            for n, passage in sorted(representatives.items())
        },
        "physical_locations": {str(n): {
            "path": passage.path.as_posix(),
            "start_line": passage.start_line, "end_line": passage.end_line,
            "section": passage.section, "cell": passage.cell,
            "kind": passage.kind,
        } for n, passage in sorted(representatives.items())},
        "work": {
            "model_calls": calls.count,
            "map_calls": map_calls,
            "prompt_tokens": calls.prompt_tokens,
            "mapped_passages": sum(len(excerpts[n].passages)
                                   for n in notes
                                   if n not in reading.failed),
            "unique_physical_passages": sum(
                len(found) for found in reading.passages.values()
            ),
        },
        "estimated_tokens": estimate_tokens(final),
    })
    note = f"\n\n*{_WORDS.SAVED.format(path=saved.as_posix())}*"
    evidence = tuple(
        _chunk_evidence(passage, number)
        for number, passage in sorted(representatives.items())
    )
    context.done(
        f"Wrote the {template.title}", evidence_count=len(evidence)
    )
    return ToolResult(final.rstrip() + note, evidence, summary)
