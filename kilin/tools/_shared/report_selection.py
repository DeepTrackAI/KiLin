"""Discover report templates without sharing a workspace namespace.

The two bundled report tools share a syntax, but not resources or limits.
Inspect each namespace using its owner's rules. Resolve named requests
across the report namespaces so an ambiguous title cannot silently select
a report with a different scope.

Key Features
------------

- Read only the two known report namespaces, never arbitrary plugin files.
- Recognize exact qualified paths and explicit document or project scope.
- Prefer the longest name that a request contains, and say which names are
  possible when several remain.

Module Structure
----------------

- ``shipped_templates``: the packaged templates for a new project.
- ``ReportEntry`` and ``OwnedReportEntry``: a template file with its
  problem, if any, and the report tool it belongs to.
- ``report_entries`` and ``sibling_report_entries``: inspect namespaces.
- ``qualified_references`` and ``without_report_references``: find the
  template paths in a request, or take them out before looking for sources.
- ``report_matches`` and ``select_report_matches``: resolve named requests.
- ``TEMPLATE_CHOOSE``: the setting that leaves the template to the request
  and the user.
- ``ReportSelectionMessages``, ``choose_report_template``: select a
  template using its owner's validation and diagnostic policy.
- ``report_routing``: construct dynamic template cues and descriptions.
- ``report_intent_override``: resolve explicit report routing cues.

Examples
--------
>>> from kilin.tools._shared.report_selection import qualified_references
>>> qualified_references('use templates/project_summary/report.md')
(('project_summary', 'report'),)

"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
import re
from typing import TYPE_CHECKING, Final, TypeAlias
from unicodedata import normalize

from kilin.languages import MESSAGES
from kilin.source_eligibility import without_source_filenames
from kilin.tools._contract import ToolRouting
from kilin.tools._registry import (
    TOOL_GENERATE_PAPER_SUMMARY,
    TOOL_PROJECT_SUMMARY,
    registered_tools,
)
from kilin.tools._shared.report_templates import (
    ReportTemplate,
    SCOPE_DOCUMENT,
    SCOPE_PROJECT,
    TemplateRules,
    TemplateScope,
    load_template,
    template_names,
)
from kilin.workspace_resources import (
    WorkspaceResource, template_resource, templates_folder,
)

_WORDS: Final = MESSAGES.reports

if TYPE_CHECKING:
    from kilin.project_type import ProjectType

__all__ = [
    "ReportEntry",
    "ReportSelectionMessages",
    "TEMPLATE_CHOOSE",
    "choose_report_template",
    "report_routing",
    "OwnedReportEntry",
    "report_entries",
    "sibling_report_entries",
    "qualified_references",
    "without_report_references",
    "report_matches",
    "select_report_matches",
    "report_intent_override",
    "shipped_templates",
]

TEMPLATE_CHOOSE: Final[str] = "choose"

ReportEntry: TypeAlias = tuple[str, ReportTemplate | None, str]
OwnedReportEntry: TypeAlias = tuple[str, ReportEntry]
_OWNERS: Final[tuple[str, str]] = (
    TOOL_GENERATE_PAPER_SUMMARY, TOOL_PROJECT_SUMMARY,
)
_QUALIFIED_START: Final[re.Pattern[str]] = re.compile(
    r"(?:(?P<quote>[`'\"])|(?<![\w/\\`'\"]))templates/(?P<owner>"
    r"[a-z][a-z0-9_]*)/",
    re.I,
)
_PATH_END: Final[str] = r"(?=$|[\s,;:!?)\]}]|\.(?![\w./-]))"
_BARE_MARKDOWN: Final[re.Pattern[str]] = re.compile(
    r"[^/\\\r\n`\"]*?\.md" + _PATH_END,
    re.I,
)


def shipped_templates(
    folder: Path, template: str, tool: str,
) -> tuple[WorkspaceResource, ...]:
    """Declare the packaged templates that an intent needs in a project.

    Parameters
    ----------
    folder: pathlib.Path
        Folder with the templates that the tool ships.
    template: str
        The template of the intent, or ``TEMPLATE_CHOOSE``.
    tool: str
        The report tool.

    Returns
    -------
    tuple[WorkspaceResource, ...]
        For ``TEMPLATE_CHOOSE``, all templates and the guide to the format.
        Otherwise the named template, or none when the tool does not ship
        it: the user can provide it later.

    """

    if template == TEMPLATE_CHOOSE:
        sources = sorted(folder.glob("*.md"))
    else:
        source = folder / f"{template}.md"
        sources = [source] if source.exists() else []
    return tuple(template_resource(source, tool) for source in sources)


def report_entries(
    folder: Path, rules: TemplateRules, scope: TemplateScope,
) -> list[ReportEntry]:
    """Read one namespace with its owning report tool's validation rules.

    Parameters
    ----------
    folder: pathlib.Path
        Explicit template namespace.
    rules: TemplateRules
        Limits of the tool that consumes these templates.
    scope: TemplateScope
        Scope required by the namespace.

    Returns
    -------
    list[ReportEntry]
        Sorted IDs, parsed templates, and validation problems. Invalid
        files, including misplaced report templates, are not selectable.

    """

    found = []
    for name in template_names(folder):
        try:
            template = load_template(name, folder, rules)
            if template.scope != scope:
                if scope == SCOPE_PROJECT:
                    raise ValueError(
                        f"{name}: individual-document template belongs to "
                        "individual documents, not project reports."
                    )
                raise ValueError(
                    f"{name}: template is for project reports, "
                    "not individual papers."
                )
        except (ValueError, UnicodeError, OSError) as error:
            found.append((name, None, str(error)))
        else:
            found.append((name, template, ""))
    return found


def sibling_report_entries(
    project_root: Path, owner: str,
) -> list[ReportEntry]:
    """Inspect the other report namespace for cross-report diagnostics.

    Parameters
    ----------
    project_root: pathlib.Path
        Project workspace.
    owner: str
        Identifier of the executing report tool.

    Returns
    -------
    list[ReportEntry]
        Sibling report entries, validated with its own packaged limits;
        empty if the sibling folder is absent or cannot be safely read.

    Notes
    -----
    Only these two report tools participate. An unrelated plugin need not
    use the report syntax. Never import the sibling's executable module
    from the caller, or traverse a linked sibling directory.

    """

    other = next(name for name in _OWNERS if name != owner)
    try:
        folder = templates_folder(project_root, other)
    except (ValueError, OSError):
        return []
    if not folder.is_dir():
        return []
    data = registered_tools()[other].internal_defaults["TEMPLATE_VALIDATION"]
    rules = TemplateRules(
        limit_tolerance=data["LIMIT_TOLERANCE"],
        min_total_words=data["MIN_TOTAL_WORDS"],
    )
    scope = SCOPE_PROJECT if other == TOOL_PROJECT_SUMMARY else SCOPE_DOCUMENT
    return report_entries(folder, rules, scope)


def _fold_name(name: str) -> str:
    """Normalize case and equivalent Unicode spellings for name matching.

    Parameters
    ----------
    name: str
        Filename stem, title or text containing a template reference.

    Returns
    -------
    str
        Case-folded NFC text, independent of filesystem normalization.

    """

    return normalize("NFC", name.casefold())


def _qualified_mentions(
    question: str,
) -> list[tuple[str, str, tuple[int, int]]]:
    """Find complete qualified template paths and their text spans.

    Parameters
    ----------
    question: str
        User request containing workspace-relative report paths.

    Returns
    -------
    list[tuple[str, str, tuple[int, int]]]
        Owner, case-folded stem, and span of each reference, including
        delimiters. An unclosed delimiter produces an empty stem.

    Notes
    -----
    Quoted paths take their entire filename literally. A bare Markdown
    path ends at the first complete .md suffix; an extensionless path
    consumes the remaining text up to the next reference or line break.
    Never truncate a possible filename at its first space or period.

    """

    starts = list(_QUALIFIED_START.finditer(question))
    mentions = []
    for index, match in enumerate(starts):
        stop = (starts[index + 1].start() if index + 1 < len(starts)
                else len(question))
        tail = question[match.end():stop].split("\n", 1)[0]
        quote = match["quote"]
        if quote:
            closing = tail.find(quote)
            filename = tail[:closing] if closing >= 0 else ""
            length = closing + 1 if closing >= 0 else len(tail)
        else:
            markdown = _BARE_MARKDOWN.match(tail)
            filename = (markdown[0] if markdown else
                        tail.rstrip(" \t\r.,;:!?)]}"))
            length = len(filename)
        stem = _fold_name(filename)
        if stem.endswith(".md"):
            stem = stem[:-3]
        mentions.append((match["owner"].casefold(), stem,
                         (match.start(), match.end() + length)))
    return mentions


def qualified_references(question: str) -> tuple[tuple[str, str], ...]:
    """Return distinct explicitly qualified report references.

    Parameters
    ----------
    question: str
        User request, optionally naming a workspace-relative template path.

    Returns
    -------
    tuple[tuple[str, str], ...]
        Tool IDs and normalized, case-folded stems in mention order. A
        malformed quoted path gives its owner with an empty stem, so that
        the answer can name the problem instead of using a default.

    """

    return tuple(dict.fromkeys(
        (owner, stem) for owner, stem, _ in _qualified_mentions(question)
        if owner in _OWNERS
    ))


def without_report_references(
    question: str, *, selected_name: str | None = None,
) -> str:
    """Remove accepted template references before selecting source files.

    Parameters
    ----------
    question: str
        Original request, possibly naming a template and a source.
    selected_name: str | None, optional
        Validated template name, if already selected by the report tool.

    Returns
    -------
    str
        Question without the qualified template paths.

    """

    # Remove exactly the same spans used to resolve the requested format.
    for _, _, (start, end) in reversed(_qualified_mentions(question)):
        question = question[:start] + " " + question[end:]
    if selected_name is not None:
        # A bare template filename is a format only in an explicit format
        # clause. A separately named source with that basename stays.
        name = re.escape(selected_name + ".md")
        question = re.sub(
            rf"{_WORDS.USES_TEMPLATE}[`\"']?{name}[`\"']?"
            r"(?![\w/-]|\.[\w./-])",
            " ", question, flags=re.I,
        )
    return question


def _scope_owner(question: str) -> str | None:
    """Recognize an unambiguous explicit report-scope phrase.

    Parameters
    ----------
    question: str
        User request.

    Returns
    -------
    str or None
        Report owner if exactly one scope is requested.

    """

    project = bool(_WORDS.PROJECT_SCOPE.search(question))
    document = bool(_WORDS.DOCUMENT_SCOPE.search(question))
    if project == document:
        return None
    return TOOL_PROJECT_SUMMARY if project else TOOL_GENERATE_PAPER_SUMMARY


def _alias_spans(alias: str, text: str) -> list[tuple[int, int]]:
    """Find complete mentions of a report alias in normalized text.

    Parameters
    ----------
    alias: str
        Template name, filename or title.
    text: str
        Case-folded, NFC-normalized request with collapsed whitespace.

    Returns
    -------
    list of tuple
        Matching character spans, allowing natural separator variants.

    """

    words = [word for word in re.split(r"[\s_-]+", _fold_name(alias))
             if word]
    if not words:
        return []
    pattern = r"(?<!\w)" + r"[\s_-]+".join(
        re.escape(word) for word in words
    ) + r"(?!\w)"
    return [match.span() for match in re.finditer(pattern, text)]


def report_matches(
    question: str, inventories: dict[str, list[ReportEntry]],
) -> list[OwnedReportEntry]:
    """Find named entries across the two report namespaces.

    Parameters
    ----------
    question: str
        User request.
    inventories: dict[str, list[ReportEntry]]
        Entries grouped by report owner.

    Returns
    -------
    list[OwnedReportEntry]
        Matched entries with their owners. Exact qualified paths take
        precedence; a scope phrase resolves cross-tool ties.

    Raises
    ------
    ValueError
        If a qualified path is malformed, ambiguous, belongs to another
        tool, or does not identify a report template of the project.

    """

    entries = [(owner, entry) for owner, values in inventories.items()
               for entry in values]
    mentions = _qualified_mentions(question)
    qualified = tuple(dict.fromkeys(
        (owner, name) for owner, name, _ in mentions
    ))
    if qualified:
        for owner, _ in qualified:
            if owner not in _OWNERS:
                raise ValueError(
                    f"Template namespace {owner!r} belongs to another "
                    "tool, not a built-in report tool."
                )
        # A bare .md terminator can also occur inside a longer filename.
        # If the longer reading is present in the inventory, require a
        # quote instead of silently choosing a shorter format.
        for owner, _, (start, end) in mentions:
            if question[start] in "`'\"":
                continue
            tail = _fold_name(question[start:])
            path = _fold_name(question[start:end])
            for key, entry in entries:
                if key != owner:
                    continue
                candidate = f"templates/{owner}/{_fold_name(entry[0])}.md"
                if (candidate.startswith(path) and len(candidate) > len(path)
                    and re.match(re.escape(candidate) + _PATH_END, tail)):
                    raise ValueError(
                        "Ambiguous unquoted report path. Name exactly one "
                        "template by its complete path in backticks or quotes."
                    )
        matches = []
        for owner, name in qualified:
            if not name:
                raise ValueError(
                    f"Invalid qualified report reference for {owner!r}. "
                    "Name a complete template path."
                )
            named = [(key, entry) for key, entry in entries
                     if key == owner and _fold_name(entry[0]) == name]
            if not named:
                raise ValueError(
                    f"Unknown report template `templates/{owner}/{name}.md`. "
                    "Add it to that tool's template folder or name another."
                )
            matches.extend(named)
        return matches

    # Discard shorter aliases embedded in longer matches, across namespaces.
    # Separate mentions and identical titles remain distinct candidates.
    text = " ".join(_fold_name(question).split())
    hits: list[tuple[int, tuple[int, int]]] = []
    for index, (_, (name, template, _)) in enumerate(entries):
        aliases = {name, f"{name}.md"}
        if template is not None:
            aliases.add(template.title)
        for alias in aliases:
            hits.extend((index, span) for span in _alias_spans(alias, text))
    surviving = [(index, (start, end)) for index, (start, end) in hits
                 if not any(
                     left <= start and end <= right
                     and (left, right) != (start, end)
                     for _, (left, right) in hits
                 )]
    matched = {index for index, _ in surviving}
    result = [item for index, item in enumerate(entries) if index in matched]
    scope = _scope_owner(question)
    # A scope resolves a shared alias, not two separately named reports.
    spans = {owner: {span for index, span in surviving
                     if entries[index][0] == owner} for owner in _OWNERS}
    if scope and spans[_OWNERS[0]] == spans[_OWNERS[1]]:
        result = [item for item in result if item[0] == scope]
    return result


def select_report_matches(
    question: str, owner: str, found: list[ReportEntry],
    other: list[ReportEntry],
) -> list[ReportEntry]:
    """Resolve named entries for one report tool without cross-scope use.

    Parameters
    ----------
    question: str
        User request.
    owner: str
        Executing report tool's identifier.
    found: list[ReportEntry]
        Entries in its own namespace.
    other: list[ReportEntry]
        Entries in the sibling namespace.

    Returns
    -------
    list[ReportEntry]
        Named entries from the executing namespace only.

    Raises
    ------
    ValueError
        If the request names another namespace or is ambiguous across them.

    """

    sibling = next(name for name in _OWNERS if name != owner)
    matches = report_matches(question, {owner: found, sibling: other})
    if any(key != owner for key, _ in matches):
        paths = ", ".join(f"`templates/{key}/{entry[0]}.md`"
                          for key, entry in matches)
        if len(matches) > 1:
            raise ValueError(
                f"Several report templates match: {paths}. "
                "Name exactly one by its qualified path."
            )
        raise ValueError(
            f"{paths} belongs to "
            + ("individual-document reports, not whole-project reports."
               if owner == TOOL_PROJECT_SUMMARY else
               "whole-project reports, not individual papers.")
        )
    return [entry for _, entry in matches]


@dataclass(frozen=True, slots=True)
class ReportSelectionMessages:
    """Owner-supplied diagnostics for the shared selection algorithm.

    Attributes
    ----------
    ambiguous: str
        Diagnostic format containing ``{options}`` for multiple matches.
    invalid_named: str
        Diagnostic format using ``{name}`` and/or ``{error}`` for an
        explicitly named invalid template.
    unreadable_default: str
        Diagnostic format with ``{name}`` and ``{error}`` for a file that
        cannot be read.
    wrong_scope: str
        Diagnostic format with ``{name}`` for a default of the wrong scope.
    no_templates: Callable[[], str]
        Diagnostic for an empty usable inventory, evaluated only on demand.
    no_chooser: Callable[[list[ReportTemplate]], str]
        Diagnostic when several usable templates exist but no user-choice
        service is available.
    choice_prompt: str
        Question displayed with the selectable templates.

    """

    ambiguous: str
    invalid_named: str
    unreadable_default: str
    wrong_scope: str
    no_templates: Callable[[], str]
    no_chooser: Callable[[list[ReportTemplate]], str]
    choice_prompt: str


def choose_report_template(
    question: str, owner: str, found: list[ReportEntry],
    other: list[ReportEntry] | None, default: str,
    choose: Callable[[str, tuple[str, ...]], int | None] | None,
    *, scope: TemplateScope,
    load_default: Callable[[str], ReportTemplate],
    messages: ReportSelectionMessages,
) -> ReportTemplate | None:
    """Select a report template without crossing the owner's namespace.

    Parameters
    ----------
    question: str
        User request, including any explicit template name.
    owner: str
        Executing report tool's registered identifier.
    found: list[ReportEntry]
        Its template inventory, validated with the owner's rules.
    other: list[ReportEntry] or None
        Sibling entries, validated with their owner's rules.
    default: str
        Fixed template name, or ``TEMPLATE_CHOOSE`` for selection.
    choose: Callable[[str, tuple[str, ...]], int | None] or None
        Optional user-choice service.
    scope: TemplateScope
        Scope required of the selected template.
    load_default: Callable[[str], ReportTemplate]
        Owner-bound loader for a fixed default, including its validation
        rules. Called only when the question names no template.
    messages: ReportSelectionMessages
        Scope-specific diagnostics and choice prompt.

    Returns
    -------
    ReportTemplate or None
        Named, default, only usable, or user-selected template. None on
        cancellation or an invalid choice index.

    Raises
    ------
    ValueError
        For invalid, ambiguous, missing or wrong-scope templates, or if
        a choice is required but no chooser is available.

    """

    named = select_report_matches(question, owner, found, other or [])
    if len(named) > 1:
        options = ", ".join(f"`{name}.md`" for name, _, _ in named)
        raise ValueError(messages.ambiguous.format(options=options))
    if named:
        name, template, error = named[0]
        if template is None:
            raise ValueError(messages.invalid_named.format(
                name=name, error=error,
            ))
        return template

    if default != TEMPLATE_CHOOSE:
        try:
            template = load_default(default)
        except (UnicodeError, OSError) as error:
            raise ValueError(messages.unreadable_default.format(
                name=default, error=error,
            )) from error
        if template.scope != scope:
            raise ValueError(messages.wrong_scope.format(name=template.name))
        return template

    usable = [template for _, template, _ in found if template is not None]
    if not usable:
        raise ValueError(messages.no_templates())
    if len(usable) == 1:
        return usable[0]
    if choose is None:
        raise ValueError(messages.no_chooser(usable))
    index = choose(
        messages.choice_prompt,
        tuple(f"{t.title} ({t.name})" for t in usable),
    )
    if type(index) is not int or not 0 <= index < len(usable):
        return None
    return usable[index]


def _short_description(text: str, limit: int, strip_punctuation: bool) -> str:
    """Shorten a router description using the owning tool's policy.

    Parameters
    ----------
    text: str
        Template description.
    limit: int
        Character threshold before truncation.
    strip_punctuation: bool
        Whether to remove trailing commas, semicolons and colons from
        truncated text before appending the ellipsis.

    Returns
    -------
    str
        Normalized description, with an ellipsis if truncated.

    """

    text = " ".join(text.split()).rstrip(". ")
    if len(text) <= limit:
        return text
    shortened = text[:limit].rsplit(" ", 1)[0]
    if strip_punctuation:
        shortened = shortened.rstrip(",;:")
    return shortened + "…"


def report_routing(
    found: list[ReportEntry], claimed: Collection[str], *,
    write_words: str, for_words: str, description_prefix: str,
    description_limit: int, template_limit: int | None = None,
    strip_punctuation: bool = False,
) -> ToolRouting | None:
    """Build dynamic cues from an already validated template inventory.

    Parameters
    ----------
    found: list[ReportEntry]
        Entries from the executing report tool's own namespace.
    claimed: Collection[str]
        Template IDs reserved for other intents of the same tool.
    write_words: str
        Owner-specific regular expression preceding a template alias.
    for_words: str
        Owner-specific regular expression following a template alias.
    description_prefix: str
        Owner-specific introduction to the router's template list.
    description_limit: int
        Character threshold for each template description.
    template_limit: int or None, optional
        Maximum templates described to the router, independently of the
        cues. None (the default) describes every usable template.
    strip_punctuation: bool, optional
        Strip punctuation before a truncation ellipsis. Defaults to False.

    Returns
    -------
    ToolRouting or None
        Cues for all usable unclaimed multiword aliases, and a description
        of available templates; None when no usable template remains.

    """

    usable = [template for name, template, _ in found
              if template is not None and name not in claimed]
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
        cues.append(rf"{write_words}\b(?:{alternatives})\b")
        cues.append(rf"\b(?:{alternatives})\b{for_words}")
    described = "; ".join(
        f"{t.title} ({t.name}): " + _short_description(
            t.description, description_limit, strip_punctuation,
        )
        for t in usable[:template_limit]
    )
    return ToolRouting(tuple(cues), f"{description_prefix}: {described}.")


def report_intent_override(
    project: ProjectType, question: str, matched: tuple[str, ...],
) -> str | None:
    """Prefer explicit report namespace or scope over cue ordering.

    Parameters
    ----------
    project: ProjectType
        Effective project type with dynamic tool cues.
    question: str
        User request.
    matched: tuple[str, ...]
        Intent IDs whose regular expressions matched the question.

    Returns
    -------
    str | None
        The report intent that the question selects; None when it leaves
        the choice to the order of the cues. Neither a model nor a file is
        read for this.

    """

    qualified = qualified_references(question)
    by_owner = {
        owner: [(key, intent) for key, intent in project.intents.items()
                if intent.tool is not None and intent.tool.name == owner]
        for owner in _OWNERS
    }
    action = without_source_filenames(without_report_references(question))
    if (_WORDS.LIST_TEMPLATES.search(action)
            or _WORDS.CHECK_TEMPLATE.search(action)):
        # Listing and checking templates belongs to the tool for single
        # papers. It describes both namespaces and runs no report.
        if qualified or any(key in matched for key, _ in
                            by_owner[TOOL_GENERATE_PAPER_SUMMARY]):
            candidates = by_owner[TOOL_GENERATE_PAPER_SUMMARY]
            generic = [key for key, intent in candidates
                       if intent.tool.settings.template == TEMPLATE_CHOOSE]
            if generic:
                return generic[0]
    if qualified:
        owner, name = qualified[0]
        candidates = by_owner[owner]
        if not candidates:
            # A different report tool can provide a wrong-scope diagnostic.
            return next((key for other in _OWNERS
                         for key, _ in by_owner[other]), None)
        fixed = [key for key, intent in candidates
                 if _fold_name(intent.tool.settings.template) == name]
        generic = [key for key, intent in candidates
                   if intent.tool.settings.template == TEMPLATE_CHOOSE]
        return (fixed or generic or [key for key, _ in candidates])[0]
    scope = _scope_owner(action)
    if scope and by_owner[scope] and any(
        key in matched for owner in _OWNERS if owner != scope
        for key, _ in by_owner[owner]
    ):
        candidates = by_owner[scope]
        cued = [key for key, _ in candidates if key in matched]
        if cued:
            return cued[0]
        # A fixed report intent need not contribute a dynamic cue. A
        # sibling's cue must not override an explicit report scope.
        text = " ".join(_fold_name(action).split())
        fixed = [key for key, intent in candidates
                 if intent.tool.settings.template != TEMPLATE_CHOOSE
                 and _alias_spans(intent.tool.settings.template, text)]
        if len(fixed) == 1:
            return fixed[0]
        generic = [key for key, intent in candidates
                   if intent.tool.settings.template == TEMPLATE_CHOOSE]
        if generic:
            return generic[0]
    return None
