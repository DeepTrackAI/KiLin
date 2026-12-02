"""Discover report templates without sharing a workspace namespace.

The two bundled report tools share a syntax, but not resources or limits.
Inspect each namespace using its owner's rules. Resolve named requests
across the report namespaces so an ambiguous title cannot silently select
a report with a different scope.

Key Features
------------

- Read only the two known report namespaces, never arbitrary plugin files.
- Recognize exact qualified paths and explicit document or project scope.
- Keep existing report-name matching and deterministic diagnostics.

Module Structure
----------------

- ``report_entries`` and ``sibling_report_entries``: inspect namespaces.
- ``report_matches`` and ``select_report_matches``: resolve named requests.
- ``report_intent_override``: resolve explicit report routing cues.

Examples
--------
>>> from kilin.tools._shared.report_selection import qualified_references
>>> qualified_references('use templates/project_summary/report.md')
(('project_summary', 'report'),)

"""

from __future__ import annotations

from pathlib import Path
import re
from typing import TYPE_CHECKING, Final, TypeAlias
from unicodedata import normalize

from kilin.source_eligibility import without_source_filenames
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
from kilin.workspace_resources import templates_folder

if TYPE_CHECKING:
    from kilin.project_type import ProjectType

__all__ = [
    "CHECK_TEMPLATE",
    "LIST_TEMPLATES",
    "ReportEntry",
    "OwnedReportEntry",
    "report_entries",
    "sibling_report_entries",
    "qualified_references",
    "without_report_references",
    "report_matches",
    "select_report_matches",
    "report_intent_override",
]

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
_PROJECT_SCOPE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:whole|entire)\s+(?:project|collection)|"
    r"(?:all|every)\s+(?:of\s+)?(?:the\s+)?"
    r"(?:papers|documents|articles)|"
    r"(?:project|collection)\s+(?:report(?:\s+templates?)?|templates?)|"
    r"summari[sz]e\s+(?:this|the|my|our)\s+(?:project|collection))\b",
    re.I,
)
_DOCUMENT_SCOPE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:one|single|individual)\s+(?:paper|document|article)|"
    r"(?:paper|document)\s+report)\b", re.I,
)
LIST_TEMPLATES: Final[re.Pattern[str]] = re.compile(
    r"\b(?:list|which|what|show|available)\b[^\n]{0,40}\btemplates\b"
    r"|\btemplates\b[^\n]{0,40}\b(?:do\s+(?:i|we)\s+have|available)\b",
    re.I,
)
CHECK_TEMPLATE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:check|validate|test|verify)\b[^\n]{0,40}\btemplate\b", re.I,
)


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
    list of tuple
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
        malformed quoted path retains its owner with an empty stem so
        routing can return a diagnostic instead of selecting a default.

    """

    return tuple(dict.fromkeys(
        (owner, stem) for owner, stem, _ in _qualified_mentions(question)
        if owner in _OWNERS
    ))


def without_report_references(question: str) -> str:
    """Remove qualified template paths before selecting a source document.

    Parameters
    ----------
    question: str
        Original request, possibly naming a template and a source.

    Returns
    -------
    str
        Question without the qualified template paths.

    """

    # Remove exactly the same spans used to resolve the requested format.
    for _, _, (start, end) in reversed(_qualified_mentions(question)):
        question = question[:start] + " " + question[end:]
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

    project = bool(_PROJECT_SCOPE.search(question))
    document = bool(_DOCUMENT_SCOPE.search(question))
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
        Matched entries, retaining namespace identity. Exact qualified
        paths take precedence; a scope phrase resolves cross-tool ties.

    Raises
    ------
    ValueError
    If a qualified path is malformed, ambiguous, belongs to another
    tool, or does not identify an existing report template.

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
    str or None
        Explicitly selected report intent, otherwise None (keep existing
        cue ordering). No model or filesystem operation is performed.

    """

    qualified = qualified_references(question)
    by_owner = {
        owner: [(key, intent) for key, intent in project.intents.items()
                if intent.tool is not None and intent.tool.name == owner]
        for owner in _OWNERS
    }
    action = without_source_filenames(without_report_references(question))
    if LIST_TEMPLATES.search(action) or CHECK_TEMPLATE.search(action):
        # The existing inventory/check operation belongs to the document
        # tool but may describe both namespaces without running a report.
        if qualified or any(key in matched for key, _ in
                            by_owner[TOOL_GENERATE_PAPER_SUMMARY]):
            candidates = by_owner[TOOL_GENERATE_PAPER_SUMMARY]
            generic = [key for key, intent in candidates
                       if intent.tool.settings.template == "choose"]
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
                   if intent.tool.settings.template == "choose"]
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
                 if intent.tool.settings.template != "choose"
                 and _alias_spans(intent.tool.settings.template, text)]
        if len(fixed) == 1:
            return fixed[0]
        generic = [key for key, intent in candidates
                   if intent.tool.settings.template == "choose"]
        if generic:
            return generic[0]
    return None
