"""Tool ``scan_and_list``: every exact mention, without model analysis.

``scan_and_list`` answers questions such as "list all mentions of transfer
learning" or "how many times does the Smith paper say MRI?" exhaustively.
Ranked retrieval returns only the best matches; this tool inspects every
indexed line instead, and Python, not a model, counts and lists the results.
The router model only names the terms and the document to search, and both
are accepted only when they occur in the user's words.

Only indexed text is scanned: files without searchable text (for example
scanned PDFs) cannot be read, and the answer names them. Matching is literal
apart from letter case and signs that a file prints in another way. With
other spaces, hyphens or underscores, as in "XYZ 2" and "xyz-2" for "XYZ2", it
is another spelling, which the answer names but does not count. Synonyms and
other wordings are not found.

The terms come from ``kilin.tools._shared.terms`` and the mentions from
``kilin.tools._shared.mentions``, as for ``batch_classify``.

Key Features
------------

- **Scope**

    The files that the question names, the document that it describes, or
    every indexed file.

- **Report**

    Counts per file and per term, other spellings, each listed mention with
    its exact lines as evidence, and what was scanned.

- **Long lists**

    A long list can be saved as a Markdown file instead of shown in the
    chat; the counts always include every mention.

Module Structure
----------------

- ``ScanSettings`` and ``parse_settings``

    Settings of ``scan_and_list`` in a project type.

- ``run``

    List and count every exact mention the question asks about.

- ``mention_report``

    Write the answer: counts, listed mentions, and coverage.

Examples
--------
>>> from kilin.tools.scan_and_list import quoted_terms, term_pattern
>>> quoted_terms('list all mentions of "XYZ 2"')
('XYZ 2',)
>>> bool(term_pattern("XYZ 2", True).search("we used xyz-2"))
True

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kilin.languages import counted
from kilin.tools import (
    ToolContext,
    ToolRequest,
    ToolResult,
    reject_unknown,
)
from kilin.tools._shared.long_lists import (
    CHAT_LIST_LIMIT,
    file_name,
    offer_export,
)
from kilin.tools._shared.mentions import (
    MentionScan,
    collect_mentions,
    mention_evidence,
    mention_location,
    mention_snippet,
    other_spellings_note,
)
from kilin.tools._shared.paths import short_names
from kilin.tools._shared.planning import number_of
from kilin.tools._shared.scan_settings import (
    SCAN_SETTING_NAMES, scan_fields,
)
from kilin.tools._shared.terms import either
from . import _configuration as _config
from .languages import MESSAGES as _WORDS

__all__ = [
    "ScanSettings",
    "mention_report",
    "parse_settings",
    "run",
]


@dataclass(frozen=True, slots=True)
class ScanSettings:
    """Settings of ``scan_and_list`` in a project type.

    Attributes
    ----------
    case_sensitive: bool
        Whether letter case must match.
    whole_words: bool
        Whether a term must not continue into adjacent letters or digits.
    context_lines: int
        Lines of context kept around each mention (0-5).
    max_listed: int
        Mentions listed with citations (1-1000); counts include all.

    """

    case_sensitive: bool = _config.DEFAULT_CASE_SENSITIVE
    whole_words: bool = _config.DEFAULT_WHOLE_WORDS
    context_lines: int = _config.DEFAULT_CONTEXT_LINES
    max_listed: int = _config.DEFAULT_MAX_LISTED


def parse_settings(data: dict, where: str) -> ScanSettings:
    """Validate ``scan_and_list`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    ScanSettings
        Validated settings; absent ones take their defaults.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range.

    """

    reject_unknown(where, data, SCAN_SETTING_NAMES)
    return ScanSettings(**scan_fields(data, where, ScanSettings()))


def run(
    settings: ScanSettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """List and count every exact mention the question asks about.

    Parameters
    ----------
    settings: ScanSettings
        The intent's settings.
    request: ToolRequest
        The question and the user's words.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        Counts per file, listed mentions with exact-line evidence, and
        coverage. No answering-model call is made.

    Notes
    -----
    When the list is long, ``offer_export`` may save the full report as a
    Markdown file; the chat answer then keeps only the counts.

    """

    found = collect_mentions(
        settings, request, context, tool="scan_and_list"
    )
    if isinstance(found, ToolResult):
        return found

    scan, summary = found.scan, found.summary
    terms = either(scan.terms)
    saved = offer_export(
        context,
        count=len(scan.mentions),
        what=f"mentions of {terms}",
        name=file_name("mentions", " ".join(scan.terms)),
        validate=found.services.validate,
        markdown=mention_report(
            scan,
            limit=len(scan.mentions),
            unsearchable=found.unsearchable,
            scope_note=found.scope_note,
        ),
    )
    if saved:
        limit = 0  # The file has the list; the chat keeps the counts.
    elif context.choose is not None:
        limit = min(settings.max_listed, CHAT_LIST_LIMIT)
    else:
        limit = settings.max_listed  # Notebooks: nobody to ask.

    evidence = mention_evidence(scan, limit)
    answer = mention_report(
        scan,
        limit=limit,
        unsearchable=found.unsearchable,
        scope_note=found.scope_note,
    )
    if saved:
        summary["saved"] = saved.as_posix()
        text = _WORDS.SAVED.format(
            number=len(scan.mentions), path=saved.as_posix())
        answer += f"\n\n{text}"

    found.services.validate()
    summary["listed"] = len(evidence)
    context.trace.emit(
        "tool.scan_and_list.result",
        component="tool",
        data={key: value for key, value in summary.items() if key != "name"},
        turn_id=context.trace_turn_id,
    )
    context.done(
        f"Found {number_of(len(scan.mentions), 'mention')} in "
        f"{number_of(len(scan.counts()), 'file')}",
        evidence_count=len(evidence),
    )
    return ToolResult(answer, evidence, summary)


def mention_report(
    scan: MentionScan,
    *,
    limit: int,
    unsearchable: Sequence[Path] = (),
    scope_note: str | None = None,
) -> str:
    """Write the answer: counts, listed mentions, and coverage.

    Parameters
    ----------
    scan: MentionScan
        Scan result.
    limit: int
        How many mentions are listed with citations. With 0, the answer
        keeps the counts only: the list is in a file.
    unsearchable: Sequence[pathlib.Path], optional
        Source files with no indexed text, which could not be scanned.
        Defaults to ``()``.
    scope_note: str | None, optional
        How the scanned files were chosen, when not all were scanned.
        Defaults to ``None``.

    Returns
    -------
    str
        Markdown. Listed mention ``n`` cites evidence ``[n]``.

    """

    quoted = either(scan.terms)
    total = len(scan.mentions)
    counts = scan.counts()
    files = len(scan.files_scanned)
    rules = ", ".join(
        [
            _WORDS.CASE_SENSITIVE if scan.case_sensitive
            else _WORDS.IGNORING_CASE,
            _WORDS.WHOLE_WORDS if scan.whole_words else _WORDS.INSIDE_WORDS,
        ]
    )
    names = short_names(scan.files_scanned)
    where = (
        names[scan.files_scanned[0]]
        if files == 1
        else _WORDS.SOME_FILES.format(found=len(counts), files=files)
    )
    lines = [_WORDS.FOUND.format(
        mentions=counted(total, _WORDS.MENTIONS), terms=quoted, where=where,
        rules=rules)]
    for note in filter(None, (scope_note, other_spellings_note(scan))):
        lines += ["", note]
    if len(scan.terms) > 1:
        lines += [
            "",
            *(
                f"- {either([term])}: {count}"
                for term, count in scan.term_counts().items()
            ),
        ]

    if counts:
        lines += ["", _WORDS.PER_FILE, ""]
        lines += [
            f"- {names[path]}: {count}"
            for path, count in sorted(
                counts.items(), key=lambda item: (-item[1], str(item[0]))
            )
        ]
    # A limit of zero keeps only the counts (the list is in a file).
    if counts and limit > 0:
        listed = scan.mentions[:limit]
        lines += ["", _WORDS.WHERE, ""]
        for number, mention in enumerate(listed, start=1):
            snippet = mention_snippet(mention)
            lines.append(
                f"{number}. {mention_location(mention, names[mention.path])}: "
                f"{snippet} [{number}]"
            )
        if len(listed) < total:
            lines += [
                "",
                _WORDS.LISTED.format(listed=len(listed), total=total),
            ]

    coverage = (
        _WORDS.SCANNED_ONE.format(name=names[scan.files_scanned[0]])
        if files == 1
        else _WORDS.SCANNED_ALL.format(files=files)
    )
    if unsearchable:
        examples = ", ".join(
            path.name for path in unsearchable[:_config.UNSEARCHABLE_EXAMPLES]
        )
        more = len(unsearchable) - _config.UNSEARCHABLE_EXAMPLES
        if more > 0:
            examples = _WORDS.AND_MORE.format(names=examples, number=more)
        text = counted(
            len(unsearchable), _WORDS.NOT_SCANNED, names=examples
        )
        coverage += f" {text}"

    lines += ["", coverage]
    return "\n".join(lines)
