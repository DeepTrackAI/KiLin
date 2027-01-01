"""Reassemble and scan exact source mentions for multiple tools.

A search returns the passages most related to a question; a scan finds every
occurrence of a term. Overlapping chunks are put together again first, so
that each occurrence counts once and has its own line. The router model only
names the terms; finding and counting them needs no model.

Key Features
------------

- **Every occurrence, once**

    The text of a page, cell or file is scanned as a whole, also across
    line breaks.

- **Exact places**

    A mention keeps its line, its context, and the page, cell or symbol
    that the source gives.

- **Excerpts as in the file**

    An answer shows a line of code as code. In a text, the words around the
    term are not cut inside of code or bold type.

Module Structure
----------------

- ``ScanOptions``

    The settings that a scan needs.

- ``collect_mentions`` and ``MentionCollection``

    Find the terms and the documents of a question, and scan them.

- ``scan_mentions``, ``MentionScan`` and ``Mention``

    Scan chunks for given terms.

- ``mention_evidence``, ``mention_location`` and ``mention_snippet``

    Show mentions as evidence, as a place, and as one line of text.

- ``other_spellings_note``

    Name the other spellings of the terms that a scan has found.

Examples
--------
>>> from kilin.tools._shared.mentions import MentionScan
>>> callable(MentionScan)
True

"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Final, Protocol

from kilin._citation_text import CODE_IN_LINE, round_brackets
from kilin._document_resolution import DocumentResolutionError
from kilin._evidence_provenance import _format_location, _page_from_section
from kilin.chunking import Chunk
from kilin.languages import MESSAGES
from kilin.sources._extraction import PdfPageExtraction
from kilin.tools._contract import (
    ToolContext, ToolRequest, ToolResult, ToolSourceServices,
)
from kilin.tools._shared.code_text import code_in_line, is_code
from kilin.tools._shared.latex_text import LATEX_SUFFIXES, printed_marks
from kilin.tools._shared.planning import number_of
from kilin.tools._shared.search_sources import (
    resolved_search_sources, unindexed_sources,
)
from kilin.tools._shared.terms import (
    CATEGORIES_REPLY_TOKENS,
    TERMS_REPLY_TOKENS,
    document_phrase,
    either,
    other_spelling,
    quoted_terms,
    term_pattern,
    terms_prompt,
    validated_document,
    validated_terms,
)

__all__ = [
    "Mention",
    "MentionScan",
    "MentionCollection",
    "ScanOptions",
    "collect_mentions",
    "scan_mentions",
    "mention_evidence",
    "mention_location",
    "mention_snippet",
    "other_spellings_note",
]

_NAMES: Final = MESSAGES.document_names
_TEXTS: Final = MESSAGES.incomplete_answers
# A block of code in a text, with its fences. Without an end, it may be none.
_BLOCK: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*(`{3,})[^`\n]*\n.*?^[ \t]*\1`*[ \t]*$", re.M | re.S)
_FENCE: Final[re.Pattern[str]] = re.compile(r"^[ \t]*`{3,}[^`\n]*$", re.M)
# What is not cut in an excerpt of a text: code, and bold type.
_WHOLE: Final[re.Pattern[str]] = re.compile(
    rf"{CODE_IN_LINE.pattern}|\*\*[^*\n]+\*\*")
# Stand around the term until its marks are written. Unicode keeps these two
# out of texts.
_BEGIN: Final[str] = "\ufdd0"
_END: Final[str] = "\ufdd1"
# A cut that saves no more signs than this is not made.
_FEW: Final[int] = 3


class ScanOptions(Protocol):
    """Minimal options required by the shared mention collector.

    Attributes
    ----------
    case_sensitive: bool
        Use case-sensitive matches.
    whole_words: bool
        Require whole words.
    context_lines: int
        Number of surrounding source lines.

    """

    case_sensitive: bool
    whole_words: bool
    context_lines: int


@dataclass(frozen=True, slots=True)
class Mention:
    """One occurrence of a term.

    Attributes
    ----------
    term: str
        The searched term the occurrence matched.
    text: str
        The occurrence as written in the source.
    path: pathlib.Path
        Source file.
    section: str | None
        Section of the unit, such as ``"Page 3"`` for a PDF page.
    cell: int | None
        Notebook cell, when the source is a notebook.
    symbol: str | None
        Code symbol around the occurrence, when known.
    line: int
        First line of the occurrence, in the unit's numbering.
    end_line: int
        Last line of the occurrence (later than ``line`` when a phrase
        continues on the next line).
    context_start: int
        First line of the surrounding context.
    context: str
        Exact source lines from ``context_start`` through the context
        after ``end_line``, joined with newlines.
    offset: int
        Where the occurrence starts within ``context``.
    kind: str | None, optional
        Original source-unit kind at the occurrence's first line. Defaults
        to None for independently constructed mentions.
    pdf_extraction: PdfPageExtraction | None, optional
        Recorded PDF page extraction metadata. Defaults to None.
    code: bool, optional
        Whether the occurrence stands in code, also in a block of code of a
        text. Defaults to ``False``.

    """

    term: str
    text: str
    path: Path
    section: str | None
    cell: int | None
    symbol: str | None
    line: int
    end_line: int
    context_start: int
    context: str
    offset: int
    kind: str | None = None
    pdf_extraction: PdfPageExtraction | None = None
    code: bool = False

    @property
    def context_end(self) -> int:
        """Last line of the surrounding context.

        Returns
        -------
        int
            Last line number covered by the stored context text.

        """

        return self.context_start + self.context.count("\n")

    def evidence(self, citation: int) -> dict[str, object]:
        """Return the evidence fields that cite this mention.

        Parameters
        ----------
        citation: int
            The number the answer cites the mention with, from one.

        Returns
        -------
        dict[str, object]
            ``citation``, ``path``, ``start_line``, ``end_line``,
            ``symbol``, ``text`` (the exact context lines, so a preview can
            locate them), ``cell``, and known page, kind and section.

        """

        fields: dict[str, object] = {
            "citation": citation,
            "path": self.path,
            "start_line": self.context_start,
            "end_line": self.context_end,
            "symbol": self.symbol,
            "text": self.context,
            "cell": self.cell,
        }
        page = _page_from_section(self.path, self.section)
        if page is not None:
            fields["page"] = page
        if self.kind is not None:
            fields["kind"] = self.kind
        if self.section is not None:
            fields["section"] = self.section
        if self.pdf_extraction is not None:
            fields["pdf_extraction"] = self.pdf_extraction
        return fields


@dataclass(frozen=True, slots=True)
class MentionScan:
    """All mentions found, and what was scanned.

    Attributes
    ----------
    terms: tuple[str, ...]
        Searched terms.
    mentions: tuple[Mention, ...]
        Every occurrence, in index order (file, then position).
    files_scanned: tuple[pathlib.Path, ...]
        Files whose indexed text was scanned.
    case_sensitive: bool
        Whether letter case had to match.
    whole_words: bool
        Whether matches had to be whole words.
    other_spellings: tuple[tuple[str, int], ...], optional
        The terms with other spaces, hyphens or underscores, or with other
        capitals if these count, as the files have them, and how often. They
        are no mentions. Defaults to an empty tuple.

    """

    terms: tuple[str, ...]
    mentions: tuple[Mention, ...]
    files_scanned: tuple[Path, ...]
    case_sensitive: bool
    whole_words: bool
    other_spellings: tuple[tuple[str, int], ...] = ()

    def counts(self) -> dict[Path, int]:
        """Count the mentions of each file.

        Returns
        -------
        dict[Path, int]
            Number per file, in index order, for files with a mention.

        """

        totals: dict[Path, int] = {}
        for mention in self.mentions:
            totals[mention.path] = totals.get(mention.path, 0) + 1

        return totals

    def term_counts(self) -> dict[str, int]:
        """Count the mentions of each term.

        Returns
        -------
        dict[str, int]
            Number per term, in the order of ``terms``; zero without any.

        """

        totals = {term: 0 for term in self.terms}
        for mention in self.mentions:
            totals[mention.term] += 1

        return totals


@dataclass(frozen=True, slots=True)
class MentionCollection:
    """Every mention a question asks about, and how they were found.

    Attributes
    ----------
    scan: MentionScan
        Every mention in scope.
    scope_note: str | None
        How the scanned files were chosen, when not all were scanned.
    unsearchable: tuple[pathlib.Path, ...]
        Selected files in scope without indexed text.
    summary: dict[str, object]
        Terms, scope, and counts, saved with the turn.
    reply: str
        The router model's extraction reply (it may also carry
        categories).
    services: ToolSourceServices
        Bound source view for validation before publishing results.

    """

    scan: MentionScan
    scope_note: str | None
    unsearchable: tuple[Path, ...]
    summary: dict[str, object]
    reply: str
    services: ToolSourceServices


def collect_mentions(
    settings: ScanOptions,
    request: ToolRequest,
    context: ToolContext,
    *,
    tool: str,
    categories: bool = False,
) -> MentionCollection | ToolResult:
    """Find the terms and scope in the question, then every mention.

    Parameters
    ----------
    settings: ScanOptions
        Matching settings (``batch_classify`` settings work too).
    request: ToolRequest
        The question and the user's words.
    context: ToolContext
        KíLín's services.
    tool: str
        Name of the calling tool, for summaries and progress.
    categories: bool, optional
        Also ask the router model for categories. Defaults to ``False``.

    Returns
    -------
    MentionCollection | ToolResult
        The mentions, or a result that explains why nothing could be
        scanned (no exact term found).

    Notes
    -----
    The documents that the question names are resolved first; without any,
    or if it needs others too, every file is scanned, the named ones first.
    A question about a document that cannot be identified gets an answer
    saying so, not a scan of all files.

    A router-model call names the terms, and a second one looks in the
    earlier questions when the question itself has none. Quoted terms take
    precedence, and a term counts only when it occurs in the user's words.
    A term that is the name of a chosen file is left out when others
    remain.

    """

    trace = context.trace
    # Resolve source operands before asking any model for search terms.
    # A filename directly following "mentions of" is the literal target;
    # a separately named file following "in" is still a source operand.
    scope_question = re.sub(
        rf"({_NAMES.MENTIONS_OF})"
        r'(?:"[^"]+"|“[^”]+”|`[^`]+`|[\w./-]+\.[\w.-]+)',
        r"\1literal search term", request.question, flags=re.I,
    )
    try:
        sources, resolution = resolved_search_sources(
            replace(request, question=scope_question), context,
        )
    except DocumentResolutionError as error:
        context.done("Unresolved document", evidence_count=0)
        return ToolResult(error.decision.message(), (), {
            "name": tool, "source_resolution": error.decision.record(),
        })
    if not sources.view.targets:
        sources.validate()
        context.done("No eligible sources", evidence_count=0)
        return ToolResult(
            _TEXTS.NO_SOURCES_THERE,
            (), {"name": tool, "unsearchable_files": []},
        )
    context.progress("Finding the terms to scan")

    # Terms come from the question itself; earlier questions are used only
    # when it names none ("list every mention of it").
    words = request.question
    reply = _ask_terms(context, words, categories)
    quoted = quoted_terms(request.question)
    terms = quoted or validated_terms(reply, words)
    if not terms and request.text != request.question:
        words = request.text
        reply = _ask_terms(context, words, categories)
        terms = validated_terms(reply, words)

    source = "quoted" if quoted else "router"
    document = validated_document(reply, words) or document_phrase(
        request.question
    )
    extracted: dict[str, object] = {
        "terms": list(terms),
        "from": source,
        "document": document,
    }
    if trace.include_content:
        extracted["raw"] = reply
    trace.emit(
        "tool.terms.extracted",
        component="tool",
        data=extracted,
        turn_id=context.trace_turn_id,
    )
    summary: dict[str, object] = {
        "name": tool,
        "terms": list(terms),
        "terms_from": source,
    }
    if not terms:
        context.done("Nothing to scan for", evidence_count=0)
        return ToolResult(
            _TEXTS.NO_WORDS,
            (),
            summary,
        )

    indexed = list(dict.fromkeys(chunk.path for chunk in sources.chunks))
    scope = (list(resolution.paths)
             if resolution.status == "restricted" else [])
    file_terms = [term for term in terms
                  if any(_names_file(term, path) for path in scope)]
    if file_terms and len(file_terms) < len(terms):
        terms = tuple(term for term in terms if term not in file_terms)
        summary["terms"] = list(terms)
        summary["terms_as_scope"] = file_terms
    scope_note = None
    if scope:
        scope_note = (
            _TEXTS.SCANNED_ONLY.format(
                names=", ".join(path.name for path in scope),
                reason=resolution.reason)
        )
    if not sources.chunks:
        sources.validate()
        summary["unsearchable_files"] = [
            path.as_posix() for path in unindexed_sources(sources)
        ]
        context.done("No searchable text", evidence_count=0)
        return ToolResult(
            _TEXTS.NO_TEXT_THERE,
            (), summary,
        )
    listed = " or ".join(f"“{term}”" for term in terms)
    context.progress(
        f"Scanning {scope[0].name} for {listed}"
        if len(scope) == 1
        else f"Scanning {number_of(len(scope) or len(indexed), 'file')} "
        f"for {listed}"
    )
    with trace.span(
        "tool.scan",
        component="tool",
        data={"terms": list(terms), "scope_files": len(scope) or len(indexed)},
        turn_id=context.trace_turn_id,
    ):
        scan = scan_mentions(
            sources.chunks,
            terms,
            case_sensitive=(
                settings.case_sensitive or _as_written(words, terms)),
            whole_words=settings.whole_words,
            context_lines=settings.context_lines,
            paths=scope or None,
        )

    sources.validate()
    unsearchable = unindexed_sources(sources)
    summary.update(
        {
            "total_mentions": len(scan.mentions),
            "mentions_per_term": scan.term_counts(),
            "other_spellings": dict(scan.other_spellings),
            "files_with_mentions": len(scan.counts()),
            "files_scanned": len(scan.files_scanned),
            "scope": [path.as_posix() for path in scope],
            "scope_document": document,
            "unsearchable_files": [path.as_posix() for path in unsearchable],
            "case_sensitive": scan.case_sensitive,
            "whole_words": scan.whole_words,
        }
    )
    return MentionCollection(
        scan, scope_note, unsearchable, summary, reply, sources
    )


def scan_mentions(
    chunks: Sequence[Chunk],
    terms: Sequence[str],
    *,
    case_sensitive: bool = False,
    whole_words: bool = True,
    context_lines: int = 1,
    paths: Sequence[Path] | None = None,
) -> MentionScan:
    """Find every occurrence of the terms in the indexed text.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        All indexed chunks, in index order.
    terms: Sequence[str]
        Terms to find; whitespace inside a term matches any whitespace,
        including line breaks. With other spaces, hyphens or underscores it
        is another spelling, and no occurrence.
    case_sensitive: bool, optional
        Whether letter case must match, so that other capitals are another
        spelling too. Defaults to ``False``.
    whole_words: bool, optional
        Whether a term must not continue into adjacent letters or digits
        (so "MRI" does not match "MRIs"). Defaults to ``True``.
    context_lines: int, optional
        Lines of context kept before and after each occurrence. Defaults
        to ``1``.
    paths: Sequence[pathlib.Path] | None, optional
        Restrict the scan to these files; None scans every file. Defaults
        to ``None``.

    Returns
    -------
    MentionScan
        Every occurrence, in index order. Overlapping matches of different
        terms are all kept; one term's matches never overlap each other.

    Raises
    ------
    ValueError
        If no term is given or ``context_lines`` is negative.

    """

    terms = tuple(
        dict.fromkeys(" ".join(term.split()) for term in terms if term)
    )
    if not terms:
        raise ValueError("At least one term is needed.")

    if context_lines < 0:
        raise ValueError("context_lines must not be negative.")

    patterns = [term_pattern(term, whole_words) for term in terms]
    allowed = set(paths) if paths is not None else None
    units = _units(
        chunk
        for chunk in chunks
        if allowed is None or chunk.path in allowed
    )
    mentions: list[Mention] = []
    files: dict[Path, None] = {}
    spellings: Counter[str] = Counter()
    for unit in units:
        files[unit.path] = None
        # Sorted by position, then by term order, within the unit.
        found: list[tuple[int, int, Mention]] = []
        # By position: one term can be another spelling of the next one.
        others: dict[int, str] = {}
        for order, (term, pattern) in enumerate(zip(terms, patterns)):
            for match in pattern.finditer(unit.text):
                other = other_spelling(term, match, case_sensitive)
                if other is not None:
                    others[match.start()] = other
                    continue
                found.append(
                    (
                        match.start(),
                        order,
                        unit.mention(term, match, context_lines),
                    )
                )
        mentions.extend(item for *_, item in sorted(found, key=_position))
        places = {start for start, *_ in found}
        spellings.update(
            other for start, other in others.items() if start not in places)

    return MentionScan(
        terms=terms,
        mentions=tuple(mentions),
        files_scanned=tuple(files),
        case_sensitive=case_sensitive,
        whole_words=whole_words,
        other_spellings=tuple(spellings.most_common()),
    )


def other_spellings_note(scan: MentionScan) -> str:
    """Name the other spellings of the terms, with how often they occur.

    Parameters
    ----------
    scan: MentionScan
        Scan result.

    Returns
    -------
    str
        One sentence for an answer. Empty if the files have none.

    """

    spellings = ", ".join(
        f"{either([spelling])} ({number})"
        for spelling, number in scan.other_spellings)
    return _TEXTS.OTHER_SPELLINGS.format(
        spellings=spellings) if spellings else ""


def mention_evidence(
    scan: MentionScan, limit: int
) -> tuple[dict[str, object], ...]:
    """Return evidence fields for the first ``limit`` mentions.

    Parameters
    ----------
    scan: MentionScan
        Scan result.
    limit: int
        How many mentions to list.

    Returns
    -------
    tuple[dict[str, object], ...]
        ``citation``, ``path``, ``start_line``, ``end_line``, ``symbol``,
        ``text`` (the exact context lines, so a preview can locate them),
        and ``cell``, numbered from one.

    """

    return tuple(
        mention.evidence(number)
        for number, mention in enumerate(scan.mentions[:limit], start=1)
    )


def mention_location(mention: Mention, name: str) -> str:
    """Describe where a mention is: file, page or cell, lines, symbol.

    Parameters
    ----------
    mention: Mention
        The mention.
    name: str
        How to name its file (see ``short_names``).

    Returns
    -------
    str
        Common location label, with the original occurrence's coordinates.

    """

    return _format_location(
        mention.path, mention.line, mention.end_line, name=name,
        page=_page_from_section(mention.path, mention.section),
        cell=mention.cell, kind=mention.kind, section=mention.section,
        symbol=mention.symbol, pdf_extraction=mention.pdf_extraction,
    )


def mention_snippet(mention: Mention, width: int = 60) -> str:
    """Show an occurrence with what stands on each side of it, in one line.

    Parameters
    ----------
    mention: Mention
        The mention.
    width: int, optional
        Characters kept on each side. Defaults to ``60``.

    Returns
    -------
    str
        Markdown. Of code, only the line of the occurrence, as code. Of a
        text, also the words of the lines around it, with the occurrence in
        bold type.

    """

    return (_line_of_code if mention.code else _words_around)(mention, width)


def _line_of_code(mention: Mention, width: int) -> str:
    """Show the line of code of an occurrence, sign by sign.

    Parameters
    ----------
    mention: Mention
        The mention.
    width: int
        Characters kept on each side of it.

    Returns
    -------
    str
        The line as code, without its indentation. What is cut off is an
        ellipsis outside of the code.

    """

    start, stop = _own_lines(mention)
    line = mention.context[start:stop]
    start += len(line) - len(line.lstrip())
    stop -= len(line) - len(line.rstrip())
    low = mention.offset - width
    high = mention.offset + len(mention.text) + width
    low = low if low - start > _FEW else start
    high = high if stop - high > _FEW else stop
    # A term of several words can go on in the next line.
    code = re.sub(r"\s*\n\s*", " ", mention.context[low:high]).strip()
    return (("…" if low > start else "") + code_in_line(code)
            + ("…" if high < stop else ""))


def _words_around(mention: Mention, width: int) -> str:
    """Show an occurrence in a text with the words around it.

    Parameters
    ----------
    mention: Mention
        The mention.
    width: int
        Characters kept on each side of it.

    Returns
    -------
    str
        The words in one line, not beyond a block of code. Code and bold type
        are shown whole, or not at all if they are long and do not have the
        occurrence. This is in bold type, with the code it stands in.

    """

    start, stop = _own_lines(mention)
    context, end = mention.context, mention.offset + len(mention.text)
    text = " ".join("".join((
        _FENCE.split(context[:start])[-1], context[start:mention.offset],
        _BEGIN, mention.text, _END,
        context[end:stop], _FENCE.split(context[stop:])[0],
    )).split())
    if mention.path.suffix.lower() in LATEX_SUFFIXES:
        text = printed_marks(text)
    text = round_brackets(text)

    begin, end, marks = text.index(_BEGIN), text.index(_END) + 1, "**"
    low = len(text[:begin].rstrip()) - width
    high = len(text) - len(text[end:].lstrip()) + width
    for part in _WHOLE.finditer(text):
        first, last = part.span()
        if first < begin < last:
            # Stars cannot stand in bold type, and bold type not in itself.
            marks = "" if "*" in part[0] else marks
            begin, end = (first, last) if marks else (begin, end)
            low, high = min(low, first), max(high, last)
        elif first < low < last:
            low = first if last - first <= width else last
        elif first < high < last:
            high = last if last - first <= width else first
    low = max(low, 0)
    found = text[begin:end].replace(_BEGIN, "").replace(_END, "")
    return (("…" if low else "") + text[low:begin] + marks + found + marks
            + text[end:high] + ("…" if high < len(text) else ""))


def _own_lines(mention: Mention) -> tuple[int, int]:
    """Find the line of an occurrence in its context.

    Parameters
    ----------
    mention: Mention
        The mention.

    Returns
    -------
    tuple[int, int]
        Where its line begins and where it ends. These are several lines if
        the occurrence goes on in the next one.

    """

    start = mention.context.rfind("\n", 0, mention.offset) + 1
    stop = mention.context.find("\n", mention.offset + len(mention.text))
    return start, len(mention.context) if stop < 0 else stop


def _ask_terms(context: ToolContext, text: str, categories: bool) -> str:
    """Ask the router model for terms; a failure becomes the reply text.

    Parameters
    ----------
    context: ToolContext
        KíLín's services (``ask_router``).
    text: str
        The user's words the terms must come from.
    categories: bool
        Also ask for categories (for ``batch_classify``).

    Returns
    -------
    str
        The reply, or ``"failed: ..."`` so that validation finds no terms
        and the answer explains how to quote them instead of failing.

    """

    system, prompt = terms_prompt(text, categories=categories)
    tokens = CATEGORIES_REPLY_TOKENS if categories else TERMS_REPLY_TOKENS
    try:
        return context.ask_router(system, prompt, tokens)
    except Exception as error:  # Explain instead of failing.
        return f"failed: {error}"


def _as_written(text: str, terms: Sequence[str]) -> bool:
    """Return whether the capitals of the terms count for the user.

    Parameters
    ----------
    text: str
        The user's words with the terms.
    terms: Sequence[str]
        The terms.

    Returns
    -------
    bool
        True for "every exact occurrence of Ebb". With "ebb" it is False,
        because a sentence can begin with it, unless the user says that the
        search is case-sensitive.

    """

    capitals = any(term != term.lower() for term in terms)
    return any(asked["always"] or capitals
               for asked in _NAMES.AS_WRITTEN.finditer(text))


def _names_file(term: str, path: Path) -> bool:
    """Whether a term is the name of a file.

    Parameters
    ----------
    term: str
        A term of the question.
    path: Path
        A source file.

    Returns
    -------
    bool
        True for the file's name, with or without its suffix, in any case.

    """

    return term.casefold() in (path.name.casefold(), path.stem.casefold())


@dataclass(frozen=True, slots=True)
class _Unit:
    """One natural unit's lines, reassembled from its chunks.

    Attributes
    ----------
    path: pathlib.Path
        Source file.
    section: str | None
        Section of the unit, such as ``"Page 3"``.
    cell: int | None
        Notebook cell, when the source is a notebook.
    numbers: tuple[int, ...]
        Line numbers, in order.
    lines: tuple[str, ...]
        Line texts, one per number.
    symbols: tuple[str | None, ...]
        Code symbol of each line, from the first chunk that had it.
    kinds: tuple[str, ...]
        Original source-unit kind of each line, from that same chunk.
    starts: tuple[int, ...]
        Where each line starts within ``text``.
    text: str
        The lines joined with newlines; this is what is scanned.
    blocks: tuple[tuple[int, int], ...]
        Where each block of code begins and ends within ``text``, with its
        fences.
    pdf_extraction: PdfPageExtraction | None
        Common extraction metadata for this physical PDF page.

    """

    path: Path
    section: str | None
    cell: int | None
    numbers: tuple[int, ...]
    lines: tuple[str, ...]
    symbols: tuple[str | None, ...]
    kinds: tuple[str, ...]
    starts: tuple[int, ...]
    text: str
    blocks: tuple[tuple[int, int], ...]
    pdf_extraction: PdfPageExtraction | None = None

    def mention(
        self, term: str, match: re.Match[str], context_lines: int
    ) -> Mention:
        """Turn a match in ``text`` into a mention with its line context.

        Parameters
        ----------
        term: str
            The searched term that matched.
        match: re.Match[str]
            The match in ``text``.
        context_lines: int
            Lines of context kept before and after the match.

        Returns
        -------
        Mention
            The mention, with line numbers in the unit's numbering.

        """

        first = bisect_right(self.starts, match.start()) - 1
        last = bisect_right(self.starts, max(match.end() - 1, 0)) - 1
        low = max(0, first - context_lines)
        high = min(len(self.lines), last + context_lines + 1)
        return Mention(
            term=term,
            text=match.group(0),
            path=self.path,
            section=self.section,
            cell=self.cell,
            symbol=self.symbols[first],
            line=self.numbers[first],
            end_line=self.numbers[last],
            context_start=self.numbers[low],
            context="\n".join(self.lines[low:high]),
            offset=match.start() - self.starts[low],
            kind=self.kinds[first],
            pdf_extraction=self.pdf_extraction,
            code=is_code(self.kinds[first]) or any(
                start <= match.start() < end for start, end in self.blocks),
        )


def _units(chunks: Iterable[Chunk]) -> list[_Unit]:
    """Reassemble each unit's numbered lines once from its chunks.

    Parameters
    ----------
    chunks: Iterable[Chunk]
        Chunks in index order; overlapping lines keep the first chunk's
        text and symbol.

    Returns
    -------
    list[_Unit]
        One unit per (file, section, cell), in the order first seen.

    """

    collected: dict[tuple, dict[int, tuple[str, str | None, str]]] = {}
    for chunk in chunks:
        key = (chunk.path, chunk.section, chunk.cell, chunk.pdf_extraction)
        lines = collected.setdefault(key, {})
        for offset, line in enumerate(chunk.text.splitlines()):
            lines.setdefault(chunk.start_line + offset,
                             (line, chunk.symbol, chunk.kind))

    units = []
    for (path, section, cell, extraction), lines in collected.items():
        numbers = tuple(sorted(lines))
        texts = tuple(lines[number][0] for number in numbers)
        starts, offset = [], 0
        for text in texts:
            starts.append(offset)
            offset += len(text) + 1
        text = "\n".join(texts)
        units.append(
            _Unit(
                path=path,
                section=section,
                cell=cell,
                numbers=numbers,
                lines=texts,
                symbols=tuple(lines[number][1] for number in numbers),
                kinds=tuple(lines[number][2] for number in numbers),
                starts=tuple(starts),
                text=text,
                blocks=tuple(
                    block.span() for block in _BLOCK.finditer(text)),
                pdf_extraction=extraction,
            )
        )

    return units


def _position(item: tuple[int, int, Mention]) -> tuple[int, int]:
    """Return the sort key of a found mention.

    Parameters
    ----------
    item: tuple[int, int, Mention]
        Start in the unit, order of the term, and the mention.

    Returns
    -------
    tuple[int, int]
        The first two; mentions themselves have no order.

    """

    return item[0], item[1]
