"""Show the exact source text behind an earlier answer, and explain it.

"Show me that sentence" or "what is that passage talking about?" asks
about the text an earlier answer cited, not about the documents again.
This tool takes the evidence of the turn the question points back to and
picks the passages and the sentence the question means, by the words they
share with the question and the earlier answer. Words that every candidate
contains count for little, so rare shared words decide. Each sentence is
shown word for word, with the sentences before and after it taken from the
neighbouring passages in the index. The model then explains what the shown
text is talking about, from that text only. Nothing is searched again.

A cited passage is found in the index by its file and first line, or by
its text. When the index no longer holds it, the cited text is shown on
its own. When no sentence shares a word with the question or the earlier
answer, the whole passage is shown without a marked sentence.

Key Features
------------

- **No new search**

    The passages come from the earlier turn's evidence.

- **The sentence in context**

    The cited sentence is marked and shown with ``context_sentences``
    sentences on each side, across passage boundaries.

- **Explanation from the shown text**

    The model explains only the text it is shown and cites it.

Module Structure
----------------

- ``SourceSettings``

    Settings of ``show_source`` in a project type.

- ``parse_settings``

    Validate ``show_source`` settings from a project type.

- ``explain_prompt``

    Prompts that explain the shown source text.

- ``run``

    Show the cited sentences with their surroundings and explain them.

- ``newest_listed``

    Return the earlier turn whose evidence a follow-up is about.

Private helpers score words, pick the passages, and cut the window of
sentences; they are not part of the public API.

Examples
--------
This is an illustrative integration call, not a standalone doctest.
KíLín supplies the required tool context and conversation state.

``context`` is the ``ToolContext`` that KíLín passes to a tool, and
``earlier`` holds the turns the follow-up points back to:

>>> from kilin.tools import ToolRequest
>>> from kilin.tools.show_source import SourceSettings, run
>>> question = "show me that sentence"
>>> request = ToolRequest(question, question, earlier=earlier)
>>> result = run(SourceSettings(), request, context)

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Final

from kilin.tools import partial_result
from kilin._model_completion import IncompleteModelResponse
from kilin._evidence_provenance import (
    _chunk_evidence, _format_location, _has_structural_location,
    _html_as_code, _page_number, _source_location,
)
from kilin.chunking import Chunk
from kilin.sources._extraction import PdfPageExtraction
from kilin.source_views import SourcePolicy, SourceScope
from . import _configuration as _config
from kilin.tools._shared.earlier_turns import newest_listed
from kilin.tools import (
    EarlierTurn,
    ToolContext,
    ToolRequest,
    ToolResult,
    check_int,
    reject_unknown,
    require_source_services,
)
from kilin.tools._shared.sentences import Sentence, split_sentences

__all__ = [
    "SourceSettings",
    "explain_prompt",
    "newest_listed",
    "parse_settings",
    "run",
]

# A word: three or more letters or digits. Shorter words, such as "of" or
# "is", say little about which sentence is meant.
_WORD: Final[re.Pattern[str]] = re.compile(r"[^\W_]{3,}")


@dataclass(frozen=True, slots=True)
class SourceSettings:
    """Settings of ``show_source`` in a project type.

    Attributes
    ----------
    context_sentences: int
        Sentences shown before and after the cited sentence (0-10).
    max_passages: int
        Most cited passages shown (1-10).

    """

    context_sentences: int = _config.DEFAULT_CONTEXT_SENTENCES
    max_passages: int = _config.DEFAULT_MAX_PASSAGES


def parse_settings(data: dict, where: str) -> SourceSettings:
    """Validate ``show_source`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    SourceSettings
        Validated settings.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range.

    """

    reject_unknown(
        where, data, ("context_sentences", "max_passages")
    )

    defaults = SourceSettings()
    return SourceSettings(
        context_sentences=check_int(
            where,
            data,
            "context_sentences",
            defaults.context_sentences,
            0,
            10,
        ),
        max_passages=check_int(
            where, data, "max_passages", defaults.max_passages, 1, 10
        ),
    )


def explain_prompt(
    question: str, windows: Sequence[tuple[int, str, str]], wishes: str = "",
) -> tuple[str, str]:
    """Return the prompts that explain the shown source text.

    Parameters
    ----------
    question: str
        The follow-up, such as "what is that sentence talking about?".
    windows: Sequence[tuple[int, str, str]]
        Per passage: its citation number, its file name, and its text with
        the cited sentence between ``>>`` and ``<<``.
    wishes: str, optional
        The user's wishes about the answers, placed after the question.
        Defaults to ``""``.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt.

    """

    system = (
        "You explain source text for KíLín. Use only the text shown, cite "
        "it like [1], and say plainly when the text does not make "
        "something clear. Citation numbers are not PDF page or notebook "
        "cell numbers; use only explicit source coordinates."
    )
    shown = "\n\n".join(
        f"[{number}] {name}:\n{text}" for number, name, text in windows
    )
    user = f"""Source text (the cited sentence is between >> and <<):

{shown}

Explain what the cited sentence is talking about, using the sentences
around it. Keep it short unless the question asks for a length or format;
then follow it exactly.

Question: {question}"""
    return system, "\n\n".join(filter(None, (user, wishes)))


def run(
    settings: SourceSettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """Show the cited sentences with their surroundings and explain them.

    Parameters
    ----------
    settings: SourceSettings
        The intent's settings.
    request: ToolRequest
        The follow-up, with the earlier turns it points back to.
    context: ToolContext
        KíLín's services.

    Returns
    -------
    ToolResult
        The source text word for word with an explanation, the shown text
        as evidence, and a summary.

    """

    summary: dict[str, object] = {"name": "show_source"}
    turn = newest_listed(request.earlier)
    if turn is None:
        context.done("No earlier sources", evidence_count=0)
        return ToolResult(
            "I couldn't find an earlier answer with sources to show. Ask "
            "the question first, then ask to see its source.",
            (),
            summary,
        )

    # The words of the question and of the earlier answer point at the
    # passages and the sentence meant.
    clue = _words(f"{request.question} {turn.answer}")
    items = _pick(turn, clue, settings.max_passages)
    context.progress(
        f"Showing {len(items)} cited "
        f"{'passage' if len(items) == 1 else 'passages'} from turn "
        f"{turn.number}"
    )
    physical = require_source_services(
        context, SourcePolicy(purpose="lookup")
    )
    selected = {path.as_posix() for path in physical.view.targets}
    operands = tuple(dict.fromkeys(
        turn.paths[index] for index in items
        if turn.paths[index].as_posix() in selected
    ))
    services = require_source_services(
        context, SourcePolicy(purpose="lookup"),
        SourceScope("restricted", operands),
    )
    windows: list[tuple[int, str, str]] = []
    lines: list[str] = []
    evidence: list[dict[str, object]] = []
    focus_windows: list[str] = []
    historical: list[int] = []
    for index in items:
        path = turn.paths[index]
        page = turn.pages[index] if turn.pages else None
        cell = turn.cells[index] if turn.cells else None
        kind = turn.kinds[index] if turn.kinds else None
        section = turn.sections[index] if turn.sections else None
        symbol = turn.symbols[index] if turn.symbols else None
        extraction = (turn.pdf_extractions[index]
                      if turn.pdf_extractions else None)
        first = turn.lines[index] if turn.lines else 0
        sentences, focus, matched = _window(
            services.chunks, path, first, turn.texts[index], clue,
            settings.context_sentences, page=page, cell=cell,
            kind=kind, section=section, pdf_extraction=extraction,
        )
        numbers = []
        chunks = {
            chunk.identifier: chunk for sentence in sentences
            for chunk in (sentence.chunk, *sentence.continuation_chunks)
        }
        if matched and any(
            _has_structural_location(chunk) or chunk.symbol
            for chunk in chunks.values()
        ):
            # A context window can span sections, symbols or pages. Cite
            # the original contributors instead of giving the whole window
            # an arbitrary section or symbol.
            places = []
            for chunk in chunks.values():
                number = len(evidence) + 1
                numbers.append(number)
                evidence.append(_chunk_evidence(chunk, number))
                windows.append(
                    (number, _source_location(chunk), chunk.text)
                )
                places.append(_source_location(chunk, name=path.name))
            label = "; ".join(dict.fromkeys(places))
            cites = ", ".join(map(str, numbers))
            focus_windows.append(
                f"[{cites}] " + _join(sentences, focus, ">>", "<<")
            )
        else:
            number = len(evidence) + 1
            numbers.append(number)
            if not matched:
                # Preserve the original saved excerpt and coordinates.
                text = turn.texts[index]
                first = max(1, first)
                last = (turn.end_lines[index] if turn.end_lines else
                        first + max(0, len(text.splitlines()) - 1))
            else:
                first = sentences[0].line if sentences else max(1, first)
                last = sentences[-1].line if sentences else first
                text = " ".join(sentence.text for sentence in sentences)
                # A plain-text window has file lines; keep a unit kind only
                # if all contributing chunks have the same kind.
                kinds = {chunk.kind for chunk in chunks.values()}
                kind = next(iter(kinds)) if len(kinds) == 1 else None
                section = None
                symbol = None
            label = _format_location(
                path, first, last, name=path.name, page=page, cell=cell,
                kind=kind, section=section, symbol=symbol,
                pdf_extraction=extraction,
            )
            prompt_label = label
            evidence.append({
                "citation": number, "path": path,
                "start_line": first, "end_line": last, "symbol": symbol,
                "text": text, "cell": cell,
                **({"page": page} if page is not None else {}),
                **({"kind": kind} if kind is not None else {}),
                **({"section": section} if section is not None else {}),
                **({"pdf_extraction": extraction}
                   if extraction is not None else {}),
            })
            if not matched:
                historical.append(number)
                prompt_label += " (saved earlier evidence)"
                label += "; saved earlier evidence, not verified current text"
            windows.append(
                (number, prompt_label, _join(sentences, focus, ">>", "<<"))
            )
        cites = ", ".join(map(str, numbers))
        lines.append(f"**{label}** [{cites}]")
        lines.append("> " + _join(sentences, focus, "**", "**"))
        lines.append("")

    services.validate()
    context.done(
        f"Read {len(items)} cited "
        f"{'passage' if len(items) == 1 else 'passages'}",
        evidence_count=len(evidence),
    )
    system, prompt = explain_prompt(
        request.question, windows, request.wishes)
    if focus_windows:
        prompt += (
            "\n\nSelected sentence windows (focus between >> and <<):\n"
            + "\n".join(focus_windows)
            + "\nUse their original numbered source passages as citations."
        )
    failures: list[dict[str, object]] = []
    try:
        explanation = context.ask_model(
            context.instruct(system), prompt, None
        )
    except IncompleteModelResponse as error:
        explanation = ""
        failures.append({"item": "Source explanation", **error.to_dict()})

    services.validate()
    summary.update({"turn": turn.number, "passages": len(items),
                    "historical_passages": historical})
    answer = "\n".join(lines) + explanation.strip()
    return partial_result(
        ToolResult(answer, tuple(evidence), summary), failures,
        completed=bool(evidence),
    )




def _words(text: str) -> set[str]:
    """Return the words of a text, lower-case, without a final "s".

    Dropping the "s" lets "epoch" match "epochs"; three-letter words keep it.

    Parameters
    ----------
    text: str
        Text to analyze or transform.

    Returns
    -------
    set[str]
        the words of a text, lower-case, without a final "s".

    """

    return {
        word[:-1] if word.endswith("s") and len(word) > 3 else word
        for word in (match.casefold() for match in _WORD.findall(text))
    }


def _score(texts: Sequence[str], clue: set[str]) -> list[float]:
    """Score texts by the clue words they contain, rare words weighing most.

    A word in every text says little about which one is meant, so each
    word counts ``log((len(texts) + 1) / k)``, where ``k`` is the number of
    texts that contain it.

    Parameters
    ----------
    texts: Sequence[str]
        Text passages or fields to inspect.
    clue: set[str]
        Words used to locate the requested passage.

    Returns
    -------
    list[float]
        Relevance scores corresponding to the input texts.

    """

    words = [_words(text) & clue for text in texts]
    spread = Counter(word for found in words for word in found)
    return [
        sum(math.log((len(texts) + 1) / spread[word]) for word in found)
        for found in words
    ]


def _pick(turn: EarlierTurn, clue: set[str], limit: int) -> list[int]:
    """Return the evidence items the follow-up means, in their order.

    All items are kept when there are at most ``limit``; otherwise the
    ``limit`` best-scored ones, ties going to the earlier item.

    Parameters
    ----------
    turn: EarlierTurn
        Conversation turn to inspect.
    clue: set[str]
        Words used to locate the requested passage.
    limit: int
        Maximum number of items or characters to include.

    Returns
    -------
    list[int]
        the evidence items the follow-up means, in their order.

    """

    if len(turn.texts) <= limit:
        return list(range(len(turn.texts)))

    scores = _score(turn.texts, clue)
    best = sorted(
        range(len(scores)), key=lambda index: (-scores[index], index)
    )
    return sorted(best[:limit])


def _window(
    chunks: Sequence[Chunk],
    path: Path,
    line: int,
    text: str,
    clue: set[str],
    around: int,
    *,
    page: int | None = None,
    cell: int | None = None,
    kind: str | None = None,
    section: str | None = None,
    pdf_extraction: PdfPageExtraction | None = None,
) -> tuple[list[Sentence], int | None, bool]:
    """Return sentences, focus and whether current text matched.

    Match the saved text and its physical coordinate before using current
    neighbours. If it cannot be matched, show only the saved evidence.
    The focus is the cited sentence that best matches the clue; None
    when no sentence matches, and then the saved passage is shown.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        Indexed source chunks available for selection.
    path: Path
        Path to the target file or directory.
    line: int
        Source line around which to locate a passage.
    text: str
        Text to analyze or transform.
    clue: set[str]
        Words used to locate the requested passage.
    around: int
        Number of neighboring sentences to include.
    page: int | None, optional
        Saved physical PDF page, when known.
    cell: int | None, optional
        Saved notebook cell, when known.
    kind: str | None, optional
        Original source-unit kind used to disambiguate the match.
        Historical HTML without a known reading mode stays saved-only.
        Defaults to None.
    section: str | None, optional
        Original section used to disambiguate the match. Defaults to None.
    pdf_extraction: PdfPageExtraction | None, optional
        Saved page extraction metadata. Defaults to None.

    Returns
    -------
    tuple[list[Sentence], int | None, bool]
        Sentences, focus and whether the saved evidence matched the index.

    """

    paper = [chunk for chunk in chunks
             if chunk.path.as_posix() == path.as_posix()]
    normalized = " ".join(text.split())
    matches = [
        index for index, chunk in enumerate(paper)
        if (not line or chunk.start_line <= line <= chunk.end_line)
        and (page is None or _page_number(chunk) == page)
        and (cell is None or chunk.cell == cell)
        and (kind is None or chunk.kind == kind)
        and (section is None or chunk.section == section)
        and chunk.pdf_extraction == pdf_extraction
        and not (path.suffix.lower() == ".html"
                 and _html_as_code(kind) is None)
        and normalized and normalized in " ".join(chunk.text.split())
    ]
    found = matches[0] if len(matches) == 1 else None
    if found is None:
        # No longer indexed as it was: show the cited text on its own.
        alone = Chunk(
            identifier="cited",
            path=path,
            text=text,
            start_line=line,
            end_line=line,
            kind="text",
            symbol=None,
            section=None,
        )
        sentences = split_sentences([alone], min_words=_config.MIN_WORDS) or [
            Sentence(path, line, " ".join(text.split()), alone)
        ]
        return sentences, None, False

    # The passages before and after give the surrounding sentences.
    nearby = paper[max(0, found - 1) : found + 2]
    if cell is not None:
        nearby = [chunk for chunk in nearby if chunk.cell == cell]
    sentences = split_sentences(nearby, min_words=_config.MIN_WORDS)
    cited = normalized.casefold()
    inside = [
        index
        for index, sentence in enumerate(sentences)
        if sentence.chunk.identifier == paper[found].identifier
        and " ".join(sentence.text.split()).casefold() in cited
    ]
    if not inside:
        # The saved quotation may be shorter than a whole sentence.
        # Do not substitute unrelated current sentences for it.
        return _window((), path, line, text, clue, around)

    scores = _score([sentences[index].text for index in inside], clue)
    if max(scores) <= 0:
        return [sentences[index] for index in inside], None, True

    focus = inside[scores.index(max(scores))]
    start = max(0, focus - around)
    return sentences[start : focus + around + 1], focus - start, True


def _join(
    sentences: Sequence[Sentence], focus: int | None, before: str, after: str
) -> str:
    """Join sentences, marking the focus sentence with the given marks.

    Parameters
    ----------
    sentences: Sequence[Sentence]
        Sentences to arrange or render.
    focus: int | None
        Index of the sentence to emphasize, if any.
    before: str
        Prefix used to mark the selected sentence.
    after: str
        Suffix used to mark the selected sentence.

    Returns
    -------
    str
        Joined sentence text with the selected sentence delimited.

    """

    return " ".join(
        f"{before}{sentence.text}{after}" if index == focus else sentence.text
        for index, sentence in enumerate(sentences)
    )
