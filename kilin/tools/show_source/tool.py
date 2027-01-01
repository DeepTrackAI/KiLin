"""Show the exact source text behind an earlier answer, and explain it.

"Show me that sentence" or "what is that passage talking about?" asks
about the text an earlier answer cited, not about the documents again.
This tool takes the passages that the answer cites in the turn the question
points back to, and picks the sentence the question means, by the words it
shares with the question and the earlier answer. If there are more passages
than ``max_passages``, or the answer cites none, these words also pick the
passages. What the question says it is about counts first, as in "the line
on the roof". Words that every candidate contains count for little, so rare
shared words decide. Each sentence is shown word for word, with the sentences
before and after it taken from the neighbouring passages in the index. Only
signs of the file that would change how the quotation looks, such as that of
a heading at its beginning, are written in another way. The model then
explains the shown text, from that text only, unless the user only asks to
see it. Nothing is searched again.

A cited passage is found in the index by its file, its place and its text.
When the index no longer holds it, the cited text is shown on its own, and
the answer says that it was saved earlier. When no sentence shares a word
with the question or the earlier answer, the whole passage is shown without
a marked sentence.

Code has no sentences. A passage of code is shown as a block, line by line,
as it stands in the file, without what is before and after it.

Key Features
------------

- **No new search**

    The passages are those that the earlier answer cites.

- **The sentence in context**

    The cited sentence is marked and shown with ``context_sentences``
    sentences on each side, across passage boundaries.

- **Code as in the file**

    A passage of code is a block with all of its lines.

- **Explanation from the shown text**

    The model explains only the text it is shown and cites it. It is not
    asked if the user only wants to see the text.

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
from collections.abc import Sequence, Set
from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
from typing import Final
import unicodedata

from kilin._citation_text import cited_numbers
from kilin._evidence_provenance import (
    _chunk_evidence, _has_structural_location,
    _html_as_code, _page_number, _source_location,
)
from kilin._model_completion import IncompleteModelResponse
from kilin.chunking import Chunk
from kilin.languages import MESSAGES
from kilin.source_views import SourcePolicy, SourceScope
from kilin.sources._extraction import PdfPageExtraction
from kilin.tools import (
    EarlierTurn,
    ToolContext,
    ToolRequest,
    ToolResult,
    check_int,
    partial_result,
    reject_unknown,
    require_source_services,
)
from kilin.tools._shared.code_text import code_block, is_code
from kilin.tools._shared.earlier_turns import (
    SavedPassage, newest_listed, saved_passage,
)
from kilin.tools._shared.latex_text import LATEX_SUFFIXES, printed_marks
from kilin.tools._shared.planning import number_of
from kilin.tools._shared.sentences import Sentence, split_sentences
from . import _configuration as _config
from .languages import MESSAGES as _WORDS

__all__ = [
    "SourceSettings",
    "explain_prompt",
    "parse_settings",
    "run",
]

# A word: three or more letters or digits. Shorter words, such as "of" or
# "is", say little about which sentence is meant.
_WORD: Final[re.Pattern[str]] = re.compile(r"[^\W_]{3,}")
# Begins another line in a quotation. Without the two spaces, Markdown would
# join the lines.
_QUOTED_LINE: Final[str] = "  \n> "
# Stand for the marks of the focus sentence while the signs of the file are
# written in another way. Unicode keeps these two out of texts.
_BEGIN: Final[str] = "\ufdd0"
_END: Final[str] = "\ufdd1"
# The sign of a heading of the file at the beginning of a quoted line, also in
# front of the marked sentence.
_HEADING: Final[re.Pattern[str]] = re.compile(
    rf"^((?:> )+{_BEGIN}?)#{{1,6}} ", re.M
)
# The line before or after a block of code. More tildes underline a title.
_FENCE: Final[str] = r"(?<![`~])(?:`{3,}|~{3})(?![`~])"
# A block of code of the file, in one line. A word that touches a fence stands
# behind the first one, so the block does not end there.
_BLOCK: Final[re.Pattern[str]] = re.compile(
    rf"({_FENCE})(?! *{_FENCE})((?:(?!\1)[^`\n])+)\1(?![\w`~])"
)
# The language of a block, which touches its first fence.
_LANGUAGE: Final[re.Pattern[str]] = re.compile(r"^[\w+#.-]+ ")
# What is code in one piece: all of a block, or its part in the focus sentence
# and the parts around this one.
_CODE: Final[re.Pattern[str]] = re.compile(
    rf"[^\s{_BEGIN}{_END}](?:[^{_BEGIN}{_END}]*[^\s{_BEGIN}{_END}])?"
)
# A fence without the other one of its block, which is not shown.
_LONE_FENCE: Final[re.Pattern[str]] = re.compile(
    rf" {_FENCE}[\w+#.-]*(?={_END}|$)|{_FENCE}(?:[\w+#.-]+(?= ))? ?"
)
# The numbers with which a file cites, such as "[7]" or "[3, 5-7]". Code and
# formulas come first, because such a number is something else there. So are a
# range from 0, a year, and what belongs to a word, a value, a link or a
# command, as in "x[1]", "f([1])", "x = [1]", "[1](page)" and "[1]{#1}".
_CITED: Final[re.Pattern[str]] = re.compile(
    r"(`+)[^`\n]+\1|\$\$[^$]+\$\$|\\\(.+?\\\)|\\\[.+?\\\]"
    r"|(?<![\\\w$])\$(?![\s$])[^$\n]*[^\s\\$]\$(?![\w$])"
    r"|(?<![\w\])}=])(?<!\w\()(?<!= )(?P<numbers>"
    r"(?:\[[1-9]\d{0,2}(?:\s*[,\u2013-]\s*[1-9]\d{0,2})*\])+)(?![({])"
)
# Text between the marks of the cited sentence in the prompt.
_MARKED: Final[re.Pattern[str]] = re.compile(
    r">>((?:(?!>>|<<).)+)<<", re.S
)
# What does not count when a text is compared with a copy of it: citations and
# all signs that are neither letters nor digits.
_NO_LETTERS: Final[re.Pattern[str]] = re.compile(
    r"\[\d[\d\s,\u2013-]*\]|[\W_]"
)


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
    *, marked: bool = True,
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
    marked: bool, optional
        Whether a sentence is marked in one of the texts. In code, none is.
        Defaults to ``True``.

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
    marks = " (the cited sentence is between >> and <<)" if marked else ""
    user = f"""Source text{marks}:

{shown}

The user already sees this text, so do not repeat it. Explain the cited part in
one to three sentences, in the language of the question. If the question asks
for more than to see the text, answer that first.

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
    about = _about(request.question)
    turn = _meant_turn(request, about)
    if turn is None:
        context.done("No earlier sources", evidence_count=0)
        return ToolResult(
            _WORDS.NO_SOURCES,
            (),
            summary,
        )

    # The words of the question and of the earlier answer point at the
    # passages and the sentence meant.
    clue = _words(f"{request.question} {turn.answer}")
    items = _pick(turn, about, clue, settings.max_passages)
    context.progress(
        f"Showing {number_of(len(items), 'cited passage')} from turn "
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
    quoted: list[tuple[list[Sentence], int | None]] = []
    evidence: list[dict[str, object]] = []
    focus_windows: list[str] = []
    historical: list[int] = []
    for index in items:
        saved = saved_passage(turn, index)
        code = _is_code(services.chunks, saved)
        if code:
            saved, matched = _code_today(services.chunks, saved)
            sentences, focus = [_alone(
                saved.path, saved.start_line, saved.text)], None
        else:
            sentences, focus, matched = _window(
                services.chunks, saved.path, saved.start_line, saved.text,
                clue, settings.context_sentences, about=about,
                page=saved.page, cell=saved.cell, kind=saved.kind,
                section=saved.section, pdf_extraction=saved.pdf_extraction,
            )
        numbers = []
        chunks = {
            chunk.identifier: chunk for sentence in sentences
            for chunk in (sentence.chunk, *sentence.continuation_chunks)
        }
        if matched and not code and any(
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
                places.append(_source_location(chunk, name=saved.path.name))
            label = "; ".join(dict.fromkeys(places))
            cites = ", ".join(map(str, numbers))
            focus_windows.append(
                f"[{cites}] " + _join(sentences, focus, ">>", "<<")
            )
        else:
            number = len(evidence) + 1
            numbers.append(number)
            # A saved excerpt that is no longer indexed keeps its place.
            if matched and not code:
                # A plain-text window has file lines; keep a unit kind only
                # if all contributing chunks have the same kind.
                kinds = {chunk.kind for chunk in chunks.values()}
                saved = replace(
                    saved, start_line=sentences[0].line,
                    end_line=sentences[-1].line,
                    text=" ".join(sentence.text for sentence in sentences),
                    kind=next(iter(kinds)) if len(kinds) == 1 else None,
                    section=None, symbol=None,
                )
            prompt_label = label = saved.location()
            evidence.append(saved.evidence(number))
            if not matched:
                historical.append(number)
                prompt_label += " (saved earlier evidence)"
                label += f"; {_WORDS.SAVED_EARLIER}"
            windows.append(
                (number, prompt_label, _join(sentences, focus, ">>", "<<"))
            )
        cites = ", ".join(map(str, numbers))
        lines.append(f"**{label}** [{cites}]")
        lines.append(
            code_block(saved.text) if code else _quotation(sentences, focus))
        quoted.append((sentences, focus))
        lines.append("")

    services.validate()
    context.done(
        f"Read {number_of(len(items), 'cited passage')}",
        evidence_count=len(evidence),
    )
    explanation = ""
    failures: list[dict[str, object]] = []
    # "Show me that line." asks for nothing but the text.
    if about or _WORDS.ASKS_MORE.search(request.question):
        system, prompt = explain_prompt(
            request.question, windows, request.wishes,
            marked=any(focus is not None for _, focus in quoted))
        if focus_windows:
            prompt += (
                "\n\nSelected sentence windows (focus between >> and <<):\n"
                + "\n".join(focus_windows)
                + "\nUse their original numbered source passages as citations."
            )
        try:
            explanation = context.ask_model(
                context.instruct(system), prompt, None
            )
        except IncompleteModelResponse as error:
            failures.append({"item": _WORDS.EXPLANATION, **error.to_dict()})

    services.validate()
    summary.update({"turn": turn.number, "passages": len(items),
                    "historical_passages": historical})
    # The lines end with an empty one, which sets the explanation apart from
    # the quotation above it.
    labels = [label for _, label, _ in windows]
    answer = "\n".join(
        (*lines, _explanation(explanation, quoted, labels))
    ).rstrip()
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
        Any text.

    Returns
    -------
    set[str]
        The words of three or more letters or digits.

    """

    return {
        word[:-1] if word.endswith("s") and len(word) > 3 else word
        for word in (match.casefold() for match in _WORD.findall(text))
    }


def _about(question: str) -> set[str]:
    """Return the words of a question that tell what it is about.

    Parameters
    ----------
    question: str
        The follow-up, such as "Show me the line on the roof.".

    Returns
    -------
    set[str]
        Its words without those that only ask to see something: "roof". Empty
        for "Show me that line.".

    """

    return _words(question) - _words(" ".join((
        *MESSAGES.common_words.IGNORED_IN_MESSAGES, *_WORDS.ASKING_WORDS)))


def _meant_turn(
    request: ToolRequest, about: set[str],
) -> EarlierTurn | None:
    """Return the turn whose sources a follow-up asks for.

    A follow-up mostly means the last answer: "Show me that line." The router
    can name an older one. It is right if the question says so, or if it is
    about something that only stands there.

    Parameters
    ----------
    request: ToolRequest
        The follow-up, with the earlier turns, the last one first.
    about: set[str]
        Words that tell what it is about.

    Returns
    -------
    EarlierTurn | None
        The turn. None if no earlier turn has sources.

    """

    named = newest_listed(request.earlier)
    last = next((turn for turn in request.earlier if turn.texts), None)
    if (named is None or last is None or named is last
            or _WORDS.NAMES_ANSWER.search(request.question)):
        return named
    here, there = (
        _words(" ".join((turn.question, turn.answer, *_named_texts(turn))))
        for turn in (last, named))
    return named if about & there - here else last


def _named_texts(turn: EarlierTurn) -> list[str]:
    """Return the passages of a turn with the names of their files.

    Parameters
    ----------
    turn: EarlierTurn
        The earlier turn.

    Returns
    -------
    list[str]
        One text for each passage, so that "that line in farm.txt" finds it.
        The suffix is left out, because many files have the same.

    """

    return [f"{path.stem}\n{text}"
            for path, text in zip(turn.paths, turn.texts)]


def _score(texts: Sequence[str], clue: Set[str]) -> list[float]:
    """Score texts by the clue words they contain, rare words weighing most.

    A word in every text says little about which one is meant, so each
    word counts ``log((len(texts) + 1) / k)``, where ``k`` is the number of
    texts that contain it.

    Parameters
    ----------
    texts: Sequence[str]
        The candidates.
    clue: collections.abc.Set[str]
        Words of the question and of the earlier answer.

    Returns
    -------
    list[float]
        The score of each text.

    """

    words = [_words(text) & clue for text in texts]
    spread = Counter(word for found in words for word in found)
    return [
        sum(math.log((len(texts) + 1) / spread[word]) for word in found)
        for found in words
    ]


def _pick(
    turn: EarlierTurn, about: set[str], clue: set[str], limit: int,
) -> list[int]:
    """Return the evidence items the follow-up means, in their order.

    These are the items that the answer cites. If some of them have a word
    that tells what the follow-up is about, only these. If there are more than
    ``limit``, the best-scored ones are kept, ties going to the earlier item.
    If the answer cites none, only the best one of all is kept.

    Parameters
    ----------
    turn: EarlierTurn
        The earlier turn.
    about: set[str]
        Words that tell what the question is about.
    clue: set[str]
        Words of the question and of the earlier answer.
    limit: int
        Most items.

    Returns
    -------
    list[int]
        Their positions in the evidence of the turn.

    """

    numbers = cited_numbers(turn.answer)
    items = [index for index, number in enumerate(turn.citations)
             if number in numbers]
    if not items:
        items, limit = list(range(len(turn.texts))), 1
    texts = [_named_texts(turn)[index] for index in items]
    own = dict(zip(items, _score(texts, about)))
    scores = dict(zip(items, _score(texts, clue)))
    items = [index for index in items if own[index] > 0] or items
    best = sorted(
        items, key=lambda index: (-own[index], -scores[index], index))
    return sorted(best[:limit])


def _is_code(chunks: Sequence[Chunk], saved: SavedPassage) -> bool:
    """Return whether a saved passage is code.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        Indexed source chunks available for selection.
    saved: SavedPassage
        The passage.

    Returns
    -------
    bool
        What its kind tells. Not every answer has saved it; then that of the
        place in the index counts.

    """

    return is_code(saved.kind or next(
        (chunk.kind for chunk in chunks
         if chunk.path.as_posix() == saved.path.as_posix()
         and chunk.cell == saved.cell
         and chunk.start_line <= saved.start_line <= chunk.end_line), None))


def _code_today(
    chunks: Sequence[Chunk], saved: SavedPassage,
) -> tuple[SavedPassage, bool]:
    """Find a saved passage of code in the index, by its lines.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        Indexed source chunks available for selection.
    saved: SavedPassage
        The passage. It can have lines of two functions.

    Returns
    -------
    tuple[SavedPassage, bool]
        The passage with the numbers that its lines have today, and ``True``.
        If the file no longer has all these lines in a row, the passage as it
        was saved, and ``False``. Empty lines do not count, because the index
        has none between two functions.

    """

    lines: dict[int, str] = {}
    for chunk in chunks:
        if (chunk.path.as_posix() == saved.path.as_posix()
                and chunk.cell == saved.cell and is_code(chunk.kind)):
            for number, line in enumerate(
                    chunk.text.splitlines(), chunk.start_line):
                if line.strip():
                    lines.setdefault(number, line)
    numbers = sorted(lines)
    wanted = [line for line in saved.text.splitlines() if line.strip()]
    places = [
        (numbers[first], numbers[first + len(wanted) - 1])
        for first in range(len(numbers) - len(wanted) + 1)
        if wanted and wanted == [
            lines[number] for number in numbers[first:first + len(wanted)]]
    ]
    if not places:
        return saved, False
    first, last = min(
        places, key=lambda place: abs(place[0] - saved.start_line))
    return replace(saved, start_line=first, end_line=last), True


def _alone(path: Path, line: int, text: str) -> Sentence:
    """Return a text that is shown without what is before and after it.

    Parameters
    ----------
    path: Path
        Its file.
    line: int
        Its first line.
    text: str
        The text.

    Returns
    -------
    Sentence
        The text as one sentence.

    """

    return Sentence(path, line, text, Chunk(
        identifier="cited", path=path, text=text, start_line=line,
        end_line=line, kind="text", symbol=None, section=None,
    ))


def _window(
    chunks: Sequence[Chunk],
    path: Path,
    line: int,
    text: str,
    clue: set[str],
    around: int,
    *,
    about: Set[str] = frozenset(),
    page: int | None = None,
    cell: int | None = None,
    kind: str | None = None,
    section: str | None = None,
    pdf_extraction: PdfPageExtraction | None = None,
) -> tuple[list[Sentence], int | None, bool]:
    """Return the sentences to show for a cited text, and the one meant.

    The sentences around it come from the index only if the index has the
    text exactly once at the saved place. Otherwise the cited text is shown
    on its own. The focus is the cited sentence that has most in common
    with what the question is about, and then with the clue. The cited text
    can have only a part of it. When none has a word of them, all cited
    sentences are shown, without a focus.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        Indexed source chunks available for selection.
    path: Path
        File of the cited passage.
    line: int
        Its first line; 0 when it is not known.
    text: str
        The cited text.
    clue: set[str]
        Words of the question and of the earlier answer.
    around: int
        Sentences to show before and after the focus.
    about: collections.abc.Set[str], optional
        Words that tell what the question is about. Defaults to none.
    page: int | None, optional
        PDF page that was saved with the text. Defaults to ``None``.
    cell: int | None, optional
        Notebook cell that was saved with it. Defaults to ``None``.
    kind: str | None, optional
        Kind of passage that was saved with it. An HTML file can be read as
        text or as code, with other lines; when the kind does not tell
        which, only the saved text is shown. Defaults to ``None``.
    section: str | None, optional
        Section that was saved with it. Defaults to ``None``.
    pdf_extraction: PdfPageExtraction | None, optional
        How the text of the PDF page was read. Defaults to ``None``.

    Returns
    -------
    tuple[list[Sentence], int | None, bool]
        The sentences, the position of the focus among them, and whether
        the index has the cited text.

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
        alone = _alone(path, line, text)
        sentences = split_sentences(
            [alone.chunk], min_words=_config.MIN_WORDS
        ) or [replace(alone, text=" ".join(text.split()))]
        return sentences, None, False

    # The passages before and after give the surrounding sentences.
    nearby = paper[max(0, found - 1) : found + 2]
    if cell is not None:
        nearby = [chunk for chunk in nearby if chunk.cell == cell]
    sentences = split_sentences(nearby, min_words=_config.MIN_WORDS)
    inside = _touching(sentences, paper[found], text)
    if not inside:
        # Too short for a sentence, such as a title.
        return [Sentence(path, line, normalized, paper[found])], None, True

    texts = [sentences[index].text for index in inside]
    scores = list(zip(_score(texts, about), _score(texts, clue)))
    if max(scores) <= (0, 0):
        return [sentences[index] for index in inside], None, True

    focus = inside[scores.index(max(scores))]
    start = max(0, focus - around)
    return sentences[start : focus + around + 1], focus - start, True


def _touching(
    sentences: Sequence[Sentence], cited: Chunk, text: str,
) -> list[int]:
    """Find the sentences that have a part of a cited text.

    Parameters
    ----------
    sentences: Sequence[Sentence]
        Sentences of the cited passage and of those beside it, in their
        order.
    cited: Chunk
        The passage of the index that has the text.
    text: str
        The cited text: the whole passage, or only some lines of it.

    Returns
    -------
    list[int]
        Positions of the sentences, also of one that begins in the passage
        before or goes on in the next one. They are found by their lines.

    """

    place = re.search(r"\s+".join(map(re.escape, text.split())), cited.text)
    start, end = place.span() if place else (0, len(cited.text))
    first = cited.start_line + cited.text.count("\n", 0, start)
    last = cited.start_line + cited.text.count("\n", 0, end)
    begins: list[tuple[int, float]] = []
    for index, sentence in enumerate(sentences):
        chunk = sentence.chunk
        if chunk.identifier == cited.identifier or (
            # Passages can share lines. Each page and cell counts its own.
            sentence.line >= cited.start_line and chunk.cell == cited.cell
            and _page_number(chunk) == _page_number(cited)
        ):
            begins.append((index, sentence.line))
        elif cited.identifier in {
            other.identifier for other in sentence.continuation_chunks
        }:
            begins.append((index, cited.start_line))
    ends = [*(begin for _, begin in begins[1:]), math.inf]
    return [index for (index, begin), end in zip(begins, ends)
            if begin <= last and end >= first]


def _quotation(sentences: Sequence[Sentence], focus: int | None) -> str:
    """Quote sentences in Markdown, with the focus sentence in bold.

    The lines of the file are joined here. The sign of a heading at the
    beginning would make a heading of the whole quotation, so it is left out.
    A block of code would do the same, or exchange code and text behind it, so
    it becomes code inside of the line. The chat takes "[7]" for a citation of
    this answer, so the numbers that the file cites with get round brackets.
    Quotation marks of LaTeX, which would begin code, are shown as printed.

    Parameters
    ----------
    sentences: Sequence[Sentence]
        The sentences in their order.
    focus: int | None
        Position of the sentence to mark, if any.

    Returns
    -------
    str
        The quotation.

    """

    quoted = "> " + _join(sentences, focus, _BEGIN, _END, _QUOTED_LINE)
    if sentences[0].path.suffix.lower() in LATEX_SUFFIXES:
        quoted = printed_marks(quoted)
    quoted, cut = _LONE_FENCE.subn("", _BLOCK.sub(_as_code, quoted))
    quoted = _HEADING.sub(r"\1", quoted)
    # Nothing tells which part is code if a block of code is not shown whole.
    if not cut:
        quoted = _CITED.sub(
            lambda found: found[0] if found["numbers"] is None
            else found[0].replace("[", "(").replace("]", ")"), quoted)
    return quoted.replace(_BEGIN, "**").replace(_END, "**")


def _explanation(
    reply: str, quoted: Sequence[tuple[Sequence[Sentence], int | None]],
    labels: Sequence[str],
) -> str:
    """Return the explanation of the model as the user sees it.

    A model can copy the prompt instead of explaining it. The user sees the
    quotations already. The marks ``>>`` and ``<<`` around the cited sentence
    mean nothing outside of the prompt.

    Parameters
    ----------
    reply: str
        What the model has written.
    quoted: Sequence[tuple[Sequence[Sentence], int | None]]
        The sentences of each quotation, and the position of the focus.
    labels: Sequence[str]
        The places of the passages, as they stand in the prompt.

    Returns
    -------
    str
        The reply, without these marks around sentences of the quotations.
        Empty if it says nothing else than the quotations, with a focus
        sentence, or with all of a quotation that has none.

    """

    texts = [_letters(_join(some, None, "", "")) for some, _ in quoted]
    shown = "".join(texts)
    said = reply
    for label in labels:
        said = said.replace(label, "")
    if _is_copy(said, shown, [
        text if focus is None else _letters(some[focus].text)
        for text, (some, focus) in zip(texts, quoted)
    ]):
        return ""

    whole = [_letters(one.text) for some, _ in quoted for one in some]
    return _MARKED.sub(
        lambda marked: marked[1].strip()
        if _is_copy(marked[1], shown, whole) else marked[0], reply
    ).strip()


def _is_copy(text: str, shown: str, whole: Sequence[str]) -> bool:
    """Check whether a text of the model only copies what is shown.

    Parameters
    ----------
    text: str
        What the model has written.
    shown: str
        All that is shown, as ``_letters`` returns it.
    whole: Sequence[str]
        Sentences in the same form. A copy has at least one of them: a few
        words that are also shown are no copy.

    Returns
    -------
    bool
        Whether the text is a part of what is shown, with such a sentence.

    """

    letters = _letters(text)
    return letters in shown and any(
        sentence and sentence in letters for sentence in whole)


def _letters(text: str) -> str:
    """Return only the letters and digits of a text, to find copies of it.

    A model copies the words, but it can join a word that is divided at the
    end of a line, and leave out signs of Markdown. Numbers in brackets are
    left out, because it can add its own citations.

    Parameters
    ----------
    text: str
        Any text.

    Returns
    -------
    str
        The letters in lower case, and the digits.

    """

    return _NO_LETTERS.sub("", unicodedata.normalize("NFKC", text)).casefold()


def _as_code(block: re.Match[str]) -> str:
    """Write a block of code as code inside of a line.

    Parameters
    ----------
    block: re.Match[str]
        The block with its fences.

    Returns
    -------
    str
        The code, without the name of its language. If the focus sentence is
        a part of it, each part is code of its own, between the marks.

    """

    code = block[2]
    # In a block, the last fence has a line of its own. Otherwise this was
    # code inside of a line already, and names no language.
    if code.endswith(" "):
        code = _LANGUAGE.sub("", code)
    return _CODE.sub(r"`\g<0>`", code.strip())


def _join(
    sentences: Sequence[Sentence], focus: int | None, before: str, after: str,
    new_line: str = "\n",
) -> str:
    """Join sentences, marking the focus sentence with the given marks.

    Parameters
    ----------
    sentences: Sequence[Sentence]
        The sentences in their order.
    focus: int | None
        Position of the sentence to mark, if any.
    before: str
        Mark in front of it.
    after: str
        Mark behind it.
    new_line: str, optional
        What begins another line. Defaults to a line break.

    Returns
    -------
    str
        The sentences as one text. Each row of a table has its own line, below
        the header of its columns.

    """

    lines: list[str] = []
    # The header of the table that the last lines show, if they are rows.
    above, in_table = "", False
    for index, sentence in enumerate(sentences):
        text = (
            f"{before}{sentence.text}{after}" if index == focus
            else sentence.text
        )
        if sentence.header is None:
            if lines and not in_table:
                lines[-1] += f" {text}"
            else:
                lines.append(text)
            above, in_table = "", False
            continue
        if not sentence.header:
            above = f"{above} / {sentence.text}" if above else sentence.text
        elif sentence.header != above:
            # The header, or the heading of a group, is not shown yet.
            lines.append(sentence.header.removeprefix(f"{above} / "))
            above = sentence.header
        lines.append(text)
        in_table = True
    return new_line.join(lines)
