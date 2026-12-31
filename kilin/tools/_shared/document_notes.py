"""Shared reading, note-taking and citation checks for document tools.

Several registered tools read full documents by breaking them into
passage groups, asking the model for traceable notes, and checking the
passage citations. This private implementation prevents tools from
importing one another for reusable reading algorithms.

Key Features
------------

- **Deterministic planning**

    Group passages by estimated token sizes.

- **Checked model notes**

    Keep only notes citing passages included in their reading part.

- **Pages cited as passages**

    Credit a note that cites a PDF page to the passages on that page.

- **Neighbouring passages**

    Credit a note to the passage that has its words and numbers.

- **Reusable model orchestration**

    Report progress and trace notes using the caller's context.

- **Bounded rereading**

    Read a part again in halves when its notes reach the output limit or
    repeat themselves.

Module Structure
----------------

- ``NOTHING``

    Sentinel in a model reply when no relevant notes are found.

- ``plan_parts``, ``notes_prompt`` and ``clean_notes``

    Group passages, construct prompts, and validate notes.

- ``PartPrompt``

    Type of a function such as ``notes_prompt``, for another form of notes.

- ``source_coordinates``

    Tell where cited passages stand.

- ``page_citations``

    Replace the PDF pages that notes cite by the passages on them.

- ``place_notes``

    Correct notes that cite a passage without their facts.

- ``quote_citations``

    Move the citation of a quoted phrase to the passage that contains it.

- ``take_notes``

    Read each part using the caller's model and tracing callbacks.

Examples
--------
>>> from kilin.tools._shared.document_notes import clean_notes
>>> clean_notes("- Fact [2]", [1, 2])
['- Fact [2]']

"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Final, TypeAlias

from kilin._citation_matching import matching_passages
from kilin._evidence_provenance import (
    _has_structural_location, _located_text, _page_number,
    _source_location,
)
from kilin._model_completion import IncompleteModelResponse
from kilin.chunking import Chunk
from kilin.languages import MESSAGES
from kilin.retrievals.document_reading import estimate_tokens
from kilin.tools._contract import ToolContext
from kilin.tools._shared.citations import inspect_citations
from kilin.tools._shared.planning import pack

__all__ = [
    "NOTHING",
    "PartPrompt",
    "clean_notes",
    "notes_prompt",
    "page_citations",
    "place_notes",
    "plan_parts",
    "quote_citations",
    "source_coordinates",
    "take_notes",
]

_WORDS: Final = MESSAGES.citations
_TEXTS: Final = MESSAGES.incomplete_answers

NOTHING: Final[str] = "NOTHING"
# The task, the name of the document, the number of the part, how many parts
# there are, and the numbered passages; gives the system and the user prompt.
PartPrompt: TypeAlias = Callable[
    [str, str, int, int, Sequence[tuple[int, str]]], tuple[str, str]
]
# A citation group such as [3], [3, 5], or [3-5].
_CITATION_GROUP: Final[re.Pattern[str]] = re.compile(
    r"\[\s*(\d[^\[\]\r\n]*)\]"
)
# A group of numbers, of pages, or of both: [3], [2, 5-7], [Page 3], [p. 3],
# [Pages 3, 4], or [2, Page 3].
_NUMBERS_OR_PAGES: Final[re.Pattern[str]] = re.compile(
    rf"\[ *(\d[\d ,–-]*)?(?:(?:{_WORDS.PAGES}) *(\d[\d ,–-]*))?\]",
    re.IGNORECASE,
)
# A phrase in straight or curly double quotes.
_QUOTE: Final[re.Pattern[str]] = re.compile(r'["“]([^"“”]+)["”]')
# A sentence ends at ., !, or ? followed by space, or at a line break.
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+|\n+")
# Fewer words than this are too common to place a quote ("BRAPH").
_QUOTE_MIN_WORDS: Final[int] = 3
# A part whose notes reach the output limit, or repeat themselves, is read in
# halves, and such a half once more in halves: at most six calls beyond the
# planned one. The progress message tells why.
_MAX_HALVINGS: Final[int] = 2
_HALVED: Final[dict[str, str]] = {
    "token_limit": "Output limit reached",
    "repetition": "The model repeated itself",
}


def plan_parts(chunks: Sequence[Chunk], part_tokens: int) -> list[list[int]]:
    """Pack consecutive passages into parts by estimated tokens.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        The document's passages, in order.
    part_tokens: int
        Estimated tokens per part; a larger passage gets its own part.

    Returns
    -------
    list[list[int]]
        Passage indices per part, in order.

    """

    return pack(
        range(len(chunks)),
        lambda index: estimate_tokens(_located_text(chunks[index])),
        part_tokens,
    )


def notes_prompt(
    question: str,
    name: str,
    part: int,
    parts: int,
    passages: Sequence[tuple[int, str]],
) -> tuple[str, str]:
    """Return the prompts that take notes on one part.

    Parameters
    ----------
    question: str
        The user's question.
    name: str
        The document's name.
    part: int
        This part's number, from one.
    parts: int
        Number of parts.
    passages: Sequence[tuple[int, str]]
        Passage numbers and texts of this part.

    Returns
    -------
    tuple[str, str]
        System prompt and user prompt.

    """

    system = (
        "You read one part of a document for KíLín and take notes. You do "
        "not answer the question yet. You reply with short bullet notes "
        "only."
    )
    text = "\n\n".join(
        f"[{number}] {body.strip()}" for number, body in passages
    )
    user = f"""Question: {question}

Below is part {part} of {parts} of {name}. Its passages are numbered.

{text}

Write bullet notes with every fact in this part that helps answer the
question, each ending with its passage number, for example
"- The software was written in Python 3.11 [12]". Copy names, numbers, and
versions exactly. If this part has nothing relevant, reply exactly:
{NOTHING}"""
    return system, user


def clean_notes(reply: str, numbers: Sequence[int]) -> list[str]:
    """Keep note lines that cite passages of their part.

    Parameters
    ----------
    reply: str
        The model's notes.
    numbers: Sequence[int]
        Passage numbers in the part.

    Returns
    -------
    list[str]
        Note lines, each citing at least one passage of the part; empty for
        ``NOTHING`` or notes without valid citations.

    """

    allowed = set(numbers)
    kept: list[str] = []
    for line in reply.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        cited = inspect_citations(line, max(allowed, default=0))
        if (
            line and cited.valid and cited.valid <= allowed
            and not cited.invalid_numbers and not cited.invalid_groups
        ):
            kept.append(f"- {line}")
    return kept


def page_citations(
    reply: str, pages: Mapping[int, int | None]
) -> tuple[str, int]:
    """Replace the PDF pages that notes cite by the passages on them.

    A PDF passage is shown as ``[2] Source: scan.pdf | Page 3 | ...``, and a
    model can cite the page, ``[3]``, instead of the passage, ``[2]``. Such a
    note would be rejected, or credited to whatever passage has the number 3.

    Parameters
    ----------
    reply: str
        The model's notes on one part.
    pages: Mapping[int, int | None]
        Every passage number of the part with its physical PDF page, or None
        when the passage has no known page.

    Returns
    -------
    tuple[str, int]
        The notes, and the number of citation groups that were changed.

    Notes
    -----
    ``[Page 3]`` always means the page. A plain number can be a passage, a
    page, or both, so the whole reply decides: its numbers are pages if at
    least one can only be a page, and at most as many can only be passages.
    A stray number among passages, such as a reference of the document, is
    therefore not taken for a page.

    A page stands for all passages of the part that are on it. Passages
    overlap, so one sentence is often in two of them.

    Numbers that fit neither reading stay, for ``clean_notes`` to reject.

    """

    on_page: dict[int, set[int]] = {}
    for passage, page in pages.items():
        if page is not None:
            on_page.setdefault(page, set()).add(passage)
    numbers = inspect_citations(reply, sys.maxsize).valid
    only_pages = numbers & (on_page.keys() - pages.keys())
    only_passages = numbers & (pages.keys() - on_page.keys())
    cites_pages = len(only_pages) >= max(1, len(only_passages))

    pieces: list[str] = []
    position = changed = 0
    for group in _NUMBERS_OR_PAGES.finditer(reply):
        plain, named = (
            inspect_citations(f"[{(part or '').strip(' ,')}]", sys.maxsize)
            for part in group.groups()
        )
        if (
            plain.invalid_groups or plain.invalid_numbers
            or named.invalid_groups or not named.valid <= on_page.keys()
        ):
            continue
        cited_pages = named.valid
        if cites_pages:
            cited_pages |= plain.valid & on_page.keys()
        cited = set(plain.valid - cited_pages)
        for page in cited_pages:
            # [2, Page 3] cites passage 2 and says where it is: add nothing.
            if not cited & on_page[page]:
                cited |= on_page[page]
        if cited == plain.valid and not named.valid:
            continue
        pieces += (
            reply[position:group.start()],
            f"[{', '.join(map(str, sorted(cited)))}]",
        )
        position = group.end()
        changed += 1
    return "".join([*pieces, reply[position:]]), changed


def place_notes(
    lines: Sequence[str], passages: Mapping[int, str]
) -> tuple[list[str], int]:
    """Give each note the passage of its part that has its facts.

    A model that reads many passages often cites the one next to the right
    one, so that the reader does not find the fact there.

    Parameters
    ----------
    lines: Sequence[str]
        Checked note lines, as ``clean_notes`` returns them.
    passages: Mapping[int, str]
        Text of the part's passages, by their number.

    Returns
    -------
    tuple[list[str], int]
        The notes, and how many got another passage.

    Notes
    -----
    Only the number changes. A note that cites several passages stays as it
    is. See ``matching_passages`` for the comparison.

    """

    placed = list(lines)
    single = []
    for index, line in enumerate(lines):
        cited = inspect_citations(line, max(passages, default=0)).valid
        if len(cited) == 1:
            single.append((index, _CITATION_GROUP.sub("", line), *cited))
    moved = 0
    numbers = matching_passages([note[1:] for note in single], passages)
    for (index, _, cited), number in zip(single, numbers):
        if number != cited:
            placed[index] = _CITATION_GROUP.sub(f"[{number}]", lines[index])
            moved += 1
    return placed, moved


def quote_citations(
    answer: str, passages: Mapping[int, str]
) -> tuple[str, dict[str, int]]:
    """Move the citation of a quoted phrase to the passage that contains it.

    Small models cite a neighbouring number ([1] for [10]). A sentence that
    quotes a phrase of at least three words, and has one citation group,
    is checked: when no cited passage contains the phrase, and exactly one
    other passage the model was given does, the group cites that passage
    instead. Text is compared ignoring case, spacing, and line-end
    hyphenation.

    Parameters
    ----------
    answer: str
        The generated answer.
    passages: Mapping[int, str]
        The citation numbers the model was given, with their passage text.

    Returns
    -------
    tuple[str, dict[str, int]]
        The answer with moved citations, and counts: ``moved`` citation
        groups, and ``unplaced`` quotes that no given passage contains.

    """

    texts = {number: _plain(text) for number, text in passages.items()}
    counts = {"moved": 0, "unplaced": 0}
    pieces: list[str] = []
    position = 0
    for end in [*_SENTENCE_END.finditer(answer), None]:
        stop = end.start() if end is not None else len(answer)
        sentence = answer[position:stop]
        groups = list(_CITATION_GROUP.finditer(sentence))
        quotes = [
            _plain(quote)
            for quote in _QUOTE.findall(sentence)
            if len(quote.split()) >= _QUOTE_MIN_WORDS
        ]
        if quotes and len(groups) == 1:
            citation = inspect_citations(
                groups[0].group(0), max(passages, default=0)
            )
            valid = bool(citation.valid) and not (
                citation.invalid_numbers or citation.invalid_groups
            )
            if valid and not any(
                quote in texts.get(number, "")
                for quote in quotes for number in citation.valid
            ):
                found = {
                    number
                    for quote in quotes
                    for number, text in texts.items()
                    if quote in text
                }
                if len(found) == 1:
                    group = groups[0]
                    sentence = (
                        sentence[:group.start()]
                        + f"[{found.pop()}]"
                        + sentence[group.end():]
                    )
                    counts["moved"] += 1
                elif not found:
                    counts["unplaced"] += len(quotes)
        pieces.append(sentence)
        if end is not None:
            pieces.append(end.group(0))
            position = end.end()
    return "".join(pieces), counts


def _plain(text: str) -> str:
    """Return text for quote matching: no line-end hyphens, one space.

    Parameters
    ----------
    text: str
        Passage or quoted text.

    Returns
    -------
    str
        Casefolded text with single spaces and words rejoined across
        line-end hyphens ("advan- tage" becomes "advantage").

    """

    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    text = text.replace("’", "'")
    return " ".join(text.split()).casefold()


def source_coordinates(
    numbers: Iterable[int], passages: Sequence[Chunk]
) -> str:
    """Tell where cited passages stand, for the end of a note.

    Parameters
    ----------
    numbers: Iterable[int]
        Numbers of the cited passages.
    passages: Sequence[Chunk]
        All passages in citation order.

    Returns
    -------
    str
        For example " (source coordinates: citation 3: paper.pdf | Page 2 |
        Lines 1-30)"; empty if no place is known.

    """

    labels = [
        f"citation {number}: {_source_location(passages[number - 1])}"
        for number in sorted(numbers)
        if _has_structural_location(passages[number - 1])
    ]
    return f" (source coordinates: {'; '.join(labels)})" if labels else ""


def _found_nothing(reply: str) -> bool:
    """Recognize the sentinel, also as one of the bullets asked for.

    Parameters
    ----------
    reply: str
        The model's notes.

    Returns
    -------
    bool
        True for ``NOTHING`` alone. A leading bullet, small letters and a
        full stop do not matter: "- Nothing." has the same meaning.

    """

    return reply.strip().strip("-*•. ").upper() == NOTHING


def _read_part(
    task: str,
    name: str,
    number: int,
    count: int,
    passages: Sequence[tuple[int, str]],
    pages: Mapping[int, int | None],
    context: ToolContext,
    prompts: PartPrompt,
    empty: Callable[[str], bool],
    halvings: int = _MAX_HALVINGS,
) -> tuple[list[str], list[str], int]:
    """Take checked notes on one part, in halves if the reply is no use.

    Notes grow with the text they cover, so the halves of a part can fit
    where the part does not. A model that repeats itself has often stayed
    with one passage and left out the others. A half is a new request on
    fewer passages with the same citation numbers; the reply that was cut
    off is never used.

    Parameters
    ----------
    task: str
        What the notes are for.
    name: str
        The document's name.
    number: int
        The part's number, from one, also for its halves.
    count: int
        Number of parts.
    passages: Sequence[tuple[int, str]]
        Passage numbers and texts to read.
    pages: Mapping[int, int | None]
        Physical PDF page of the document's passages, where known.
    context: ToolContext
        KíLín's services.
    prompts: PartPrompt
        Writes the prompts of a part.
    empty: Callable[[str], bool]
        Tells whether a reply means ``NOTHING`` in other words.
    halvings: int, optional
        How many more times these passages may be halved.

    Returns
    -------
    tuple[list[str], list[str], int]
        Checked note lines in reading order, the replies they are from, and
        how many citations were changed from a page to its passages.

    Raises
    ------
    IncompleteModelResponse
        If any piece has no complete, usable notes. Notes of the other
        pieces are then discarded: a part is read as a whole or not at all.

    """

    system, prompt = prompts(task, name, number, count, passages)
    try:
        # Notes list what the passages state. The project and intent
        # instructions shape the text written from them, not the notes.
        reply = context.ask_model(system, prompt, None)
    except IncompleteModelResponse as error:
        if (error.reason not in _HALVED or len(passages) < 2
                or halvings < 1):
            raise
        cause = _HALVED[error.reason]
        context.trace.emit(
            "tool.part.halved",
            component="tool",
            data={
                "part": number,
                "passages": [passages[0][0], passages[-1][0]],
                "reason": error.reason,
                "finish_reason": error.finish_reason,
            },
            turn_id=context.trace_turn_id,
        )
    else:
        numbers = [passage for passage, _ in passages]
        # Only the pages shown in this request can explain its citations.
        notes, changed = page_citations(
            reply, {passage: pages.get(passage) for passage in numbers}
        )
        lines = clean_notes(notes, numbers)
        if not lines and not (_found_nothing(reply) or empty(reply)):
            raise IncompleteModelResponse(
                _TEXTS.NO_NOTES,
                reason="invalid_output", raw_text=reply,
            )
        return lines, [reply], changed

    place = f"part {number} of {count}" if count > 1 else "it"
    context.progress(
        f"{cause}; reading {place} again in halves: {name}",
        current=number, total=count,
    )
    middle = len(passages) // 2
    first, second = (
        _read_part(
            task, name, number, count, half, pages, context, prompts, empty,
            halvings - 1,
        )
        for half in (passages[:middle], passages[middle:])
    )
    return (
        first[0] + second[0], first[1] + second[1], first[2] + second[2],
    )


def take_notes(
    task: str,
    name: str,
    texts: Sequence[str],
    parts: Sequence[Sequence[int]],
    context: ToolContext,
    *,
    what: str = "document",
    whole: bool = True,
    failures: list[dict[str, object]] | None = None,
    paths: Sequence[Path] | None = None,
    passages: Sequence[Chunk] | None = None,
    prompts: PartPrompt = notes_prompt,
    empty: Callable[[str], bool] = lambda reply: False,
    placed: bool = True,
) -> list[tuple[int, list[str]]]:
    """Take checked notes on each part of a document with the model.

    Parameters
    ----------
    task: str
        What the notes are for: the user's question, or an instruction
        such as the sections of a summary.
    name: str
        The document's name.
    texts: Sequence[str]
        Every passage's text; passage ``n`` is ``texts[n - 1]``.
    parts: Sequence[Sequence[int]]
        Passage indices per part, in reading order.
    context: ToolContext
        KíLín's services (``ask_model``, ``progress``, ``trace``).
    what: str, optional
        What is read, for progress messages: "paper", "file",
        "function", ... Defaults to ``"document"``.
    whole: bool, optional
        True when the parts cover the whole document; False for a quick
        reading of its most relevant passages. Defaults to ``True``.
    failures: list[dict[str, object]] | None, optional
        Gets every failed part, so that the reading goes on without it.
        Such a part is left out of the notes, never represented as
        NOTHING. With ``None``, the default, a failed part raises.
    paths: Sequence[Path] | None, optional
        Physical identity for each passage. Group-reading callers plan
        parts within a single member and retain global citation numbers.
    passages: Sequence[Chunk] | None, optional
        Original passages in citation order. Their structural coordinates
        are supplied to reading and synthesis when known. Notes that cite a
        PDF page are credited to the passages on it.
    prompts: PartPrompt, optional
        Writes the prompts of a part, for notes in another form. Defaults to
        ``notes_prompt``.
    empty: Callable[[str], bool], optional
        Tells whether a reply without a usable note says in other words than
        ``NOTHING`` that the part has nothing to note. Such a part counts as
        read. Defaults to never.
    placed: bool, optional
        True to correct the passage of a note (``place_notes``) and to end it
        with the ``source_coordinates``. False for a caller that does both
        itself. Defaults to ``True``.

    Returns
    -------
    list[tuple[int, list[str]]]
        Part numbers with checked note lines. Explicit NOTHING replies
        give empty parts. Failed calls or unparseable notes are omitted
        when a failure collector is supplied; otherwise they raise
        ``IncompleteModelResponse``. They never imply a negative result.

    Raises
    ------
    IncompleteModelResponse
        If a part returns incomplete or invalid notes and ``failures``
        is ``None``. Supplying a collector records and skips that part.

    Notes
    -----
    A part of several passages whose notes reach the output limit, or repeat
    themselves, is read again in halves, at most twice over, before it counts
    as failed. These calls come on top of the caller's planned parts.

    """

    notes: list[tuple[int, list[str]]] = []
    pages = {
        number: _page_number(chunk)
        for number, chunk in enumerate(passages or (), start=1)
    }
    for number, part in enumerate(parts, start=1):
        member = paths[part[0]].as_posix() if paths is not None else name
        if not whole:
            label = "selected" if paths is not None else "most relevant"
            message = f"Reading {label} passages: {member}"
        elif len(parts) == 1:
            message = f"Reading the whole {what}: {member}"
        else:
            message = (
                f"Reading the whole {what} (part {number} of "
                f"{len(parts)}): {member}"
            )
        context.progress(message, current=number, total=len(parts))
        started = perf_counter()
        try:
            lines, replies, changed = _read_part(
                task,
                member,
                number,
                len(parts),
                [(index + 1, _located_text(passages[index])
                  if passages is not None else texts[index])
                 for index in part],
                pages,
                context,
                prompts,
                empty,
            )
        except IncompleteModelResponse as error:
            if failures is None:
                raise
            failure = {
                "item": _TEXTS.READING_PART.format(name=member, number=number),
                "part": number, "passages": len(part),
                "passage_numbers": [index + 1 for index in part],
                **error.to_dict(),
            }
            failures.append(failure)
            context.trace.emit(
                "tool.part.failed", component="tool", data=failure,
                turn_id=context.trace_turn_id,
            )
            continue
        except Exception as error:
            context.trace.emit(
                "tool.part.failed", component="tool",
                data={"part": number, "notes": 0, "error": str(error)},
                turn_id=context.trace_turn_id,
            )
            raise IncompleteModelResponse(
                _TEXTS.READING_FAILED.format(number=number, error=error),
                reason="model_error",
            ) from error
        moved = 0
        if placed:
            lines, moved = place_notes(
                lines, {index + 1: texts[index] for index in part}
            )
        if placed and passages is not None:
            # Attach locations to checked notes deterministically. Keep
            # model-generated facts and their original citation IDs intact.
            lines = [
                line + source_coordinates(
                    inspect_citations(line, len(passages)).valid, passages)
                for line in lines
            ]
        notes.append((number, lines))
        data: dict[str, object] = {
            "part": number,
            "passages": [index + 1 for index in (part[0], part[-1])],
            "notes": len(lines),
            "seconds": round(perf_counter() - started, 2),
        }
        if len(replies) > 1:
            data["pieces"] = len(replies)
        if changed:
            data["page_citations"] = changed
        if moved:
            data["moved_citations"] = moved
        if paths is not None:
            data["path"] = member
        if context.trace.include_content:
            data["raw"] = "\n".join(replies)
        context.trace.emit(
            "tool.part.notes",
            component="tool",
            data=data,
            turn_id=context.trace_turn_id,
        )
    return notes
