"""Split indexed text into distinct sentences with source positions.

Indexed passages overlap, and those of a PDF stop at the end of its pages, so
the text of a sentence can stand in two passages or be cut by a page number, a
running head or a figure caption. This module puts such sentences together
and gives each one the passage and the line where it starts.

Key Features
------------

- **Each sentence once**

    A sentence that two passages share is taken from the first of them.

- **Joined only on evidence**

    Passages of a PDF are joined when their pages and lines follow each
    other; a caption or footer in between is not part of the sentence.

- **Rows of tables**

    Each row of a table is a sentence of its own, with the header of its
    columns. No sentence goes on across a table.

Module Structure
----------------

- ``Sentence``

    A sentence with its passage and line.

- ``split_sentences``

    Split passages into sentences.

Examples
--------
>>> from kilin.tools._shared.sentences import split_sentences
>>> split_sentences([])
[]

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
import re
from typing import Final

from kilin._evidence_provenance import _page_number
from kilin.chunking import Chunk
from kilin.languages import DOCUMENTS
from kilin.sources._tables import TextTable, find_tables
from kilin.sources.pdf_marks import MARKS_KIND

_COMMON: Final = DOCUMENTS.common_words
_WORDS: Final = DOCUMENTS.papers

# Not behind an initial in a citation: "(J. M. Smith, 2020; A. Smith, 2019)".
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?])(?<![(\[][A-Z]\.)(?<!;\s[A-Z]\.)(?<!\.\s[A-Z]\.)"
    + "".join(rf"(?<!\b{word}\.)" for word in _COMMON.ABBREVIATIONS)
    + r"\s+(?=[A-Z0-9\"'(\[])|\n\s*\n"
)
_FRAGMENT: Final[re.Pattern[str]] = re.compile(r"^\s*[a-z]")
# Numbers of references: "45", "45,46", "59–61".
_NUMBERS: Final[str] = r"\d{1,3}(?:\s*[,–-]\s*\d{1,3})*"
# Text that goes on from an unfinished sentence: a lowercase word, or a
# citation printed first on the next line or page ("45,46 in cells", "[45,
# 46].", "(Smith, 2020)", "& Lee (2020)", whose first author stands above, and
# "Lee, 2020) show", whose bracket does).
_CONTINUES: Final[re.Pattern[str]] = re.compile(
    rf"^\s*(?:(?:{_NUMBERS}\s+)?[a-z]|&\s"
    rf"|[(\[]{_NUMBERS}[)\]](?:[.,;:]|\s+[a-z])"
    r"|[(\[](?:[^\W\d_][^()\[\]]{0,300}?)?\b(?:19|20)\d\d"
    r"|[^()\[\]]{0,300}?\b(?:19|20)\d\d[a-z]?[^()\[\]]{0,40}[)\]])"
)
# Recognizable footer lines, not arbitrary URLs, DOI links or table
# cells. Running headers and repeated footers are handled separately.
_FURNITURE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:\d+\s*/\s*\d+|[^|\n]+\|\s*(?:https?://\S*)?)\s*$",
    re.I,
)
# A lone link following an independently confirmed repeated running head
# can be a printed DOI footer, but other standalone links are content.
_STANDALONE_LINK: Final[re.Pattern[str]] = re.compile(
    r"https?://\S+", re.I
)
# Short lines repeated this often in a file are running heads or footers
# ("Article", "(2025) 16:2748", the paper's title).
_RUNNING_REPEATS: Final[int] = 3
# Most words of a running head or footer.
_RUNNING_WORDS: Final[int] = 15
# A paragraph of a passage: text up to a blank line.
_PARAGRAPH: Final[re.Pattern[str]] = re.compile(
    r"\S.*?(?=\n\s*\n|\Z)", re.S
)
_NONSPACE: Final[re.Pattern[str]] = re.compile(r"\S")
# A passage that ends a sentence: its last piece ends with ".", "!" or "?",
# possibly followed by closing quotes or brackets.
_ENDED: Final[re.Pattern[str]] = re.compile(r"[.!?][\"'”’)\]]*\s*$")
# What stands for a table while its passage is divided: a paragraph that ends
# like a sentence, so that nothing before the table goes on behind it.
_TABLE: Final[str] = "\n\n\0.\n\n"
# A row that only has its first cell, such as the heading of a group.
_ONE_CELL: Final[re.Pattern[str]] = re.compile(r"[^|]+[|\s]*")

__all__ = [
    "Sentence",
    "split_sentences",
]


@dataclass(frozen=True, slots=True)
class Sentence:
    """One sentence of a passage.

    Attributes
    ----------
    path: pathlib.Path
        The file.
    line: int
        Its first line in the file.
    text: str
        The sentence, with whitespace joined. For a row of a table, its cells
        with " | " between them.
    chunk: Chunk
        The original passage where the sentence starts, for citations.
    source_offset: int | None, optional
        First character in the original passage, when known. Defaults to
        None for independently constructed sentences.
    continuation_chunks: tuple[Chunk, ...], optional
        Original passages contributing text after the starting passage.
        Defaults to an empty tuple. Positional metadata does not change
        sentence identity (including citation-scan dictionary keys).
    header: str | None, optional
        For a row of a table, the header of its columns; empty for the header
        itself. Defaults to None, for a sentence of ordinary text.

    """

    path: Path
    line: int
    text: str
    chunk: Chunk
    source_offset: int | None = field(default=None, compare=False, repr=False)
    continuation_chunks: tuple[Chunk, ...] = field(
        default=(), compare=False, repr=False,
    )
    header: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class _Unfinished:
    """An interrupted sentence and its optional position in the output.

    Attributes
    ----------
    sentence: Sentence
        Sentence accumulated so far, retaining the original anchor.
    index: int | None
        Output position, or None when the sentence is too short or repeated.

    """

    sentence: Sentence
    index: int | None


def split_sentences(
    chunks: Sequence[Chunk], *, min_words: int = 4,
    join_across_chunks: bool = True,
) -> list[Sentence]:
    """Split passages into sentences, without repeats.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        Passages in physical file, page and line order when joining is
        enabled. Ranked or independently selected passages must disable
        joining.
    min_words: int, optional
        Minimum number of words. Defaults to ``4``.
    join_across_chunks: bool, optional
        Allow reconstruction between source passages. Defaults to True.
        False treats each passage independently, while still deduplicating
        sentences and joining pieces within a passage.

    Returns
    -------
    list[Sentence]
        Sentences of at least ``min_words`` words; abbreviations such
        as "Ref.", "Fig." or "Eq." are not sentence boundaries. A sentence
        shared by overlapping passages is kept once, from the first passage.
        A passage that begins inside a sentence completes the previous
        passage's unfinished last sentence (their overlap counted once);
        its broken start is otherwise left out. A sentence broken by a
        blank line or a page number ("of the\\n\\n13\\n\\nprotein",
        "accumulation\\n13\\n45,46 in") is joined, without the number.
        A recognized caption at the start of the next indexed PDF page
        may interrupt a sentence. Join across it only with consecutive
        page provenance and a recognizable continuation; retain the
        caption separately, even when it occupies one or more chunks.
        Missing or inconsistent PDF coordinates do not authorize a join.
        Each row of a table is a sentence, also a short one, except the
        heading of a group with fewer than ``min_words`` words. A row that
        two passages repeat with the same header is kept once.
        What a publisher prints around the text is one as well, with its
        label. It does not interrupt the sentence that goes on behind it.

    """

    counts = Counter(
        (chunk.path, _line_key(line))
        for chunk in chunks
        for line in chunk.text.splitlines()
        if 0 < len(line.split()) <= _RUNNING_WORDS
    )
    running = {
        key for key, count in counts.items() if count >= _RUNNING_REPEATS
    }
    seen: set[tuple[Path, str]] = set()
    sentences: list[Sentence] = []
    unfinished: _Unfinished | None = None
    last_chunk: Chunk | None = None
    last_text = ""
    last_body_chunk: Chunk | None = None
    # Caption masks keep original offsets. Captions are published only
    # after the interrupted body sentence, never as part of its state.
    masked: dict[int, str] = {}
    deferred: list[Sentence] = []

    def publish_captions() -> None:
        """Append independent caption sentences without duplicates."""

        for caption in deferred:
            key = (caption.path, caption.text.casefold())
            if key not in seen:
                seen.add(key)
                sentences.append(caption)
        deferred.clear()

    for chunk_index, chunk in enumerate(chunks):
        if chunk.kind == MARKS_KIND:
            sentences += [
                Sentence(chunk.path, chunk.start_line + number, line, chunk,
                         source_offset=chunk.text.index(line))
                for number, line in enumerate(chunk.text.splitlines())
            ]
            continue
        lines = {line for path, line in running if path == chunk.path}
        adjacent = join_across_chunks and _adjacent(last_chunk, chunk)
        if not adjacent:
            publish_captions()
            unfinished = None
        if (
            adjacent and unfinished is not None
            and _next_pdf_page(last_chunk, chunk)
        ):
            top = _caption_prefix(chunks, chunk_index, lines, min_words)
            if top is not None:
                masks, captions = top
                masked.update(masks)
                deferred.extend(captions)
        text = masked.pop(chunk_index, chunk.text)
        if not text.strip() and text != chunk.text:
            # A caption-only passage does not end the interrupted body.
            # Keep its physical position for checking the next passage.
            last_chunk = chunk
            continue
        text, tables = _without_tables(text)
        pieces = _pieces(text, lines)
        if adjacent and unfinished is not None:
            while pieces and _furniture(pieces[0][1], lines, blank=True):
                pieces = pieces[1:]
            if pieces:
                offset, piece = pieces[0]
                rest = _without_furniture(piece, lines)
                if rest != piece and piece.endswith(rest):
                    offset += len(piece) - len(rest)
                pieces[0] = (offset, rest)
        starts_inside = bool(pieces) and (
            _FRAGMENT.match(pieces[0][1])
            or (unfinished is not None and _CONTINUES.match(pieces[0][1]))
        )
        # A first piece entirely in the preceding body can be an overlap,
        # not a continuation. Across different PDF pages it cannot be a
        # physical overlap, even when the words happen to be identical.
        page = _pdf_page(chunk)
        overlaps = unfinished is not None and page is None
        if (
            page is not None and last_body_chunk is not None
            and _pdf_page(last_body_chunk) == page
            and last_body_chunk.path == chunk.path
            and _adjacent(last_body_chunk, chunk)
        ):
            # A zero-length physical overlap cannot be a repeated piece.
            overlaps = _line_overlap(last_body_chunk, chunk) != 0
        earlier = (
            overlaps and bool(pieces)
            and _line_key(pieces[0][1]) in _line_key(last_text)
        )
        carried = None
        if adjacent and starts_inside and (
            unfinished is not None or earlier or page is None
        ):
            if unfinished is not None and not earlier:
                unfinished = _complete(
                    sentences, seen, unfinished, pieces[0][1], chunk,
                    min_words,
                )
                if len(pieces) == 1 and (
                    _pdf_page(chunk) is None
                    or not _ENDED.search(pieces[0][1])
                ):
                    carried = unfinished
            pieces = pieces[1:]
        # If the body is still open, captions wait until it closes. In
        # particular, a DOI at the end of a caption cannot replace it.
        if carried is None:
            publish_captions()
        repeated = unfinished if adjacent else None
        last_chunk = chunk
        last_text = text
        last_body_chunk = chunk
        unfinished = carried

        ends_with_table = False
        for index, (offset, piece) in enumerate(pieces):
            if offset in tables:
                _add_rows(sentences, seen, chunk, tables[offset], min_words)
                ends_with_table = True
                continue
            value = " ".join(piece.split())
            last = index == len(pieces) - 1
            open_end = last and bool(value) and not _ENDED.search(piece)
            if not value:
                continue
            ends_with_table = False
            sentence = _located_sentence(chunk, text, offset, value)
            if len(value.split()) < min_words:
                if open_end:
                    unfinished = _Unfinished(sentence, None)
                continue

            key = (chunk.path, value.casefold())
            if key in seen:
                continue

            seen.add(key)
            if (
                repeated is not None and repeated.index is not None
                and value.startswith(repeated.sentence.text)
            ):
                # The whole of a sentence the passage before cut short.
                old = repeated.sentence
                seen.discard((chunk.path, old.text.casefold()))
                sentence = _extended_sentence(old, value, chunk)
                sentences[repeated.index] = sentence
                if open_end:
                    unfinished = _Unfinished(sentence, repeated.index)
                repeated = None
                continue
            if open_end:
                unfinished = _Unfinished(sentence, len(sentences))
            sentences.append(sentence)
        if ends_with_table:
            # The next passage does not begin inside of a sentence.
            last_chunk = None

    publish_captions()
    return sentences


def _without_tables(text: str) -> tuple[str, dict[int, TextTable]]:
    """Put one mark in the place of each table of a passage.

    Parameters
    ----------
    text: str
        The passage's text.

    Returns
    -------
    tuple[str, dict[int, TextTable]]
        The text, as long as before, and the tables by the offset of their
        mark.

    """

    tables = {}
    for table in find_tables(text):
        mark = _TABLE.ljust(table.end - table.start)
        text = f"{text[:table.start]}{mark}{text[table.end:]}"
        tables[table.start + mark.index("\0")] = table
    return text, tables


def _add_rows(
    sentences: list[Sentence], seen: set[tuple[Path, str]], chunk: Chunk,
    table: TextTable, min_words: int,
) -> None:
    """Add the rows of a table that are not there yet.

    Parameters
    ----------
    sentences: list[Sentence]
        Sentences so far; the rows are added at the end.
    seen: set[tuple[pathlib.Path, str]]
        Sentences already taken, by file and case-folded text. A row counts
        with its header.
    chunk: Chunk
        The passage with the table.
    table: TextTable
        The table, or the part of it in this passage.
    min_words: int
        Minimum number of words in a row with only one cell.

    """

    for row in table.rows:
        text = " ".join(row.text.split())
        words = text.replace("|", " ").split()
        key = (chunk.path, f"{row.header}\n{text}".casefold())
        if key in seen or (
            len(words) < min_words and _ONE_CELL.fullmatch(text)
        ):
            continue
        seen.add(key)
        line = chunk.start_line + chunk.text.count("\n", 0, row.start)
        sentences.append(Sentence(
            chunk.path, line, text, chunk, source_offset=row.start,
            header=" ".join(row.header.split()),
        ))


def _pieces(text: str, running: set[str]) -> list[tuple[int, str]]:
    """Split a passage at sentence ends, joining sentences broken apart.

    Parameters
    ----------
    text: str
        The passage's text.
    running: set[str]
        The file's running heads and footers (``_line_key``).

    Returns
    -------
    list[tuple[int, str]]
        Each piece's offset in ``text`` and its text. A piece that does
        not end a sentence is joined with the next one that goes on from
        it (a lowercase word, or a citation marker and then one), across
        blank lines and page furniture between them (a page number, a
        footer, a running head), which is left out.

    """

    found: list[tuple[int, str]] = []
    position = 0
    for piece in _SENTENCE_END.split(text):
        offset = text.find(piece, position)
        position = max(position, offset + len(piece))
        found.append((offset, piece))

    joined: list[tuple[int, str]] = []
    index = 0
    while index < len(found):
        if (
            index == 0 and len(found) > 2
            and _line_key(found[0][1]) in running
            and _STANDALONE_LINK.fullmatch(found[1][1].strip())
            and _CONTINUES.match(found[2][1])
        ):
            # Printed footer after a known running header, directly
            # before the continuation of a sentence from last page.
            # A lone link without this evidence remains source text.
            index = 2
        offset, piece = found[index]
        unfinished = bool(joined) and bool(joined[-1][1].strip()) and not (
            _ENDED.search(joined[-1][1])
            or _furniture(joined[-1][1], running)
        )
        if unfinished:
            # Skip furniture when the sentence goes on after it.
            ahead = index
            while ahead < len(found) and _furniture(
                found[ahead][1], running, blank=True
            ):
                ahead += 1
            if ahead < len(found):
                rest = _without_furniture(found[ahead][1], running)
                if _CONTINUES.match(rest):
                    joined[-1] = (joined[-1][0], f"{joined[-1][1]} {rest}")
                    index = ahead + 1
                    continue
        joined.append((offset, piece))
        index += 1

    # Furniture ending the passage after an unfinished sentence: the
    # sentence goes on in the next passage.
    end = len(joined)
    while end > 1 and _furniture(joined[end - 1][1], running, blank=True):
        end -= 1
    if end < len(joined) and not _ENDED.search(joined[end - 1][1]):
        joined = joined[:end]
    return joined


def _pdf_page(chunk: Chunk | None) -> int | None:
    """Return the extractor's page number, never an inferred page label.

    Parameters
    ----------
    chunk: Chunk | None
        Indexed source fragment.

    Returns
    -------
    int | None
        Positive PDF page number, when the provenance is available.

    """

    if chunk is None or chunk.kind != "pdf_page":
        return None
    return _page_number(chunk)


def _next_pdf_page(left: Chunk | None, right: Chunk) -> bool:
    """Check consecutive PDF pages with the next page's opening chunk.

    Parameters
    ----------
    left: Chunk | None
        Preceding passage in physical index order.
    right: Chunk
        Next passage.

    Returns
    -------
    bool
        Whether the passages have consecutive page provenance.

    """

    page = _pdf_page(left)
    return (
        left is not None and left.path == right.path and page is not None
        and _pdf_page(right) == page + 1 and right.start_line == 1
    )


def _line_overlap(left: Chunk, right: Chunk) -> int | None:
    """Verify forward same-page line coverage and return overlap length.

    Parameters
    ----------
    left: Chunk
        Earlier fragment of one page.
    right: Chunk
        Following fragment of that page.

    Returns
    -------
    int | None
        Number of repeated characters at the start of the right passage.
        None if the line ranges or repeated text cannot establish adjacency.
        Character-split single lines lack sufficient line provenance.

    """

    if not (
        left.start_line <= right.start_line <= left.end_line + 1
        and right.end_line >= left.end_line
    ):
        return None
    overlap = left.end_line - right.start_line + 1
    if not overlap:
        return 0
    before = left.text.splitlines(keepends=True)
    after = right.text.splitlines(keepends=True)
    if (
        len(before) != left.end_line - left.start_line + 1
        or len(after) != right.end_line - right.start_line + 1
    ):
        return None
    repeated = "".join(before[-overlap:])
    # The last line can be truncated. Its exact prefix may reappear in
    # the next passage, but contradictory overlapping text is not proof.
    if not right.text.startswith(repeated) or len(right.text) <= len(repeated):
        return None
    return len(repeated)


def _adjacent(left: Chunk | None, right: Chunk) -> bool:
    """Check whether reconstruction may continue across a boundary.

    Parameters
    ----------
    left: Chunk | None
        Previous indexed passage, if any.
    right: Chunk
        Current indexed passage.

    Returns
    -------
    bool
        Same file, and for PDF passages, verified consecutive pages or
        forward, contiguous/overlapping ranges on the same page. In other
        source formats, passages of one file always follow each other.

    """

    if left is None or left.path != right.path:
        return False
    if left.kind != "pdf_page" and right.kind != "pdf_page":
        return True
    if _next_pdf_page(left, right):
        return True
    page = _pdf_page(left)
    if page is None or _pdf_page(right) != page:
        return False
    if _line_overlap(left, right) is not None:
        return True
    # The chunker may split one very long line by character count, with
    # no character offsets in Chunk. Only an exact shared word range then
    # shows that the second passage follows the first.
    if left.start_line == left.end_line == right.start_line == right.end_line:
        before, after = left.text.split(), right.text.split()
        return any(
            before[-size:] == after[:size]
            for size in range(1, min(len(before), len(after)))
        )
    return False


def _caption_prefix(
    chunks: Sequence[Chunk], index: int, running: set[str], min_words: int,
) -> tuple[dict[int, str], list[Sentence]] | None:
    """Isolate captions across the verified opening chunks of a PDF page.

    Parameters
    ----------
    chunks: Sequence[Chunk]
        Passages in physical index order.
    index: int
        First passage of the next PDF page.
    running: set[str]
        Recognized running heads and footers in the file.
    min_words: int
        Minimum number of words retained per caption sentence.

    Returns
    -------
    tuple[dict[int, str], list[Sentence]] | None
        Per-passage masked body text, preserving original offsets, and
        independent caption sentences anchored in the original passages.
        None unless a caption and a body continuation are both identified.
        No masks are committed when the page prefix is ambiguous.

    """

    first = chunks[index]
    text = first.text
    # The virtual page is used only for recognition. Each span maps back
    # to an original indexed passage; no synthetic Chunk is exposed.
    spans = [(index, 0, len(text))]
    previous = first
    for number in range(index + 1, len(chunks)):
        chunk = chunks[number]
        if chunk.path != first.path or _pdf_page(chunk) != _pdf_page(first):
            break
        overlap = _line_overlap(previous, chunk)
        if overlap is None:
            break
        if not overlap and not text.endswith("\n"):
            text += "\n"
        start = len(text) - overlap
        text += chunk.text[overlap:]
        spans.append((number, start, len(text)))
        previous = chunk

    top = _page_top(text, running)
    if top is None or find_tables(text[slice(*top)]):
        return None
    start, rest = top
    masks = {
        number: _blanked(chunks[number].text[:rest - begin])
        + chunks[number].text[rest - begin:]
        for number, begin, _ in spans if begin < rest
    }
    captions = []
    pieces = _pieces(text[start:rest], running)
    for position, (offset, piece) in enumerate(pieces):
        value = " ".join(piece.split())
        if len(value.split()) < min_words:
            continue
        match = _NONSPACE.search(text, start + offset, rest)
        if match is None:
            continue
        anchor = match.start()
        stop = (
            start + pieces[position + 1][0]
            if position + 1 < len(pieces) else rest
        )
        while stop > anchor and text[stop - 1].isspace():
            stop -= 1
        # Retain the first passage holding the start and all passages
        # needed for the remainder, not copies of already covered text.
        parts = []
        covered = anchor
        for number, begin, end in spans:
            if begin <= covered < end and covered < stop:
                parts.append((chunks[number], begin))
                covered = end
        if not parts:
            continue
        chunk, begin = parts[0]
        sentence = _located_sentence(chunk, chunk.text, anchor - begin, value)
        captions.append(replace(
            sentence, continuation_chunks=tuple(part for part, _ in parts[1:]),
        ))
    return masks, captions


def _page_top(text: str, running: set[str]) -> tuple[int, int] | None:
    """Recognize page furniture, captions and the body continuation.

    Parameters
    ----------
    text: str
        Verified contiguous prefix of the next PDF page.
    running: set[str]
        Recognized running heads and footers.

    Returns
    -------
    tuple[int, int] | None
        Start of the captions and start of the continuing body paragraph.
        A caption with an unfinished paragraph owns its following lowercase
        paragraphs, and a standalone link immediately after it belongs to
        the caption. None when no body continuation is identified.

    """

    paragraphs = [
        (match.start(), match.group()) for match in _PARAGRAPH.finditer(text)
    ]
    index = 0
    while index < len(paragraphs) and _furniture(
        paragraphs[index][1], running
    ):
        index += 1
    first = index
    while (index < len(paragraphs)
           and _WORDS.CAPTION.match(paragraphs[index][1])):
        index += 1
        while (
            index < len(paragraphs)
            and not _ENDED.search(paragraphs[index - 1][1])
            and _CONTINUES.match(paragraphs[index][1])
        ):
            index += 1
        while index < len(paragraphs) and _STANDALONE_LINK.fullmatch(
            paragraphs[index][1].strip()
        ):
            index += 1
    if first == index or index == len(paragraphs):
        return None
    if not _CONTINUES.match(paragraphs[index][1]):
        return None
    return paragraphs[first][0], paragraphs[index][0]


def _located_sentence(
    chunk: Chunk, text: str, offset: int, value: str,
) -> Sentence:
    """Anchor normalized sentence text at its first original character.

    Parameters
    ----------
    chunk: Chunk
        Original source fragment.
    text: str
        Equal-length source view, possibly with caption text masked.
    offset: int
        Position of the piece, including any leading whitespace.
    value: str
        Normalized sentence text.

    Returns
    -------
    Sentence
        Original chunk and line, with exact start offset when available.

    """

    match = _NONSPACE.search(text, max(0, offset))
    start = match.start() if match else max(0, offset)
    line_offset = start if _pdf_page(chunk) is not None else max(0, offset)
    line = chunk.start_line + chunk.text[:line_offset].count("\n")
    return Sentence(chunk.path, line, value, chunk, source_offset=start)


def _extended_sentence(
    sentence: Sentence, value: str, chunk: Chunk,
) -> Sentence:
    """Extend text while retaining its initial source and contributors.

    Parameters
    ----------
    sentence: Sentence
        Sentence accumulated before the current passage.
    value: str
        Reconstructed text with overlap removed.
    chunk: Chunk
        Original continuation passage.

    Returns
    -------
    Sentence
        Extended sentence with unchanged starting location.

    """

    contributors = sentence.continuation_chunks
    if (value != sentence.text and chunk != sentence.chunk
            and chunk not in contributors):
        contributors += (chunk,)
    return replace(sentence, text=value, continuation_chunks=contributors)


def _blanked(text: str) -> str:
    """Return text as blanks, keeping its line breaks.

    Parameters
    ----------
    text: str
        Part of a passage.

    Returns
    -------
    str
        The same length of spaces, with ``text``'s line breaks.

    """

    return re.sub(r"[^\n]", " ", text)


def _furniture(text: str, running: set[str], *, blank: bool = False) -> bool:
    """Return whether a piece is only page furniture.

    Parameters
    ----------
    text: str
        A piece of a passage.
    running: set[str]
        The file's running heads and footers (``_line_key``).
    blank: bool, optional
        Whether an empty piece counts. Defaults to ``False``.

    Returns
    -------
    bool
        True when every line is a page number, a recognizable footer,
        or a repeated running head or footer; for an empty piece,
        ``blank``. A lone URL or DOI is not page furniture.

    """

    lines = [line for line in text.splitlines() if _line_key(line)]
    if not lines:
        return blank
    return all(
        _WORDS.PAGE_NUMBER.fullmatch(line)
        or _FURNITURE.search(line)
        or _line_key(line) in running
        for line in lines
    )


def _line_key(line: str) -> str:
    """Return a line for comparing repeats: one space, no form feed.

    Parameters
    ----------
    line: str
        A line of a passage.

    Returns
    -------
    str
        The line's words joined by single spaces.

    """

    return " ".join(line.replace("\f", " ").split())


def _without_furniture(text: str, running: set[str]) -> str:
    """Drop page furniture printed before the rest of a sentence.

    Parameters
    ----------
    text: str
        A piece of a passage that may go on from an unfinished sentence.
    running: set[str]
        The file's running heads and footers (``_line_key``).

    Returns
    -------
    str
        ``text`` without its first lines while they are page furniture
        and the rest goes on from a sentence ("13\\naccumulation of");
        otherwise ``text``.

    """

    lines = text.lstrip().split("\n")
    for start in range(1, len(lines)):
        if not _furniture(lines[start - 1], running) and _line_key(
            lines[start - 1]
        ):
            break
        rest = "\n".join(lines[start:])
        if _CONTINUES.match(rest):
            return rest
    return text


def _complete(
    sentences: list[Sentence],
    seen: set[tuple[Path, str]],
    unfinished: _Unfinished,
    fragment: str,
    chunk: Chunk,
    min_words: int,
) -> _Unfinished:
    """Join a sentence split by a passage boundary, in place.

    Parameters
    ----------
    sentences: list[Sentence]
        Sentences so far; the unfinished one is replaced by the whole.
    seen: set[tuple[pathlib.Path, str]]
        Sentences already taken, by file and case-folded text.
    unfinished: _Unfinished
        Interrupted sentence and its output position.
    fragment: str
        The start of the next passage, up to its first sentence end.
    chunk: Chunk
        Original passage contributing the fragment.
    min_words: int
        Minimum number of words.

    Returns
    -------
    _Unfinished
        Updated sentence and output position, for further continuation.

    Notes
    -----
    Passages on the same page may overlap; the longest repeated word
    range is dropped. Consecutive PDF pages cannot physically overlap.

    """

    old, index = unfinished.sentence, unfinished.index
    head, tail = old.text.split(), fragment.split()
    limit = min(len(head), len(tail))
    previous = (
        old.continuation_chunks[-1] if old.continuation_chunks else old.chunk
    )
    if _pdf_page(previous) is not None and _pdf_page(chunk) is not None:
        if _pdf_page(previous) != _pdf_page(chunk):
            limit = 0
        else:
            characters = _line_overlap(previous, chunk)
            if characters is not None:
                limit = min(limit, len(chunk.text[:characters].split()))
    overlap = next(
        (size for size in range(limit, 0, -1) if head[-size:] == tail[:size]),
        0,
    )
    whole = " ".join([*head, *tail[overlap:]])
    sentence = _extended_sentence(old, whole, chunk)
    if index is not None:
        seen.discard((old.path, old.text.casefold()))
    key = (old.path, whole.casefold())
    if len(whole.split()) < min_words or key in seen:
        if index is not None:
            del sentences[index]
        return _Unfinished(sentence, None)
    seen.add(key)
    if index is None:
        index = len(sentences)
        sentences.append(sentence)
    else:
        sentences[index] = sentence
    return _Unfinished(sentence, index)
