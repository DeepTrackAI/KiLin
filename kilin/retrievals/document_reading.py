"""Read one whole document or function as evidence.

Some questions need a complete source rather than its best-matching chunks:
"read the whole Smith 2020 paper", "read the whole train.py", "go through the
fit function". Document reading chooses one target and supplies all of its
chunks in source order, so the answer can draw on parts that ranked
retrieval would miss.

The target is chosen deterministically. An explicitly supplied path takes
precedence; otherwise named functions are selected from one source file.
When functions in several files are named, ranking selects one file, with a
stable path-order fallback. Otherwise a named file or the file dominating
the fused search results is read. Over-budget selections keep the most
relevant chunks in source order and are marked incomplete.

Only text already in the index is read; nothing is loaded from disk.
Token counts are estimates, so a selection can be slightly larger or
smaller than the model's real count. The budget is not model-specific.

Key Features
------------

- **Target choice**

    Named function, named file, or the file dominating the search results.
    Explicit file mentions are resolved at filename and path boundaries.

- **Token budget**

    Token counts are estimated using the configured characters-per-token
    heuristic (initially four for English text with Qwen3 tokenizers), so
    no tokenizer is loaded.

- **Source order**

    Selected chunks keep the order they have in the source, so the model
    reads the document as written.

Module Structure
----------------

- ``DOCUMENT_REASON_NAMED_FUNCTION``, ``DOCUMENT_REASON_NAMED_FILE``, and
  ``DOCUMENT_REASON_SEARCH``

    Canonical string values for why a document was chosen.

- ``DOCUMENT_REASON_CHOICES``

    Ordered collection of the document reasons.

- ``DocumentReason``

    Type alias for ``"named_function"``, ``"named_file"``, or ``"search"``.

- ``DocumentSelection``

    The document chosen for reading and the chunks supplied from it.

- ``estimate_tokens``

    Estimate the token count of text without a tokenizer.

- ``read_document``

    Choose one document for a question and fit it to a token budget.

- ``named_paths``

    Return the files a question names.

- ``dominant_path``

    Return the file that dominates a ranking.

Examples
--------
>>> from pathlib import Path
>>> from kilin.retrievals import estimate_tokens, named_paths
>>> estimate_tokens("one two three")
4
>>> named_paths("summarize smith2020", [Path("papers/smith2020.pdf")])
[PosixPath('papers/smith2020.pdf')]

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Final, Literal, TypeAlias
import unicodedata

from kilin.languages import MESSAGES
from kilin.source_eligibility import bibliography_lookup, document_candidate
from kilin.chunking import Chunk
from kilin.defaults import load_defaults_section, require_default_int
from kilin.retrievals.code_graph import CodeGraph
from kilin.retrievals.context_expansion import (
    ContextExpansionPlan,
    _chunk_matches_function,
    expand_retrieval_context,
    plan_context_expansion,
)
from kilin.retrievals.source_descriptions import _author_names
from kilin.retrievals.strategies.retrieval_hybrid import HybridResult

__all__ = [
    "DOCUMENT_REASON_CHOICES",
    "DOCUMENT_REASON_NAMED_FILE",
    "DOCUMENT_REASON_NAMED_FUNCTION",
    "DOCUMENT_REASON_SEARCH",
    "DocumentReason",
    "DocumentSelection",
    "dominant_path",
    "estimate_tokens",
    "named_paths",
    "read_document",
]

_WORDS: Final = MESSAGES.document_names

# Why a document was chosen for reading.
DocumentReason: TypeAlias = Literal[
    "named_function", "named_file", "search"
]
DOCUMENT_REASON_NAMED_FUNCTION: Final[DocumentReason] = "named_function"
DOCUMENT_REASON_NAMED_FILE: Final[DocumentReason] = "named_file"
DOCUMENT_REASON_SEARCH: Final[DocumentReason] = "search"
DOCUMENT_REASON_CHOICES: Final[tuple[DocumentReason, ...]] = (
    DOCUMENT_REASON_NAMED_FUNCTION,
    DOCUMENT_REASON_NAMED_FILE,
    DOCUMENT_REASON_SEARCH,
)

# Token estimation and filename heuristics; the estimate was originally
# calibrated on a paper with Qwen3 (107,912 chars and 26,986 tokens).
_RETRIEVAL_DEFAULTS = load_defaults_section("RETRIEVAL")
_CHARACTERS_PER_TOKEN: Final[int] = require_default_int(
    _RETRIEVAL_DEFAULTS, "DOCUMENT_CHARACTERS_PER_TOKEN", "RETRIEVAL"
)
# File stems shorter than this are too generic to count as a name.
_MIN_STEM_LENGTH: Final[int] = require_default_int(
    _RETRIEVAL_DEFAULTS, "MIN_DOCUMENT_STEM_LENGTH", "RETRIEVAL"
)
# Nouns that mark a plain-word stem as the name of a file, by the kind of
# file: "the hinton paper" names ``hinton.pdf`` and "the chat module" names
# ``chat.py``, but "the configuration file" names neither, because "file"
# fits any file the question talks about.
_DOCUMENT_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".pdf", ".md", ".txt", ".tex", ".rst", ".docx", ".doc", ".odt",
     ".html", ".htm", ".epub"}
)
# Words that can be the name of an author, possibly with a year ("lee25"), but
# not parts of an identifier ("model" in ``download_model``,
# ``model2024-extra.pdf`` or ``package.model``). The digits are in the end
# boundary too, so that no shorter number is found. Behind a dot, a word
# character makes a qualified name, not a new sentence.
_AUTHOR: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w./-])[^\W\d_]{2,}\d*(?![\w/-]|\.+[\w/-])"
)


@dataclass(frozen=True, slots=True)
class DocumentSelection:
    """The document chosen for reading and the chunks supplied from it.

    Attributes
    ----------
    path: pathlib.Path
        The file read (for a function, the file containing it).
    functions: tuple[str, ...]
        Functions read, when a function was named; otherwise empty.
    reason: DocumentReason
        Why this target was chosen.
    chunks: tuple[Chunk, ...]
        Selected chunks in source order.
    total_chunks: int
        Number of chunks in the whole target.
    estimated_tokens: int
        Estimated tokens of the selected chunks.
    complete: bool
        True when every chunk of the target fits the budget.

    """

    path: Path
    functions: tuple[str, ...]
    reason: DocumentReason
    chunks: tuple[Chunk, ...]
    total_chunks: int
    estimated_tokens: int
    complete: bool


def estimate_tokens(text: str) -> int:
    """Estimate the token count of text without a tokenizer.

    Parameters
    ----------
    text: str
        Text to measure.

    Returns
    -------
    int
        About one token per four characters, rounded up.

    """

    return math.ceil(len(text) / _CHARACTERS_PER_TOKEN)


def read_document(
    question: str,
    chunks: Sequence[Chunk],
    graph: CodeGraph,
    ranked: Sequence[HybridResult],
    *,
    max_tokens: int,
    top: int = 20,
    path: Path | None = None,
    include_bibliographies: bool | None = None,
) -> DocumentSelection | None:
    """Choose one document for a question and fit it to a token budget.

    Parameters
    ----------
    question: str
        The question (with any earlier questions it refers to).
    chunks: Sequence[Chunk]
        All indexed chunks, in index order.
    graph: CodeGraph
        Code graph used to recognize named functions; may be empty.
    ranked: Sequence[HybridResult]
        Fused search results for the question, best first. They choose the
        target when none is named, and order chunks by relevance when the
        target exceeds the budget.
    max_tokens: int
        Evidence budget in estimated tokens.
    top: int, optional
        How many leading results decide the dominant file. Defaults to
        ``20``.
    path: pathlib.Path | None, optional
        The file to read, when the caller already chose it (for example
        the user did). Takes precedence over named functions and search
        ranking. Defaults to ``None``.

    include_bibliographies: bool | None, optional
        Explicit lookup eligibility from a resolved operation. None retains
        deterministic bibliography recognition from the question and path.

    Returns
    -------
    DocumentSelection | None
        The selection, or None when no indexed chunks belong to the
        identified target. Selected chunks always come from one file.

    """

    if include_bibliographies is None:
        include_bibliographies = bibliography_lookup(
            question, (path,) if path else ()
        )
    if not include_bibliographies:
        chunks = [item for item in chunks if document_candidate(item.path)]
        ranked = [item for item in ranked
                  if document_candidate(item.chunk.path)]
    if not chunks:
        return None

    # A caller-specified path takes precedence over named functions.
    plan = plan_context_expansion(question, graph)
    if path is None and plan.functions:
        target = expand_retrieval_context(
            (),
            chunks,
            graph,
            ContextExpansionPlan(
                paths=(),
                functions=plan.functions,
                relationship=False,
                related_functions=(),
                signals=("exact function",),
            ),
        )
        if target:
            # A DocumentSelection describes exactly one source file.
            candidates = sorted({chunk.path for chunk in target})
            target_path = (
                dominant_path(ranked[:top], candidates) or candidates[0]
            )
            target = [
                chunk for chunk in target if chunk.path == target_path
            ]
            matched_functions = {
                entity.name
                for entity in graph.entities
                if entity.name in plan.functions
                and any(
                    _chunk_matches_function(chunk, entity)
                    for chunk in target
                )
            }
            functions = tuple(
                name for name in plan.functions if name in matched_functions
            )
            return _fit(
                target,
                ranked,
                max_tokens,
                path=target_path,
                functions=functions,
                reason=DOCUMENT_REASON_NAMED_FUNCTION,
            )

    # Otherwise a named file, or the file dominating the search results;
    # among several named files the search results decide.
    paths = list(dict.fromkeys(chunk.path for chunk in chunks))
    named = [path] if path is not None else named_paths(question, paths)
    target_path = dominant_path(ranked[:top], named or None)
    reason = DOCUMENT_REASON_NAMED_FILE if named else DOCUMENT_REASON_SEARCH
    if target_path is None and named:
        target_path = named[0]
    if target_path is None:
        return None

    target = [chunk for chunk in chunks if chunk.path == target_path]
    if not target:
        return None
    return _fit(
        target,
        ranked,
        max_tokens,
        path=target_path,
        functions=(),
        reason=reason,
    )


def named_paths(
    question: str, paths: Sequence[Path], *, authors: bool = False
) -> list[Path]:
    """Return the files a question names.

    Parameters
    ----------
    question: str
        The question.
    paths: Sequence[pathlib.Path]
        Candidate files.
    authors: bool, optional
        Also match author names that start file stems, for requests about
        one document ("summarize Smith's paper"). Defaults to ``False``.

    Returns
    -------
    list[pathlib.Path]
        Files explicitly named by path or file name, in candidate order;
        otherwise by file stem of at least four characters ("smith2020";
        a plain-word stem such as ``project`` only when marked as the name
        of that kind of file, see ``_names_stem``); otherwise,
        with ``authors``, by a name that starts an author-year file stem
        ("smith", "Smith's paper", or "smith20" for ``smith2020.pdf``;
        "lee25" for ``lee25networks.pdf``). The question has to use the
        word as a name: see ``_names_author``. Author names match only
        documents (``.pdf``, ``.md``, ``.docx``, ...), never code or
        notebooks: "a tool's output" does not select ``tool_runner.py``.
        Author candidates must be complete words, not identifier parts
        ("model" in ``download_model`` or ``package.model``). Matching
        ignores case and needs a boundary on both sides.

    Notes
    -----
    An explicit name must occupy a complete filename or path span, not
    part of another name. A longer overlapping name wins, and a complete
    repository path takes precedence over an identical bare basename.
    Separate mentions are resolved independently; ambiguous basenames
    retain all matching candidates unless a complete path identifies one.

    """

    text = question.replace("\\", "/").casefold()
    explicit = _explicit_paths(text, paths)
    if explicit:
        return explicit

    stems = [
        path
        for path in paths
        if len(path.stem) >= _MIN_STEM_LENGTH
        and _names_stem(text, path)
    ]
    if stems or not authors:
        return stems

    words = set(_AUTHOR.findall(text))
    return [path for path in paths if any(
        _names_author(path, word, text, question) for word in words)]


def _explicit_paths(text: str, paths: Sequence[Path]) -> list[Path]:
    """Resolve complete path and filename mentions in the question.

    Parameters
    ----------
    text: str
        Case-folded question with normalized path separators.
    paths: Sequence[pathlib.Path]
        Candidate repository paths, including known unavailable files.

    Returns
    -------
    list[pathlib.Path]
        Paths identified by nonoverlapping explicit mentions, retaining
        the original candidate order and all equally specific matches.

    Notes
    -----
    A complete repository-relative path can also occur at a directory
    boundary in a pasted path. An unqualified basename is matched only
    outside a path, so it cannot identify a file in a different folder.
    At one textual span, a full path (including a root-level file) takes
    precedence over basename aliases. A longer overlapping mention
    takes precedence over a shorter one, regardless of path order.
    Normalization is for matching only; original paths are returned.

    """

    selected = {
        path for _, _, candidates in _explicit_mentions(text, paths)
        for path in candidates
    }
    return [path for path in paths if path in selected]


def _explicit_mentions(
    text: str, paths: Sequence[Path],
) -> list[tuple[int, int, tuple[Path, ...]]]:
    """Keep distinct filename spans and their equally specific candidates.

    Parameters
    ----------
    text: str
        Normalized case-folded question, with POSIX separators.
    paths: Sequence[pathlib.Path]
        Known paths, including unavailable names.

    Returns
    -------
    list of tuple
        Start, end and ordered candidates for each accepted mention.

    """
    text = unicodedata.normalize("NFC", text)
    full_names: dict[str, set[Path]] = {}
    base_names: dict[str, set[Path]] = {}
    for path in paths:
        full = unicodedata.normalize("NFC", path.as_posix().casefold())
        base = unicodedata.normalize("NFC", path.name.casefold())
        full_names.setdefault(full, set()).add(path)
        base_names.setdefault(base, set()).add(path)

    # Full repository paths win over identical aliases at the same span.
    # Check every mention before choosing, rather than letting one named
    # path suppress a separately named file elsewhere in the question.
    mentions: dict[tuple[int, int], set[Path]] = {}
    for name, candidates in (base_names | full_names).items():
        if not name or name not in text:
            continue
        before = r"(?<![\w.-])" if name in full_names else r"(?<![\w./-])"
        after = r"(?![\w/-]|\.+[\w/-])"
        for match in re.finditer(before + re.escape(name) + after, text):
            mentions[match.span()] = candidates

    # A name may contain a space or other delimiter, so boundaries alone
    # cannot distinguish "John Doe.pdf" from "Doe.pdf". Select the
    # longest overlapping span without discarding independent mentions.
    accepted: list[tuple[int, int]] = []
    for start, end in sorted(mentions, key=lambda span: (
        span[0] - span[1], span[0],
    )):
        if any(start < right and left < end for left, right in accepted):
            continue
        accepted.append((start, end))
    return [
        (start, end, tuple(path for path in paths
                           if path in mentions[start, end]))
        for start, end in sorted(accepted)
    ]


def _names_stem(text: str, path: Path) -> bool:
    """Whether a question names a file by its stem.

    Parameters
    ----------
    text: str
        Case-folded question.
    path: pathlib.Path
        Candidate file.

    Returns
    -------
    bool
        True when the stem appears as a whole word and either looks like a
        file name (it contains a digit, ``_``, ``-``, or ``.``, as in
        ``smith2020`` or ``data_loader``), or is marked as one: in
        backticks, or followed by a noun for that kind of file. A document
        (``.pdf``, ``.md``, ...) takes a document noun ("the hinton paper",
        "the architecture document"), a notebook takes "notebook", and any
        other file takes "module" or "script" ("the project module").

    Notes
    -----
    A plain-word stem alone ("the project type", "the chat model") does
    not name ``project.py`` or ``chat.py``, and neither does a stem
    followed by "file" ("the configuration file" for
    ``configuration.md``, "the config file" for ``config.py``): such
    phrases usually describe something the question is about, and a
    wrong match would limit the search to one file.

    """

    stem = path.stem.casefold()
    if not _mentions(text, stem):
        return False
    if any(character.isdigit() or character in "_-." for character in stem):
        return True
    if re.search(rf"`{re.escape(stem)}`", text):
        return True
    suffix = path.suffix.casefold()
    if suffix in _DOCUMENT_SUFFIXES:
        markers = _WORDS.DOCUMENT_MARKERS
    elif suffix == ".ipynb":
        markers = _WORDS.NOTEBOOK_MARKERS
    else:
        markers = _WORDS.CODE_MARKERS
    return _marked_by_noun(
        text, rf"(?<![\w./-]){re.escape(stem)}(?![\w/-])", markers)


def _marked_by_noun(text: str, name: str, nouns: str) -> bool:
    """Whether the noun behind a word makes it the name of a file.

    Parameters
    ----------
    text: str
        Case-folded question.
    name: str
        Regular expression of the word.
    nouns: str
        Regular expression of the nouns.

    Returns
    -------
    bool
        True for "the review article", but not for "a review article", which
        can be one that is still to be written.

    """

    return any(
        not _WORDS.INDEFINITE.search(text[:match.start()])
        for match in re.finditer(rf"{name}\s+{nouns}", text)
    )


def _names_author(
    path: Path, word: str, text: str, question: str, authors: str = "",
) -> bool:
    """Whether a word of a question names a document by its author.

    The file name has to begin with the word (see ``_starts_stem``). An
    ordinary word can begin a file name too, so the question also has to use
    the word as a name: "How does memory decay?" does not name
    ``memory_2019.pdf``.

    Parameters
    ----------
    path: pathlib.Path
        The file. Code and notebooks are named after what they do, not after
        who wrote them, so none of them is ever named by an author.
    word: str
        A word that ``_AUTHOR`` finds in ``text``.
    text: str
        Case-folded question.
    question: str
        The question as typed, to see capitals.
    authors: str, optional
        Authors of the document, if they are known. Defaults to ``""``.

    Returns
    -------
    bool
        True when the word has digits ("lee25"); is a capitalized possessive
        ("Smith's", "SMITH's", "McDonald's"); or is followed, possibly
        after "'s" or "et al", by a document noun such as "paper",
        "article", or "study" ("smith paper", "smith's review",
        "lee et al. review"). If the file name has a number, as for a year,
        also when the word is one of the authors, or is written as a name
        ("What does Smith say?"). In small letters, an author counts only if
        the question has no capital letter at all. Document nouns are never
        authors: "What does the paper report?" does not name
        ``paper_a.pdf``. Neither are determiners and other small words, such
        as "our" in "our paper".

    """

    if (path.suffix.casefold() not in _DOCUMENT_SUFFIXES
            or not _starts_stem(path.stem, word)
            or re.fullmatch(_WORDS.DOCUMENT_MARKERS, word)):
        return False
    if any(character.isdigit() for character in word):
        return True
    question = unicodedata.normalize("NFC", question)
    name = rf"(?<![\w./-]){re.escape(word)}(?![\w/-]|\.+[\w/-])"
    # Inspect the original tokens instead of constructing a particular
    # spelling of the author name (for example, McDonald or SMITH).
    typed = [
        (match[0][0].isupper(), match["of"]) for match in re.finditer(
            rf"{name}(?P<of>{_WORDS.POSSESSIVE}(?!\w|\.\w))?", question,
            re.IGNORECASE)
    ]
    written = any(
        match["name"].casefold() == word and match["name"][0].isupper()
        for match in _WORDS.NAME.finditer(question)
    )
    if word in _WORDS.NO_NAMES and not written:
        return False
    if any(upper and of for upper, of in typed) or _marked_by_noun(
        text, rf"{name}(?:{_WORDS.POSSESSIVE}|{_WORDS.AND_OTHERS})?",
        rf"{_WORDS.DOCUMENT_NOUNS}(?!\w|\.\w)",
    ):
        return True
    return any(character.isdigit() for character in path.stem) and (
        written or word in _author_names(authors)
        and (question.islower() or any(upper for upper, _ in typed))
    )


def _starts_stem(stem: str, word: str) -> bool:
    """Whether a word starts an author-year stem.

    A name ends where the year starts ("smith" in smith2020) or at ``_``
    or ``-``; a name with its year ("lee25" in lee25networks) may be
    followed by anything.

    Parameters
    ----------
    stem: str
        Filename stem to compare.
    word: str
        Case-folded word to compare.

    Returns
    -------
    bool
        True when the word starts an author-year stem.

    """

    stem = unicodedata.normalize("NFC", stem.casefold())
    rest = stem[len(word):]
    return stem.startswith(word) and (
        word[-1].isdigit() or not rest or rest[0].isdigit()
        or rest[0] in "_-")


def _mentions(text: str, name: str) -> bool:
    """Whether ``text`` contains ``name`` as a whole word or file name.

    Parameters
    ----------
    text: str
        Text to analyze or transform.
    name: str
        Filename or project name to use.

    Returns
    -------
    bool
        True when ``text`` contains ``name`` as a whole word or file name.

    """

    return bool(
        re.search(
            rf"(?<![\w./-]){re.escape(name)}(?![\w/-]|\.+[\w/-])",
            text,
        )
    )


def dominant_path(
    ranked: Sequence[HybridResult], candidates: list[Path] | None = None
) -> Path | None:
    """Return the file that dominates a ranking.

    Parameters
    ----------
    ranked: Sequence[HybridResult]
        Fused search results to weigh, best first.
    candidates: list[pathlib.Path] | None, optional
        Only these files may be chosen; None allows any. Defaults to
        ``None``.

    Returns
    -------
    pathlib.Path | None
        The file with the highest summed fusion score, or None when no
        result belongs to an allowed file.

    """

    scores: dict[Path, float] = {}
    for result in ranked:
        path = result.chunk.path
        if candidates is None or path in candidates:
            scores[path] = scores.get(path, 0.0) + result.score
    if not scores:
        return None

    return max(scores, key=lambda path: scores[path])


def _fit(
    target: Sequence[Chunk],
    ranked: Sequence[HybridResult],
    max_tokens: int,
    *,
    path: Path,
    functions: tuple[str, ...],
    reason: DocumentReason,
) -> DocumentSelection:
    """Keep the whole target, or its most relevant chunks within budget.

    Parameters
    ----------
    target: Sequence[Chunk]
        Every chunk of the chosen document or function, in source order.
    ranked: Sequence[HybridResult]
        Fused search results, best first; they decide which chunks to keep
        when the target exceeds the budget.
    max_tokens: int
        Evidence budget in estimated tokens.
    path: pathlib.Path
        File that holds the target.
    functions: tuple[str, ...]
        Functions read, or empty for a whole file.
    reason: "named_function" | "named_file" | "search"
        Why the target was chosen.

    Returns
    -------
    DocumentSelection
        Selected chunks in source order. Over budget, chunks are taken in
        ranking order (unranked chunks last), and a chunk that does not fit
        is skipped while smaller later ones may still fit.

    Raises
    ------
    ValueError
        If chunks refer to a different file or an identifier refers to
        conflicting chunk records.

    Notes
    -----
    Repeated identical chunk identifiers are counted only once. Valid
    persistent indexes already require unique identifiers.

    """

    unique: dict[str, Chunk] = {}
    for chunk in target:
        if chunk.path != path:
            raise ValueError("Document chunks must belong to one file.")
        previous = unique.get(chunk.identifier)
        if previous is not None and previous != chunk:
            raise ValueError("Conflicting chunks share an identifier.")
        unique.setdefault(chunk.identifier, chunk)

    target = sorted(
        unique.values(),
        key=lambda chunk: (chunk.start_line, chunk.end_line),
    )
    sizes = {chunk.identifier: estimate_tokens(chunk.text) for chunk in target}
    chosen: set[str] = set(sizes)
    if sum(sizes.values()) > max_tokens:
        # Most relevant first; chunks the ranking missed come last.
        order = list(
            dict.fromkeys(
                [
                    result.chunk.identifier
                    for result in ranked
                    if result.chunk.identifier in sizes
                ]
                + [chunk.identifier for chunk in target]
            )
        )
        chosen = set()
        used = 0
        for identifier in order:
            if used + sizes[identifier] <= max_tokens:
                chosen.add(identifier)
                used += sizes[identifier]

    selected = tuple(chunk for chunk in target if chunk.identifier in chosen)
    return DocumentSelection(
        path=path,
        functions=functions,
        reason=reason,
        chunks=selected,
        total_chunks=len(target),
        estimated_tokens=sum(sizes[chunk.identifier] for chunk in selected),
        complete=len(selected) == len(target),
    )
