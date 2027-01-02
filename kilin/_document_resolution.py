"""Resolve documentary operands before granting access to source evidence.

Resolution is a language-level decision, not a filesystem permission.
Only positive decisions become source scopes. Missing or ambiguous
operands are never represented by an unrestricted empty list.

Key Features
------------
- Independent filename mentions and description alternatives.
- Explicit comparison operands and linked conversational antecedents.
- The documents that the last answer cites, for a follow-up to a search that
  named none, and for "Do they agree?". A single one can be enough alone.
- Documents that a request names by their kind: "the letter", "the two
  studies".
- Explicit whole-project wording and a router fallback for unanchored
  follow-ups.
- Files that a request names, for an answer that would search nothing.
- JSON-safe diagnostic and successful operand records.

Module Structure
----------------
- ``has_document_antecedent``: whether a request points back to a document.
- ``is_output_revision``: whether a request only revises the last answer.
- ``DocumentResolution``: typed outcome of a documentary request.
- ``DocumentResolutionError``: a request that gives no source scope.
- ``recorded_operands``: validate saved antecedent metadata.
- ``NamedFiles``, ``named_files``: what a request does with the files that it
  names.
- ``files_to_read``: those that its answer needs, after a question to the user
  if this is not clear.
- ``role_notice``: tell the user which of them were not read because of their
  roles.
- ``change_notice``: tell the user which files have changed since an answer
  cited them.
- ``scope_notice``: tell the user whether only the document of an earlier
  answer was searched, or all files, if this is not clear.
- ``resolve_documents``: shared deterministic selection and router fallback.
- ``with_documents_by_kind``: the same for a search, with the documents that
  the request names by their kind.

Examples
--------
>>> from pathlib import Path
>>> decision = DocumentResolution("restricted", (Path("paper.pdf"),))
>>> decision.scope().mode
'restricted'
>>> recorded_operands(decision.record())[0].as_posix()
'paper.pdf'

"""

from __future__ import annotations

from collections.abc import (
    Callable, Collection, Iterable, Mapping, Sequence,
)
from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import TYPE_CHECKING, Final, Literal, NamedTuple
import unicodedata

from kilin._citation_text import cited_numbers
from kilin.languages import MESSAGES, counted
from kilin._paths import relative_posix_path
from kilin.retrievals.document_reading import (
    _AUTHOR, _MIN_STEM_LENGTH, _explicit_mentions, _names_author, _names_stem,
)
from kilin.retrievals.source_descriptions import (
    NO_PAPER, _description_mentions, _resolve_candidates, _tokens,
)
from kilin.retrievals.source_coverage import asks_for_all_sources
from kilin.source_views import SourceScope, SourceViewConflict
from kilin.topic_turns import _stem

_COMMON: Final = MESSAGES.common_words
_NAMES: Final = MESSAGES.document_names
_NUMBERS: Final = MESSAGES.number_words
_ROUTING: Final = MESSAGES.routing
_USE: Final = MESSAGES.document_use
_WORDS: Final = MESSAGES.document_choice
_TEXTS: Final = MESSAGES.incomplete_answers

# The title of a document stands in its first characters.
_BEGINNING: Final[int] = 400
# A document is about what stands in this part of its passages.
_ABOUT_IT: Final[float] = 0.1
# These tell nothing of a subject: "the whole paper", "the study on it".
_NO_SUBJECT: Final[frozenset[str]] = (
    _NAMES.SMALL_WORDS | _NAMES.IGNORED | _NAMES.OLDEST | _NAMES.NEWEST)

if TYPE_CHECKING:
    from kilin.chunking import Chunk
    from kilin.tools._contract import EarlierTurn, ToolRequest

__all__ = []

# The list that the app adds below a message with attached files.
ATTACHED_FILES: Final[re.Pattern[str]] = re.compile(
    r"\n\nAttached files:\n(?:- [^\n]+(?:\n|$))+$")

_Status = Literal[
    "project", "restricted", "preferred", "ambiguous", "unresolved",
    "unavailable", "output_only",
]

# Unknown document filenames are a positive signal of an unresolved
# operand, not license to search everything. Code prose can mention file
# names that are not sources, so only document extensions are used here.
_FILE = re.compile(
    r"(?<![\w./-])[\w./-]+\.(?:pdf|docx?|odt|rtf|tex|md|txt|bib|ipynb)"
    r"(?:[\w/-]+|\.+[\w/-]+)*(?![\w/-])", re.I,
)
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
# "Lee25" names a paper also in lowercase.
_NAME_WITH_YEAR = re.compile(r"[^\W\d_]{2,}\d\d")


def has_document_antecedent(question: str) -> bool:
    """Identify explicit back-references independently of the router.

    Parameters
    ----------
    question: str
        Original request, before any conversational query expansion.

    Returns
    -------
    bool
        True when wording requires considering an earlier document,
        rather than merely containing a topical pronoun.

    """
    return bool(_WORDS.RESULT_BACK.search(question)
                or _WORDS.ORPHAN_BACK.search(question)
                or (_WORDS.COMPARISON.search(question)
                    and _WORDS.COMPARE_BACK.search(question)))


def is_output_revision(question: str) -> bool:
    """Identify a standalone revision of the prior response.

    Parameters
    ----------
    question: str
        Original request, before any conversational query expansion.

    Returns
    -------
    bool
        True for an output revision without a new filename operand.

    """
    match = _WORDS.REVISION.search(question)
    return bool(match and not _FILE.search(question)
                and not question[match.end():].strip(" .!?"))


def _asks_for_project(text: str) -> bool:
    """Identify explicit whole-project wording that the request concerns.

    Parameters
    ----------
    text: str
        Normalized request wording.

    Returns
    -------
    bool
        True for "the project evidence" or "summarize this collection",
        not for a locative "one paper in this collection".

    """
    return any(not _WORDS.LOCATIVE.search(text[:match.start()])
               for match in _WORDS.PROJECT.finditer(text))


@dataclass(frozen=True, slots=True)
class DocumentResolution:
    """One documentary interpretation, independent of evidence access.

    Attributes
    ----------
    status: _Status
        Explicit project/restricted/preferred scope, negative resolution,
        or historical/output-only operation.
    paths: tuple[pathlib.Path, ...]
        Ordered anchors, or alternatives for a negative decision.
    reason: str
        Human-readable explanation.
    antecedents: tuple[int, ...]
        Earlier turn numbers used to establish the operands.
    mentions: tuple[str, ...]
        Accepted normalized mention spellings for diagnostics.
    alone: DocumentResolution | None
        The same with the document of an earlier answer alone, if the question
        points back to it, or if the router says so, and if it asks for no
        other one. Nobody has named it, so the answer can also stand
        elsewhere. A search that answers the question first asks a model
        whether this document is enough.
    enough: bool | None
        What the model said. None if it was not asked, or was not clear.

    """

    status: _Status
    paths: tuple[Path, ...] = ()
    reason: str = ""
    antecedents: tuple[int, ...] = ()
    mentions: tuple[str, ...] = ()
    alone: DocumentResolution | None = None
    enough: bool | None = None

    @property
    def resolved(self) -> bool:
        """Whether the decision can authorize a documentary scope."""
        return self.status in ("project", "restricted", "preferred")

    def used(self) -> DocumentResolution:
        """Return the decision that the search follows.

        Returns
        -------
        DocumentResolution
            ``alone`` if it is enough, otherwise this one.

        """
        return self.alone if self.alone and self.enough else self

    def scope(self) -> SourceScope:
        """Return a positive scope; never widen a negative decision.

        Returns
        -------
        SourceScope
            The whole project, or the documents of the decision.

        Raises
        ------
        DocumentResolutionError
            If the decision is negative.

        """
        if not self.resolved:
            raise DocumentResolutionError(self)
        return SourceScope(self.status, self.paths)

    def message(self) -> str:
        """Return a deterministic request for clarification or recovery.

        Returns
        -------
        str
            What is unclear or missing, and what the user can do about it.

        """
        names = ", ".join(path.as_posix() for path in self.paths)
        if self.status == "unavailable":
            return f"{self.reason} {_TEXTS.SELECT_SOURCE}"
        if self.status == "ambiguous":
            text = f"{self.reason} {_TEXTS.NAME_ONE}"
            if names:
                text += f" {_TEXTS.POSSIBLE_FILES.format(names=names)}"
            return text
        if self.status == "output_only":
            return _TEXTS.ABOUT_THE_ANSWER
        if self.reason == _TEXTS.NO_DOCUMENTS_YET:
            return self.reason
        return f"{self.reason} {_TEXTS.NAME_DOCUMENTS}"

    def record(
        self, *, revision: int | None = None,
        index_generation: str | None = None,
    ) -> dict[str, object]:
        """Serialize the decision without granting future source access.

        Parameters
        ----------
        revision: int | None, optional
            Accepted semantic manifest revision.
        index_generation: str | None, optional
            Index generation captured for this operation.

        Returns
        -------
        dict[str, object]
            JSON-safe diagnostics and exact operand identities. They are those
            of the question, also if a single document was enough for it: a
            later question can need the others again.

        """
        value: dict[str, object] = {
            "status": self.status,
            "paths": [path.as_posix() for path in self.paths],
            "reason": self.reason,
            "antecedents": list(self.antecedents),
            "mentions": list(self.mentions),
            "semantic_revision": revision,
            "index_generation": index_generation,
        }
        if self.alone and self.enough is not None:
            value["alone"] = {
                "paths": [path.as_posix() for path in self.alone.paths],
                "reason": self.alone.reason,
                "enough": self.enough,
            }
        return value


class DocumentResolutionError(SourceViewConflict):
    """A documentary decision cannot be turned into an authorized view."""

    def __init__(self, decision: DocumentResolution) -> None:
        """Attach the negative resolution to a source-view conflict.

        Parameters
        ----------
        decision: DocumentResolution
            Interpretation that cannot authorize a documentary scope.

        """

        self.decision = decision
        super().__init__(decision.message())


def recorded_operands(
    value: object, statuses: Sequence[str] = ("restricted",),
) -> tuple[Path, ...]:
    """Accept only successful, exact, portable saved operand identities.

    Parameters
    ----------
    value: object
        Optional JSON-safe saved resolution. It is not access authority.
    statuses: Sequence[str], optional
        The decisions whose operands are accepted. Defaults to those that
        permitted nothing else.

    Returns
    -------
    tuple[pathlib.Path, ...]
        Valid named operands, or empty for a missing or invalid record.

    """
    if not isinstance(value, Mapping) or value.get("status") not in statuses:
        return ()
    paths = value.get("paths")
    if not isinstance(paths, list) or not paths or any(
        not isinstance(path, str)
        or not relative_posix_path(path, portable=True) for path in paths
    ):
        return ()
    if len(set(paths)) != len(paths):
        return ()
    return tuple(Path(path) for path in paths)


def _unique(paths: Sequence[Path]) -> tuple[Path, ...]:
    """Preserve exact path spelling and first occurrence order.

    Parameters
    ----------
    paths: Sequence[pathlib.Path]
        Operand identities, potentially repeated across mentions.

    Returns
    -------
    tuple[pathlib.Path, ...]
        Distinct paths in first occurrence order.

    """
    return tuple(dict.fromkeys(paths))


def _normalize(question: str) -> str:
    """Normalize only text used for matching, not source identity.

    Parameters
    ----------
    question: str
        User wording or a filename spelling to compare.

    Returns
    -------
    str
        NFC-normalized case-folded text with POSIX separators.

    """
    return unicodedata.normalize("NFC", question.replace("\\", "/").casefold())


def _names_document(question: str, phrase: str) -> bool:
    """Tell whether a description names one document, although none fits it.

    Parameters
    ----------
    question: str
        Actual request, with its capital letters.
    phrase: str
        Normalized description.

    Returns
    -------
    bool
        True for a year or a name, which has a capital letter or a year of
        its own: "the 2017 paper", "the Miller paper", "the lee25 paper".
        "The ablation study" and "the full paper" can be a part of a
        document or the only one.

    """
    return _YEAR.search(phrase) is not None or any(
        match[0].casefold() == phrase and any(
            word[0].isupper() or _NAME_WITH_YEAR.match(word)
            for word in _NAMES.JOINING.split(match["words"])[-1].split())
        for match in _NAMES.DESCRIPTION.finditer(
            unicodedata.normalize("NFC", question))
    )


class _Mention(NamedTuple):
    """Words of a request that name or describe a document.

    Attributes
    ----------
    start: int
        Where the words begin in the normalized request.
    end: int
        Where they end.
    paths: tuple[pathlib.Path, ...]
        The documents that they can mean. None of them fits if it is empty.
    described: bool
        Whether they describe the document ("the 2017 paper") instead of
        naming it. Defaults to ``False``.

    """

    start: int
    end: int
    paths: tuple[Path, ...] = ()
    described: bool = False


def _mentions(
    question: str, known: Sequence[Path],
    cards: Mapping[Path, Mapping[str, str]], authors: bool,
) -> tuple[str, list[_Mention]]:
    """Collect independently matched spans without flattening ambiguity.

    Parameters
    ----------
    question: str
        Actual request, not the expanded retrieval text.
    known: Sequence[pathlib.Path]
        Current and known inactive source identities.
    cards: Mapping[pathlib.Path, Mapping[str, str]]
        Accepted source-identifying metadata.
    authors: bool
        Permit author-prefix inference for documentary requests.

    Returns
    -------
    tuple[str, list[_Mention]]
        Normalized wording and the mentions in their order. An unmatched
        explicit operand has no paths.

    """
    text = _normalize(question)
    output = _WORDS.OUTPUT_CLAUSE.search(text)
    if output:
        text = text[:output.start()]
    mentions = [_Mention(*item) for item in _explicit_mentions(text, known)]

    def overlaps(a: int, b: int) -> bool:
        """Whether a stronger accepted mention already occupies a span.

        Parameters
        ----------
        a: int
            Inclusive start of the candidate mention.
        b: int
            Exclusive end of the candidate mention.

        Returns
        -------
        bool
            Whether it intersects an accepted span.

        """
        return any(a < item.end and item.start < b for item in mentions)

    # Recognize document descriptions before weaker stem/author inference,
    # but those that fit no source at the end, because the name in them can
    # be that of a file: "the Smith paper" is smith2020.pdf.
    unknown = []
    for a, b, paths in sorted(
        _description_mentions(text, cards),
        key=lambda item: (item[0] - item[1], item[0]),
    ):
        phrase = text[a:b]
        # "The BRAPH software" is rather a topic than one of the papers
        # about it.
        if overlaps(a, b) or (
            len(paths) != 1 and _WORDS.TOPIC_NOUN.search(phrase)
            and not _WORDS.WHICH_ONE.search(phrase)
        ):
            continue
        if paths:
            mentions.append(_Mention(a, b, paths, described=True))
        elif _names_document(question, phrase):
            unknown.append(_Mention(a, b, described=True))
    stems: dict[tuple[int, int], list[Path]] = {}
    for path in known:
        stem = _normalize(path.stem)
        if len(stem) < _MIN_STEM_LENGTH or not _names_stem(text, path):
            continue
        pattern = rf"(?<![\w./-]){re.escape(stem)}(?![\w/-]|\.+[\w/-])"
        for match in re.finditer(pattern, text):
            if not overlaps(*match.span()):
                stems.setdefault(match.span(), []).append(path)
    for (a, b), paths in sorted(
        stems.items(), key=lambda item: (item[0][0] - item[0][1], item[0][0])
    ):
        if not overlaps(a, b):
            mentions.append(_Mention(a, b, tuple(paths)))
    if authors:
        by_word: dict[str, tuple[Path, ...]] = {}
        for match in _AUTHOR.finditer(text):
            if overlaps(*match.span()):
                continue
            word = match[0]
            if word not in by_word:
                by_word[word] = tuple(path for path in known if _names_author(
                    path, word, text, question,
                    cards.get(path, {}).get("authors", "")))
            if by_word[word]:
                end = _NAMES.AFTER_NAME.match(text, match.end()).end()
                mentions.append(_Mention(match.start(), end, by_word[word]))
    mentions += [item for item in unknown if not overlaps(*item[:2])]
    for match in _FILE.finditer(text):
        if (overlaps(*match.span())
                or _WORDS.ABSENT.search(text[:match.start()])):
            continue
        mentions.append(_Mention(*match.span()))
    mentions.sort(key=lambda item: item[:2])
    # An unknown file counts only if the request asks to read it: "Which
    # function writes report.pdf?" does not. An unknown paper that others
    # cite need not be there either.
    return text, [
        item for item, use in zip(mentions, _uses(text, mentions), strict=True)
        if use != "left out" and (
            item.paths or use == "read" or item.described and not use)
    ]


def _with_signs(text: str, mentions: Sequence[_Mention]) -> str:
    """Put a sign in the place of each document that a request names.

    Parameters
    ----------
    text: str
        Normalized request.
    mentions: Sequence[_Mention]
        The documents, in their order.

    Returns
    -------
    str
        The request with ``THE_DOCUMENT`` instead of names and descriptions.

    """
    end, parts = 0, []
    for item in mentions:
        parts += [text[end:item.start], _USE.THE_DOCUMENT]
        end = item.end
    return "".join((*parts, text[end:]))


def _uses(text: str, mentions: Sequence[_Mention]) -> list[str]:
    """Tell what a request does with the documents that it names.

    Parameters
    ----------
    text: str
        Normalized request.
    mentions: Sequence[_Mention]
        The documents, in their order.

    Returns
    -------
    list[str]
        For each document, ``read`` if the request asks for what is in it,
        ``used`` if it asks for those who cite or use it ("Which papers cite
        A?"), ``new`` if it is still to be written ("Write a README.md"),
        ``left out`` as in "all papers except A", or empty if its words do
        not tell.

    """
    sign = _USE.THE_DOCUMENT
    text = _with_signs(text, mentions)
    given = _USE.TEXT_FOLLOWS.search(text)
    asked = text.count(sign, 0, given.end()) if given else len(mentions)
    uses: list[str] = []
    told: list[int] = []
    for sentence in _USE.SENTENCE.findall(text):
        found = [""] * sentence.count(sign)
        tells = _ROUTING.TELLS.match(sentence.lstrip()) is not None
        only_named = (_USE.HANDLES_FILES.search(sentence)
                      or _USE.QUOTED.search(sentence)) is not None
        if not tells and _WORDS.BACK.search(sentence):
            # "We have report.pdf. Summarize it."
            for number in told:
                uses[number] = uses[number] or "read"
        if not only_named:
            told += range(len(uses), len(uses) + len(found))
        # A later one of these counts more.
        for use, pattern, applies in (
            ("read", _USE.READS,
             not tells and not only_named and len(uses) < asked),
            ("used", _USE.USED_BY, _USE.ASKS.search(sentence)),
            ("new", _USE.NEW, True),
            ("left out", _USE.LEFT_OUT, True),
        ):
            for match in pattern.finditer(sentence) if applies else ():
                for number in range(sentence.count(sign, 0, match.start()),
                                    sentence.count(sign, 0, match.end())):
                    found[number] = use
        uses += found
    return uses


class NamedFiles(NamedTuple):
    """Files that a request names, by what it does with them.

    Attributes
    ----------
    asked: tuple[pathlib.Path, ...]
        It asks for what is in them. Defaults to none.
    doubtful: tuple[pathlib.Path, ...]
        Its words do not tell whether they are needed. Defaults to none.

    """

    asked: tuple[Path, ...] = ()
    doubtful: tuple[Path, ...] = ()


def named_files(
    question: str, known: Sequence[Path], *,
    cards: Mapping[Path, Mapping[str, str]] | None = None,
    authors: bool = True, others: bool = True,
) -> NamedFiles:
    """Tell which files a request names, and whether it wants them read.

    A file that is attached to the request is always wanted.

    Parameters
    ----------
    question: str
        Request as typed.
    known: Sequence[pathlib.Path]
        The files that it can mean.
    cards: Mapping[pathlib.Path, Mapping[str, str]] | None, optional
        Accepted identifying metadata. With them, a description such as "the
        2017 paper" counts as well. Defaults to ``None``.
    authors: bool, optional
        Whether "Smith's paper" names a file, too. Defaults to ``True``.
    others: bool, optional
        Whether the request can be about files that use the named one: "Which
        papers cite A?" does not need A. If not, it is in doubt: "What would a
        poet say about A?" Defaults to ``True``.

    Returns
    -------
    NamedFiles
        The files, each once and in the order of the request. Those that it
        leaves out ("without A") or that are still to be written ("Write an
        A") are not among them. Neither are names inside a quotation. If the
        request brings a text ("Correct this sentence: ..."), each file is in
        doubt.

    """

    if attached := ATTACHED_FILES.search(question):
        named = named_files(question[:attached.start()], known, cards=cards,
                            authors=authors, others=others)
        there = [path for item in _mentions(attached[0], known, {}, False)[1]
                 for path in item.paths]
        return NamedFiles(_unique((*named.asked, *there)), tuple(
            path for path in named.doubtful if path not in there))
    text, mentions = _mentions(question, known, cards or {}, authors)
    named = iter(zip(mentions, _uses(text, mentions), strict=True))
    text = _with_signs(text, mentions)
    quoted = [match.span() for match in _USE.QUOTATION.finditer(text)
              if _USE.QUOTED.match(text, match.start())]
    # Behind a line that ends without a colon, the request itself goes on.
    follows = _USE.TEXT_FOLLOWS.search(text)
    brings = follows is not None and follows[0].rstrip().endswith(":")
    doubt = ("",) if others else ("", "used")
    asked: list[Path] = []
    doubtful: list[Path] = []
    for sentence in _USE.SENTENCE.finditer(text):
        found = [
            (item.paths, use) for item, use, place in (
                (*next(named), sentence.start() + sign.start())
                for sign in re.finditer(_USE.THE_DOCUMENT, sentence[0]))
            if not any(begin <= place < end for begin, end in quoted)]
        # A request for what is in one file is about the others beside it:
        # "Combine A with the figures of B." One that brings a text can do
        # without the file ("Shorten this sentence about A: ..."), or not
        # ("Do the following: read A").
        reads = not brings and any(use == "read" for _, use in found)
        for paths, use in found:
            if use == "read" or use in doubt:
                (asked if reads else doubtful).extend(paths)
    return NamedFiles(_unique(asked), tuple(
        path for path in _unique(doubtful) if path not in asked))


def _listed(names: Iterable[str], word: str = _COMMON.AND) -> str:
    """Write some names in a sentence.

    Parameters
    ----------
    names: Iterable[str]
        At least one name.
    word: str, optional
        What stands in front of the last one. Defaults to "and".

    Returns
    -------
    str
        "A", "A and B" or "A, B and C".

    """

    *first, last = names
    return f" {word} ".join(filter(None, (", ".join(first), last)))


def files_to_read(
    named: NamedFiles,
    choose: Callable[[str, tuple[str, ...]], int | None] | None,
) -> tuple[Path, ...]:
    """Return the files that an answer needs, and ask the user in doubt.

    Parameters
    ----------
    named: NamedFiles
        What the request does with the files that it names.
    choose: Callable[[str, tuple[str, ...]], int | None] | None
        ``choose(question, options)`` shows the user some options and returns
        the index of the chosen one. None if nobody can be asked.

    Returns
    -------
    tuple[pathlib.Path, ...]
        What the request asks for, and what is in doubt unless the user wants
        an answer without it. A file too many is seen in the answer, but one
        that is missing would be invented.

    """

    if named.doubtful and choose is not None and choose(
        _TEXTS.READ_FILES.format(names=_listed(
            path.as_posix() for path in named.doubtful)),
        (counted(len(named.doubtful), _TEXTS.READ_THEM), _TEXTS.JUST_ANSWER),
    ) == 1:
        return named.asked
    return (*named.asked, *named.doubtful)


def role_notice(paths: Sequence[Path], roles: Sequence[str]) -> str:
    """Tell the user which files were not read because of their roles.

    Parameters
    ----------
    paths: Sequence[pathlib.Path]
        The files.
    roles: Sequence[str]
        The roles that the kind of request reads.

    Returns
    -------
    str
        One sentence, in Markdown. Empty if there are no such files.

    """

    return counted(
        len(paths), _TEXTS.NOT_READ,
        names=_listed(f"`{path.as_posix()}`" for path in paths),
        roles=_listed((f"`{role}`" for role in roles), _COMMON.OR),
    ) if paths else ""


def change_notice(paths: Sequence[Path]) -> str:
    """Tell the user which files have changed since an answer cited them.

    Parameters
    ----------
    paths: Sequence[pathlib.Path]
        The files.

    Returns
    -------
    str
        One sentence, in Markdown. Empty if there are no such files.

    """

    return counted(
        len(paths), _TEXTS.CHANGED_SINCE,
        names=_listed(f"`{path.as_posix()}`" for path in paths),
    ) if paths else ""


def _goes_on(question: str) -> bool:
    """Tell whether a question speaks of the document of the last answer.

    Parameters
    ----------
    question: str
        A question that the router relates to this answer.

    Returns
    -------
    bool
        True for "Who paid for the work?", "And the costs?" and "What did they
        measure?", but not for "How much flour does a loaf need?".

    """

    return bool(_WORDS.GOES_ON.search(question)
                or _WORDS.SEVERAL_BACK.search(question))


def scope_notice(
    record: object, question: str, answer: str, cited: Collection[str],
) -> str:
    """Tell the user that other files were searched than one may expect.

    Without this line, "Who funded it?" can be answered from another study as
    if it were the one that was asked about. Or it has no answer, although one
    stands in a file that was not searched.

    Parameters
    ----------
    record: object
        Saved decision of the answer, from ``DocumentResolution.record``.
    question: str
        The question.
    answer: str
        The answer, without thinking.
    cited: Collection[str]
        Paths of the documents that the answer cites.

    Returns
    -------
    str
        What was searched, in Markdown. Empty if no document was tried alone.
        If it was enough, only for an answer that begins with what is not
        stated. If it was not, only for an answer that does not cite it, and
        not if only the router related the question to it, because then it can
        stand alone ("How much flour does a loaf need?").

    """

    alone = record.get("alone") if isinstance(record, Mapping) else None
    if not alone:
        return ""
    if alone["enough"]:
        # Two sentences, because small models repeat the question first. What
        # is missing further down is a detail.
        begins = "".join(_USE.SENTENCE.findall(answer)[:2])
        if not MESSAGES.chats.NOT_STATED.search(begins):
            return ""
        texts = _TEXTS.ONLY_SEARCHED
    else:
        if not set(cited).isdisjoint(alone["paths"]) or (
                record["status"] == "project" and not _goes_on(question)):
            return ""
        texts = _TEXTS.NOT_ENOUGH
    return counted(
        len(alone["paths"]), texts,
        names=_listed(f"`{path}`" for path in alone["paths"]),
        reason=alone["reason"])


def _references(
    text: str, mentions: Sequence[_Mention],
) -> list[_Mention]:
    """Find words such as "it" that stand for a document of the request.

    Parameters
    ----------
    text: str
        Normalized request.
    mentions: Sequence[_Mention]
        The documents that it names, in their order.

    Returns
    -------
    list[_Mention]
        Their places, without files. In "Read A and compare it with B", "it"
        is A, but not in "Compare A with it". If the request names no
        document, these are the words for one of an earlier turn.

    """
    if not mentions:
        return [_Mention(*match.span())
                for match in _WORDS.BACK.finditer(text)]
    found = []
    steps = [*_USE.NEXT_STEP.finditer(text, mentions[0].end)]
    ends = [*(step.start() for step in steps[1:]), len(text)]
    for step, end in zip(steps, ends, strict=False):
        # A second one can be another document: "Compare it with that paper".
        found += [
            _Mention(*match.span())
            for match in _USE.IT.finditer(text, step.end(), end)
            if all(match.end() <= item.start or item.end <= match.start()
                   for item in mentions)
        ][:1]
    return found


def _needs_others(
    text: str, mentions: Sequence[_Mention], set_back: bool, single: bool,
) -> bool:
    """Tell whether a request needs more than the documents it is about.

    Parameters
    ----------
    text: str
        Normalized request.
    mentions: Sequence[_Mention]
        The documents that it names, in their order.
    set_back: bool
        Whether it is about "both papers" of an earlier turn.
    single: bool
        Whether it is about one document.

    Returns
    -------
    bool
        True for "Do our results agree with A?", "Which papers support A?"
        and "Write a test in the style of A", but not for "Which papers are
        cited in A?" and "Read A and list the functions".

    """
    sign = _USE.THE_DOCUMENT
    text = _with_signs(
        text, sorted((*mentions, *_references(text, mentions))))
    if set_back:
        text = _WORDS.SET_BACK.sub(sign, text)
    if single and _USE.BOTH.search(text):
        return True
    models, new = (
        sum(match[0].count(sign) for match in words.finditer(text))
        for words in (_USE.FORM, _USE.NEW))
    if (models and models + new == text.count(sign)
            and _USE.MAKES.search(text)):
        # "Write a test in the style of A": what is tested is in others.
        return True
    steps = _USE.NEXT_STEP.split(text)
    named = next((n for n, step in enumerate(steps) if sign in step), 0)
    # Not in "Which function reads the data? Use A."
    before = not _USE.ONLY_NAMED.match(steps[named])
    asked = False
    for number, step in enumerate(steps):
        step = _USE.RELATES.sub("", step)
        near = sign in step or before and number < named
        if near and _USE.SEVERAL.search(step) and not _USE.PLACE.search(step):
            return True
        if not _USE.TOLD.search(step) and (
                _USE.OTHERS.search(step)
                or (near or asked) and _USE.OURS.search(step)
                or near and _USE.BESIDE.search(step)):
            return True
        asked = asked or bool(near and _USE.ASKS.match(step)
                              and not _USE.ONLY_NAMED.match(step))
    return False


def _antecedent(
    request: ToolRequest, known: Sequence[Path],
    cards: Mapping[Path, Mapping[str, str]], authors: bool,
    *, allow_set: bool = False, comparison: bool = False,
    first: bool = False,
) -> DocumentResolution:
    """Resolve the nearest linked documentary antecedent before fallback.

    Parameters
    ----------
    request: ToolRequest
        Request including its eligible earlier turns.
    known: Sequence[pathlib.Path]
        Current and known inactive source identities.
    cards: Mapping[pathlib.Path, Mapping[str, str]]
        Accepted document-identifying metadata.
    authors: bool
        Whether author-prefix inference is enabled.
    allow_set: bool, optional
        Accept several documents, if the earlier turn saved them as its
        operands. Otherwise they can be alternatives or incidental evidence.
        Defaults to ``False``.
    comparison: bool, optional
        The request refers to an earlier comparison. Turns that asked for
        a comparison precede nearer turns about one of its documents.
        Defaults to ``False``.
    first: bool, optional
        With ``comparison``, take the earliest such turn ("our first
        comparison") instead of the nearest. Defaults to ``False``.

    Returns
    -------
    DocumentResolution
        Historical operand identities or a negative decision, without
        granting permission to read those paths.

    """
    linked = [turn for turn in request.earlier if turn.linked]
    turns = linked or list(request.earlier[:1])
    if comparison:
        compared = [turn for turn in turns
                    if _WORDS.COMPARISON.search(_normalize(turn.question))]
        if compared:
            turns = compared[::-1] if first else compared
    for turn in turns:
        recorded = getattr(turn, "source_resolution", None)
        if recorded is not None:
            saved = recorded_operands(recorded)
            if saved:
                paths = saved
            else:
                # A non-documentary or failed recorded operation cannot
                # establish a new documentary focus.
                continue
        else:
            universe = _unique((*known, *turn.paths))
            _, matches = _mentions(turn.question, universe, cards, authors)
            has_match = any(item.paths for item in matches)
            if any(not item.paths and (has_match or not item.described)
                   for item in matches):
                return DocumentResolution(
                    "unresolved", reason=_TEXTS.UNKNOWN_DOCUMENT.format(
                        number=turn.number), antecedents=(turn.number,),
                )
            if has_match:
                paths = _unique(tuple(
                    path for item in matches for path in item.paths))
            else:
                paths = _unique(turn.paths)
        if not paths:
            continue
        if len(paths) != 1 and not (allow_set and recorded is not None):
            return DocumentResolution(
                "ambiguous", paths, _TEXTS.SEVERAL_DOCUMENTS.format(
                    number=turn.number), (turn.number,),
            )
        reason = (_TEXTS.NAMED_EARLIER if recorded is not None or matches
                  else _TEXTS.DISCUSSED_EARLIER).format(number=turn.number)
        return DocumentResolution(
            "restricted", paths, reason, (turn.number,),
        )
    return DocumentResolution(
        "unresolved", reason=_TEXTS.NO_EARLIER_DOCUMENT
    )


def _cited_by(turn: EarlierTurn) -> tuple[Path, ...]:
    """Return the documents that an earlier answer cites.

    Parameters
    ----------
    turn: EarlierTurn
        Turn with its answer and the passages that the answer could use.

    Returns
    -------
    tuple[pathlib.Path, ...]
        The documents, in the order of the passages. Empty without a citation
        of one of them.

    """
    cited = cited_numbers(turn.answer)
    return _unique([
        path for path, number in zip(turn.paths, turn.citations, strict=False)
        if number in cited
    ])


def _without_names(
    request: ToolRequest, documents: Sequence[Path],
) -> DocumentResolution:
    """Tell what "it" or "they" are if no related turn names a document.

    Parameters
    ----------
    request: ToolRequest
        Request including its eligible earlier turns.
    documents: Sequence[pathlib.Path]
        The documents that belong to no other file, if they are known.

    Returns
    -------
    DocumentResolution
        ``restricted`` to the only document of the project. If it has
        several, ``preferred`` with those that the last answer cites, or with
        the one of all its passages. ``project`` if it cites nothing and had
        passages of several. Turns without documents are passed over.
        ``unresolved`` if nothing was discussed before, or if the last
        request was refused itself: its document is still unknown.

    """
    turns = sorted(request.earlier, key=lambda turn: not turn.linked)
    records = [turn.source_resolution
               if isinstance(turn.source_resolution, Mapping) else {}
               for turn in turns]
    refused = bool(records) and records[0].get("status") not in (
        None, "project", "preferred", "output_only")
    if len(documents) == 1 and not refused:
        return DocumentResolution(
            "restricted", tuple(documents), _TEXTS.ONLY_DOCUMENT)
    if refused or not turns:
        return DocumentResolution(
            "unresolved", reason=_TEXTS.NO_EARLIER_DOCUMENT)
    for turn, record in zip(turns, records, strict=True):
        # A search that began with a document can have used others as well.
        # The question was about this one all the same.
        meant = recorded_operands(record, ("restricted", "preferred"))
        alone = record.get("alone")
        if alone and not meant and _goes_on(turn.question):
            meant = tuple(map(Path, alone["paths"]))
        used = meant or _cited_by(turn)
        paths = used or _unique(turn.paths)
        if paths:
            # A supplement or a bibliography does not count beside its paper.
            own = tuple(path for path in paths
                        if path in documents or not documents)
            if len(own) == 1 or own and used:
                reason = (
                    _TEXTS.DISCUSSED_EARLIER if len(own) == 1
                    else _TEXTS.DISCUSSED_TOGETHER
                ).format(number=turn.number)
                if alone and meant and not alone["enough"]:
                    reason = alone["reason"]
                return DocumentResolution(
                    "preferred", own, reason, (turn.number,))
            break
    return DocumentResolution("project", reason="project-wide request")


def _discussed(
    request: ToolRequest, known: Sequence[Path],
    cards: Mapping[Path, Mapping[str, str]], authors: bool,
    documents: Sequence[Path], *, allow_set: bool = False,
) -> DocumentResolution:
    """Return the document of the last answer, whether it was named or not.

    Parameters
    ----------
    request: ToolRequest
        Request including its eligible earlier turns.
    known: Sequence[pathlib.Path]
        Current and known inactive source identities.
    cards: Mapping[pathlib.Path, Mapping[str, str]]
        Accepted document-identifying metadata.
    authors: bool
        Whether author-prefix inference is enabled.
    documents: Sequence[pathlib.Path]
        The documents that belong to no other file, if they are known.
    allow_set: bool, optional
        Accept several documents that the earlier turn saved as its operands.
        Defaults to ``False``.

    Returns
    -------
    DocumentResolution
        From ``_antecedent``, or else from ``_without_names``.

    """
    named = _antecedent(request, known, cards, authors, allow_set=allow_set)
    return named if named.resolved else _without_names(request, documents)


def _is_another(
    named: re.Match[str], last: Sequence[Path],
    texts: Mapping[Path, Sequence[str]],
) -> bool:
    """Tell whether a study that is named by its subject is not the last one.

    Parameters
    ----------
    named: re.Match[str]
        "The study on pine" or "the pine study", from ``STUDY_ON``.
    last: Sequence[pathlib.Path]
        The documents that the last answer was about.
    texts: Mapping[pathlib.Path, Sequence[str]]
        The passages of each document, in their order.

    Returns
    -------
    bool
        True if another document has words of the subject in its title or its
        file name, and if these words stand in at least a tenth of its
        passages and in twice as many as in the last ones, in relation to the
        length. If no document is called so, True for "the study on pine" if
        the last ones do not have these words at all.

    """

    def words(text: str) -> set[str]:
        """Return the words of a text that can tell a subject.

        Parameters
        ----------
        text: str
            Any text.

        Returns
        -------
        set[str]
            Without small words and the endings of a plural.

        """
        return {_stem(word) for word in _tokens(text)
                if word not in _NO_SUBJECT}

    def share(path: Path) -> float:
        """Return how much of a document is about the subject.

        Parameters
        ----------
        path: pathlib.Path
            The document.

        Returns
        -------
        float
            The part of its passages that has a word, as the average of all
            words of the subject.

        """
        passages = texts.get(path, ())
        return sum(len(subject & words(text)) for text in passages) / (
            len(passages) * len(subject) or 1)

    subject = words(named["behind"] or named["before"])
    here = max(map(share, last), default=0)
    called = [share(path) for path, passages in texts.items()
              if subject & words(
                  f"{path.stem} {' '.join(passages)[:_BEGINNING]}")]
    if called:
        return max(called) >= max(2 * here, _ABOUT_IT)
    return bool(subject and named["behind"] and not named["of"]) and not here


def _with_other_studies(
    text: str, request: ToolRequest, known: Sequence[Path],
    cards: Mapping[Path, Mapping[str, str]], documents: Sequence[Path],
    chunks: Sequence[Chunk],
) -> str:
    """Replace a study that a request names itself by "another study".

    Parameters
    ----------
    text: str
        Normalized request.
    request: ToolRequest
        Request with its capital letters and its earlier turns.
    known: Sequence[pathlib.Path]
        Current and known inactive source identities.
    cards: Mapping[pathlib.Path, Mapping[str, str]]
        Accepted document-identifying metadata.
    documents: Sequence[pathlib.Path]
        The documents that belong to no other file, if they are known.
    chunks: Sequence[Chunk]
        The passages of the project. Without any, a subject counts for
        nothing.

    Returns
    -------
    str
        The text without "study by Brink" or "the study on pine", so that
        this study is not taken for the document of an earlier turn. The text
        stays as it is if the last answer was about this one: if the author or
        the year stands on its card, or if the subject fits no other document
        better.

    """
    question = unicodedata.normalize("NFC", request.question)
    found = [*_NAMES.STUDY_OF.finditer(question)]
    subjects = [*_NAMES.STUDY_ON.finditer(question)]
    if not found and not subjects:
        return text
    last = _discussed(
        replace(request, earlier=request.earlier or request.related),
        known, cards, True, documents).paths
    described = {path: card for path, card in cards.items()
                 if path in last and NO_PAPER not in card}
    for match in found:
        # The last word is the surname, or the year.
        name = _tokens(match[match.lastgroup])[-1:]
        if not _resolve_candidates(name, described):
            text = text.replace(_normalize(match[0]), _NAMES.OTHER_STUDY)
    if subjects and chunks:
        own, texts = set(documents or known), {}
        for chunk in chunks:
            if chunk.path in own:
                texts.setdefault(chunk.path, []).append(chunk.text)
        for match in subjects:
            if _is_another(match, last, texts):
                text = text.replace(_normalize(match[0]), _NAMES.OTHER_STUDY)
    return text


def _can_be(words: re.Match[str] | None, paths: Sequence[Path]) -> bool:
    """Whether documents can be the ones that a request refers back to.

    Parameters
    ----------
    words: re.Match[str] | None
        "Both papers", "the two papers" or "these papers", or None for an
        earlier comparison.
    paths: Sequence[pathlib.Path]
        Documents of an earlier turn.

    Returns
    -------
    bool
        True for several documents, and for as many as the words say.

    """
    if words is None or not (words["both"] or words["number"]):
        return len(paths) > 1
    number = words["number"] or "2"
    return len(paths) == (_NUMBERS.UP_TO_TWENTY.get(number) or int(number))


def _compared_with(
    before: str, behind: str, single: bool,
) -> Literal["document", "project", ""]:
    """Tell what else the documents of a comparison are compared with.

    Parameters
    ----------
    before: str
        Normalized text in front of the first document that it names.
    behind: str
        The text behind the last one, or behind the words that refer to
        earlier ones.
    single: bool
        Whether there is only one document.

    Returns
    -------
    "document" | "project" | ""
        ``document`` for one that is not named ("with another paper"),
        ``project`` for anything else, which can be anywhere in the project
        ("Compare A with our results", "Compare our results with A").
        Empty if there is nothing else, as with "Compare A and B and list
        the methods" or "Compare the abstract of A with the conclusion".

    """
    if (_WORDS.PART_OF.search(before)
            and _WORDS.SAME_DOCUMENT.match(behind)):
        return ""
    if _WORDS.ANOTHER_DOCUMENT.match(behind):
        return "document"
    other = _WORDS.ANOTHER.match(behind)
    if other and (other["which"] or single and not other["and"]):
        return "project"
    return "project" if _WORDS.COMPARED_WITH.search(before) else ""


def resolve_documents(
    request: ToolRequest, ask_router: Callable[[str, str, int], str],
    known: Sequence[Path], *,
    selected: Sequence[Path] | None = None,
    eligible: Sequence[Path] | None = None,
    cards: Mapping[Path, Mapping[str, str]] | None = None,
    documents: Sequence[Path] = (), authors: bool = True, route: bool = True,
    allow_revision: bool = True, widen: bool = False,
    chunks: Sequence[Chunk] = (),
) -> DocumentResolution:
    """Resolve documentary intent using the typed question, not search text.

    Parameters
    ----------
    request: ToolRequest
        Original wording and eligible earlier turns.
    ask_router: Callable[[str, str, int], str]
        Asks the router model about a follow-up that names no document. SAME
        keeps the earlier document; ALL, or DIFFERENT (another, unnamed
        document), searches the project; any other reply asks.
    known: Sequence[pathlib.Path]
        All known spellings, including inactive sources.
    selected: Sequence[pathlib.Path] | None, optional
        Current source selection, excluding inactive identities. Defaults to
        ``None``, for all known ones.
    eligible: Sequence[pathlib.Path] | None, optional
        Policy-eligible operands within the current selection. Defaults to
        ``None``, for all selected ones.
    cards: Mapping[pathlib.Path, Mapping[str, str]] | None, optional
        Accepted identifying metadata, not content passages. Defaults to
        ``None``, for none.
    documents: Sequence[pathlib.Path], optional
        Selected documents that belong to no other file: a paper, but not its
        supplement or bibliography. If there is only one, "it" means this
        one. Defaults to an empty tuple, if they are not known.
    authors: bool, optional
        Enable author-prefix inference. Defaults to ``True``.
    route: bool, optional
        Whether the router model may be asked. Defaults to ``True``.
    allow_revision: bool, optional
        Recognize standalone answer revisions. Defaults to ``True``.
    widen: bool, optional
        Whether "Compare our draft with A" searches the project, A first,
        because the draft can be anywhere. Defaults to ``False``, for what
        reads documents: it takes the named ones alone.
    chunks: Sequence[Chunk], optional
        The passages of the project, each document in its order. They tell
        whether "the study on pine" is that of an earlier turn. Defaults to
        an empty tuple: then it can be this one.

    Returns
    -------
    DocumentResolution
        Positive scope or a reason to stop before retrieval.

    """
    cards = cards or {}
    text, matches = _mentions(request.question, known, cards, authors)
    spellings = tuple(text[item.start:item.end] for item in matches)
    paths = _unique(tuple(path for item in matches for path in item.paths))
    described = all(item.described for item in matches)
    reason = _TEXTS.DESCRIBED if described else _TEXTS.NAMED
    if (matches and described and _asks_for_project(text)
            and not _WORDS.COMPARISON.search(text)):
        # "Summarize this collection. Distinguish ... the KíLín article":
        # descriptions name parts of the requested whole, matched or not,
        # and neither narrow nor block it. A named file still does.
        return DocumentResolution(
            "project", reason="project-wide request", mentions=spellings,
        )
    named, cited = matches, ()
    if matches and {"used", "new"}.issuperset(_uses(text, matches)):
        # Who cites or uses these documents is written in the others.
        cited, paths, matches = paths, (), []
    missing_mentions = [
        text[item.start:item.end] for item in matches if not item.paths]
    if missing_mentions:
        names = ", ".join(missing_mentions)
        return DocumentResolution(
            "unresolved", paths, _TEXTS.UNKNOWN_SOURCE.format(
                names=names), mentions=spellings,
        )
    if any(len(item.paths) > 1 for item in matches):
        return DocumentResolution(
            "ambiguous", paths, _TEXTS.SEVERAL_FILES,
            mentions=spellings,
        )

    def available(decision: DocumentResolution) -> DocumentResolution:
        """Check current eligibility only after identifying alternatives.

        Parameters
        ----------
        decision: DocumentResolution
            Positive interpretation of the named operands.

        Returns
        -------
        DocumentResolution
            Original decision or an unavailable decision with diagnostics.

        """
        current = {p.as_posix() for p in (
            known if selected is None else selected
        )}
        allowed = (current if eligible is None else
                   {p.as_posix() for p in eligible})
        missing = [p for p in decision.paths if p.as_posix() not in current]
        forbidden = [p for p in decision.paths if p.as_posix() not in allowed]
        if missing or forbidden:
            names = ", ".join(p.as_posix() for p in missing or forbidden)
            why = (_TEXTS.NOT_SELECTED if missing else
                   _TEXTS.NOT_ELIGIBLE).format(names=names)
            return DocumentResolution(
                "unavailable", decision.paths, why,
                decision.antecedents, decision.mentions,
            )
        return decision

    def project(reason: str) -> DocumentResolution:
        """Search the project, first the documents that others cite or use.

        Parameters
        ----------
        reason: str
            Why the whole project is searched.

        Returns
        -------
        DocumentResolution
            ``preferred`` with these documents, if there are any, and
            otherwise ``project``.

        """
        first = DocumentResolution(
            "preferred", cited, reason, mentions=spellings)
        if cited and widen and available(first).resolved:
            return first
        return DocumentResolution("project", reason=reason)

    comparison = bool(_WORDS.COMPARISON.search(text))
    project_wide = (
        _asks_for_project(text) or bool(_WORDS.PLURAL.search(text))
        or asks_for_all_sources(
            request.question, allow_implicit_documents=authors,
        )
    )
    remainder = comparison and bool(_WORDS.REMAINDER.search(text))
    compared = _WORDS.COMPARE_BACK.search(text) if comparison else None
    # "Read A and compare it with B": "it" is A. Without anything else, as in
    # "Read A. How does it differ?", an earlier document is meant too.
    links = _references(text, named) if compared and named else []
    if links and (
        len(paths) > 1 or _needs_others(text, named, False, True)
        or any(_compared_with("", text[item.end:], True) for item in links)
    ):
        compared = next((
            match for match in _WORDS.COMPARE_BACK.finditer(text)
            if not any(match.start() <= item.start < match.end()
                       for item in links)), None)
    back = compared is not None
    # Explicit names and requests for the whole project retain precedence.
    # Remove retrospective phrases when checking for a separate wider
    # request, e.g. "that comparison across all papers".
    result_back = bool(_WORDS.RESULT_BACK.search(text))
    plural_back = _WORDS.SET_BACK.search(text) if request.earlier else None
    without_result = _WORDS.RESULT_BACK.sub(" ", text)
    remaining = (_WORDS.SET_BACK.sub(" ", without_result) if plural_back
                 else without_result)
    set_back = bool(
        not paths and not back and not _WORDS.ORPHAN_BACK.search(text)
        and (result_back or plural_back)
        and not _WORDS.PLURAL.search(remaining)
        and not asks_for_all_sources(
            remaining, allow_implicit_documents=authors,
        )
    )
    antecedents = ()
    first = bool(_WORDS.FIRST_RESULT.search(text))
    # "Revisit our first comparison using study_c.txt too", "Compare both
    # papers with study_c.txt": the documents of that turn and the named one.
    # A single earlier document is not taken for the set; then the comparison
    # rules below ask instead.
    if paths and request.earlier and not back and (
        result_back and _WORDS.ADDITION.search(without_result)
        or comparison and plural_back and len(paths) == 1
    ):
        earlier = _antecedent(request, known, cards, authors, allow_set=True,
                              comparison=result_back, first=first)
        if earlier.resolved and _can_be(plural_back, earlier.paths):
            return available(DocumentResolution(
                "restricted", _unique((*earlier.paths, *paths)),
                _TEXTS.AND_NAMED.format(reason=earlier.reason),
                earlier.antecedents, spellings,
            ))
    # "The study by Brink" is not the one of an earlier turn. In a question
    # about code, a name is no author.
    plain = text if named or not authors else _with_other_studies(
        text, request, known, cards, documents, chunks)
    # Behind a cited document, "it" is this document.
    before = plain[:named[0].start] if cited else plain
    pronoun = bool(
        not paths and _WORDS.BACK.search(before) and not project_wide
        and (request.earlier or authors and has_document_antecedent(before))
    )
    if (pronoun and not set_back and not back
            and not _WORDS.DOCUMENT_REFERENT.search(before)
            and not has_document_antecedent(before)
            and not _antecedent(request, known, cards, authors).resolved):
        # "Explain the calibration procedure and its limits" after turns
        # about the whole project: the pronoun refers to something in the
        # question, and there is no earlier document to keep.
        pronoun = False
    further = False
    if set_back or back or pronoun:
        if not paths and allow_revision and _WORDS.REVISION.search(text):
            return DocumentResolution("output_only", reason="answer revision")
        earlier = _antecedent(
            request, known, cards, authors, allow_set=set_back,
            comparison=result_back, first=first,
        )
        # A generic plural ("these papers", "the two papers") means the
        # project, unless an earlier turn has such a set of documents. An
        # explicit reference to an earlier comparison is never widened.
        if set_back and plural_back and not result_back and (
            not earlier.resolved or len(earlier.paths) < 2
            or plural_back["number"]
            and not _can_be(plural_back, earlier.paths)
        ):
            discussed = _without_names(request, documents)
            if (widen and _can_be(plural_back, discussed.paths)
                    and available(discussed).resolved):
                return discussed
            return project("project-wide request")
        if not (earlier.resolved or earlier.antecedents or set_back
                or paths and not widen):
            earlier = _without_names(request, documents)
        if not earlier.resolved:
            # Nobody can name a document of an empty project.
            return earlier if known else DocumentResolution(
                "unresolved", reason=_TEXTS.NO_DOCUMENTS_YET)
        if earlier.status != "restricted":
            # Nobody has named a document, so the others are searched too.
            if not available(earlier).resolved:
                earlier = DocumentResolution("project")
            if not (widen and (earlier.paths or paths)):
                return project("project-wide request")
            further = True
        if set_back and plural_back and not _can_be(
            plural_back, earlier.paths,
        ):
            return DocumentResolution(
                "unresolved", earlier.paths,
                _TEXTS.OTHER_NUMBER,
                earlier.antecedents,
            )
        paths = _unique((*earlier.paths, *paths))
        antecedents = earlier.antecedents
        if not matches:
            reason = earlier.reason
    if paths:
        others = widen and _needs_others(
            plain, named, set_back, len(paths) == 1)
        wider = remainder or others
        if comparison and not remainder:
            # What else they are compared with stands in front of the first
            # one, or behind the last one or its "it".
            end = max(
                matches[-1].end if matches else 0,
                compared.end() if compared else 0,
                plural_back.end() if set_back and plural_back else 0,
            )
            before = text[:matches[0].start] if matches and not back else ""
            places = (end, *(item.end for item in links if item.end > end))
            other = next(filter(None, (
                _compared_with(before, text[place:], len(paths) == 1)
                for place in places)), "")
            against_all = (len(paths) == 1 and project_wide
                           and not _WORDS.WITHIN.search(text))
            if other == "document" or against_all and (
                result_back or _WORDS.SET_BACK.search(text)
            ):
                # Documents that are neither named nor known from before.
                return DocumentResolution(
                    "unresolved", paths, _TEXTS.UNCLEAR_SECOND, antecedents,
                    spellings,
                )
            wider = against_all or others or widen and other == "project"
        found = DocumentResolution(
            "preferred" if wider or further else "restricted", paths,
            reason, antecedents, spellings,
        )
        # Who cites or uses it is written in the others.
        if (further and not wider and len(earlier.paths) == 1
                and "used" not in _uses(text, _references(text, named))):
            found = replace(found, alone=replace(found, status="restricted"))
        return available(found)
    if allow_revision and request.earlier and _WORDS.REVISION.search(text):
        return DocumentResolution("output_only", reason="answer revision")
    if (widen and request.earlier and not project_wide
            and _WORDS.SEVERAL_BACK.search(text)):
        # "Do they agree?": what was compared or cited last comes first. The
        # words can also mean other things of the answer, so the rest of the
        # project is searched too.
        discussed = _discussed(
            request, known, cards, authors, documents, allow_set=True)
        if len(discussed.paths) > 1 and available(discussed).resolved:
            return replace(discussed, status="preferred")
    if project_wide:
        return project("project-wide request")
    if remainder:
        return project("project-wide comparison")
    # Nobody has to be asked whether another study is another one.
    if route and request.earlier and plain == text:
        earlier = _antecedent(request, known, cards, authors)
        # About the only document of a project, there is nothing to decide.
        if earlier.resolved and earlier.paths != tuple(documents):
            path = earlier.paths[0]
            system = ("You decide which documents a request is about. "
                      "Reply with ALL, SAME, or DIFFERENT only.")
            prompt = (f"The conversation was about {path.name}.\n"
                      f"New request: {request.question}\n"
                      "Is it about all documents (ALL), the same document "
                      "(SAME), or another particular document (DIFFERENT)?")
            try:
                reply = ask_router(system, prompt, 8).strip().upper()
            except Exception:
                reply = ""
            if reply == "SAME":
                return available(earlier)
            if reply == "DIFFERENT":
                # Another document than the earlier one, but unnamed: a
                # project search finds it. An unclear reply still asks.
                return project("another document, found by search")
            if reply != "ALL":
                return DocumentResolution(
                    "unresolved", reason=_TEXTS.NO_DOCUMENT
                )
            return project("project-wide request")
    found = project("project-wide request")
    if (widen and request.related and not named
            and not _USE.SEVERAL.search(text)
            and not _needs_others(plain, (), False, True)
            and "used" not in _uses(plain, _references(plain, ()))):
        # Only the router sees that the question goes on.
        last = _discussed(replace(request, earlier=request.related),
                          known, cards, authors, documents)
        if (len(last.paths) == 1 and last.paths != tuple(documents)
                and available(last).resolved):
            found = replace(found, alone=replace(last, status="restricted"))
    return found


class _Called(NamedTuple):
    """What a document can be called, as words without a plural ending.

    Attributes
    ----------
    name: frozenset[str]
        The words of its file name.
    kinds: frozenset[str]
        The nouns that tell what kind of document it is.
    words: frozenset[str]
        All words that can stand in front of such a noun.

    """

    name: frozenset[str]
    kinds: frozenset[str]
    words: frozenset[str]


def _called(path: Path, card: Mapping[str, str]) -> _Called:
    """Collect what a document can be called.

    Parameters
    ----------
    path: pathlib.Path
        The document.
    card: Mapping[str, str]
        What is known of it: the fields of a paper, or in ``NO_PAPER`` the
        sentence in which a model says what it is. Empty if nothing is known.

    Returns
    -------
    _Called
        For ``loan.pdf``, "a loan agreement between two museums", the kinds
        are "agreement" and "loan", because the name of the file has this one
        too, but not "museum".

    """
    spelled = re.findall(r"[^\W\d_]+", _normalize(path.stem))
    if NO_PAPER in card:
        calls = [match["words"] for match in
                 _NAMES.CALLED.finditer(_normalize(card[NO_PAPER]))]
        words = {word for call in calls for word in call.split()}
        nouns = {noun.split()[-1] for call in calls
                 for noun in re.split(rf"\s+{_NAMES.OR}\s+", call)}
        nouns |= words.intersection(spelled)
        nouns -= _NAMES.DOCUMENT_WORDS
    else:
        # The file of a paper can be called "thesis_koch".
        words = set()
        nouns = {word for word in spelled if card
                 and re.fullmatch(_NAMES.DOCUMENT_NOUNS, word)}
    named = frozenset(map(_stem, spelled))
    return _Called(
        named, frozenset(map(_stem, nouns)), named.union(map(_stem, words)))


def _fitting(
    spelled: Sequence[str], number: int, called: Mapping[Path, _Called],
    papers: Sequence[Path],
) -> tuple[Path, ...]:
    """Find the documents that some words stand for.

    Parameters
    ----------
    spelled: Sequence[str]
        The words, with the noun at the end: "loan agreement".
    number: int
        How many documents the request speaks of; 0 without a number.
    called: Mapping[pathlib.Path, _Called]
        What each document can be called.
    papers: Sequence[pathlib.Path]
        The documents that are papers.

    Returns
    -------
    tuple[pathlib.Path, ...]
        Those that fit all words; with a number, exactly as many or none.

    """
    noun = spelled[-1]
    said = {_stem(word) for word in spelled}
    fits = tuple(
        path for path, call in called.items()
        # "The loan agreement" is the name of loan_agreement.pdf.
        if (len(said) > 1 or number) and said <= call.name
        or _stem(noun) in call.kinds and said <= call.words | call.kinds)
    if (len(spelled) == 1 and _WORDS.PAPER_WORDS.fullmatch(noun)
            and (len(fits) != number if number else not fits)):
        fits = tuple(papers)
    return fits if not number or len(fits) == number else ()


class _ByKind(NamedTuple):
    """What a request names by its kind.

    Attributes
    ----------
    mentions: tuple[_Mention, ...]
        The documents, with their places in the request.
    unclear: bool
        Whether one is meant and several fit.
    other: bool
        Whether the request has something that is no document and no part of
        a named one: "Do both exams follow the course plan?".

    """

    mentions: tuple[_Mention, ...]
    unclear: bool
    other: bool


def _by_kind(
    text: str, mentions: Sequence[_Mention],
    called: Mapping[Path, _Called], papers: Sequence[Path],
    named: Sequence[Path] = (), earlier: bool = False,
) -> _ByKind:
    """Find the documents that a request names by their kind.

    Parameters
    ----------
    text: str
        Normalized request.
    mentions: Sequence[_Mention]
        The documents that it names otherwise, in their order.
    called: Mapping[pathlib.Path, _Called]
        What each document can be called.
    papers: Sequence[pathlib.Path]
        The documents that are papers.
    named: Sequence[pathlib.Path], optional
        The documents of ``mentions``, or of an earlier turn. Without any,
        only a number of documents counts: "the two studies". Defaults to an
        empty tuple.
    earlier: bool, optional
        Whether ``named`` are those of an earlier turn. "Both papers" are
        these then. Defaults to ``False``.

    Returns
    -------
    _ByKind
        "The letter" is the file that is a letter, unless it is a part of a
        named document ("the letter in A"), or this one only tells of it
        ("Does A mention the letter?").

    """
    signs = sorted((*mentions, *_references(text, mentions)))

    def place(position: int) -> int:
        """Find a place of the text with signs in the text itself.

        Parameters
        ----------
        position: int
            Place in the text in which each document is one sign.

        Returns
        -------
        int
            The same place in ``text``.

        """
        for item in signs:
            if item.start < position:
                position += item.end - item.start - 1
        return position

    text = _with_signs(text, signs)
    found, unclear, other = [], False, False
    begin, before = 0, ""
    for a, b in (*(step.span() for step in _USE.NEXT_STEP.finditer(text)),
                 (len(text), len(text))):
        step, start, begin = text[begin:a], begin, b
        # "In A: what is the price?" is one request.
        whole = f"{before}, {step}" if _USE.ONLY_NAMED.match(before) else step
        before = step
        if _USE.SAYS.search(whole):
            continue
        for match in _NAMES.BY_KIND.finditer(step):
            number = 2 if match["both"] else _NUMBERS.UP_TO_TWENTY.get(
                match["number"] or "", 0)
            if not number and not named or earlier and number == len(named):
                continue
            words = []
            for word in re.finditer(r"\S+", match["words"]):
                spelled = re.sub(r"'s?$", "", word[0])
                if spelled in _NAMES.NO_NAMES:
                    break
                words.append((spelled, match.start("words") + word.end()))
            parts = [_USE.PART.match(step, end) for _, end in words]
            for count in range(len(words), 0, -1):
                noun = words[count - 1][0]
                several = noun.endswith("s") and not _stem(noun).endswith("s")
                fits = _fitting([word for word, _ in words[:count]], number,
                                called, papers)
                if fits and (several or not number):
                    break
            else:
                other = other or bool(words) and not any(
                    part and (part["document"] or "").split()[1:]
                    for part in parts)
                continue
            if parts[count - 1] or not several and set(named) & set(fits):
                continue
            if several or len(fits) == 1:
                found.append(_Mention(
                    place(start + match.start()),
                    place(start + words[count - 1][1]), fits, True))
            else:
                unclear = True
    return _ByKind(tuple(found), unclear, other)


def with_documents_by_kind(
    decision: DocumentResolution, question: str, known: Sequence[Path], *,
    cards: Mapping[Path, Mapping[str, str]], documents: Sequence[Path],
) -> DocumentResolution:
    """Take in the documents that a search needs and that are named by kind.

    Parameters
    ----------
    decision: DocumentResolution
        What ``resolve_documents`` found by names, authors and earlier turns.
    question: str
        Actual request.
    known: Sequence[pathlib.Path]
        All known spellings, including inactive sources.
    cards: Mapping[pathlib.Path, Mapping[str, str]]
        What is known of each source: the fields of a paper, or what a model
        says that the source is.
    documents: Sequence[pathlib.Path]
        Documents that the request may read and that belong to no other file.

    Returns
    -------
    DocumentResolution
        The same decision, or one with more documents ("Does the letter agree
        with A?") or with exactly those that the request counts ("Compare the
        two studies"). If one is meant and several fit, or if something else
        is needed too, the found ones come first, then the project.

    """
    if decision.status not in (
            "project", "ambiguous", "restricted", "preferred"):
        return decision
    called = {path: _called(path, cards.get(path, {})) for path in documents}
    papers = [path for path in documents
              if cards.get(path) and NO_PAPER not in cards[path]]
    text, mentions = _mentions(question, known, cards, True)
    # "Compare the two studies with the other files."
    whole = _asks_for_project(text) or bool(
        _WORDS.PLURAL.search(_NAMES.BY_KIND.sub(" ", text)))
    paths = decision.paths
    if decision.status in ("project", "ambiguous"):
        counted = _by_kind(text, (), called, papers).mentions
        mentions = sorted((*counted, *(
            item for item in mentions if paths and len(item.paths) == 1)))
        found = _unique([path for item in mentions for path in item.paths])
        if whole or not counted or not set(paths) <= set(found):
            return decision
        paths = found
    more = _by_kind(
        text, mentions, called, papers, paths, bool(decision.antecedents))
    if decision.status in ("restricted", "preferred") and not (
            more.mentions or more.unclear):
        return decision
    wider = more.unclear
    if decision.status != "restricted":
        # "Do both exams follow the course plan?": it can be anywhere.
        every = sorted((*mentions, *more.mentions))
        wider = (
            wider or more.other or bool(decision.antecedents)
            or _needs_others(text, every, False, False)
            or bool(_WORDS.COMPARISON.search(text) and _compared_with(
                "", text[every[-1].end:], len(every) == 1)))
    return DocumentResolution(
        "preferred" if wider else "restricted",
        _unique((*paths, *(
            path for item in more.mentions for path in item.paths))),
        _TEXTS.NAMED, decision.antecedents, decision.mentions)
