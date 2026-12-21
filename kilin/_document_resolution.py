"""Resolve documentary operands before granting access to source evidence.

Resolution is a language-level decision, not a filesystem permission.
Only positive decisions become source scopes. Missing or ambiguous
operands are never represented by an unrestricted empty list.

Key Features
------------
- Independent filename mentions and description alternatives.
- Explicit comparison operands and linked conversational antecedents.
- Explicit whole-project wording and a router fallback for unanchored
  follow-ups.
- JSON-safe diagnostic and successful operand records.

Module Structure
----------------
- ``DocumentResolution``: typed outcome of a documentary request.
- ``resolve_documents``: shared deterministic selection and router fallback.
- ``recorded_operands``: validate saved antecedent metadata.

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

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import TYPE_CHECKING, Literal
import unicodedata

from kilin._paths import relative_posix_path
from kilin.retrievals.document_reading import (
    _DOCUMENT_SUFFIXES, _MIN_STEM_LENGTH, _cites_author, _explicit_mentions,
    _names_stem, _starts_stem,
)
from kilin.retrievals.source_descriptions import _description_mentions
from kilin.retrievals.source_coverage import asks_for_all_sources
from kilin.source_views import SourceScope, SourceViewConflict

if TYPE_CHECKING:
    from kilin.tools._contract import EarlierTurn, ToolRequest

__all__ = []

_Status = Literal[
    "project", "restricted", "preferred", "ambiguous", "unresolved",
    "unavailable", "output_only",
]

_COMPARISON = re.compile(
    r"\b(?:compar\w*|contrast\w*|differ\w*|versus|vs\.?|between)\b",
    re.I,
)
_REMAINDER = re.compile(
    r"\b(?:with|against|to|versus|vs\.?|from|and)\s+"
    r"(?:(?:the|all|any|each)\s+)*(?:others\b|(?:other|remaining)\s+"
    r"(?:papers?|articles?|studies|documents?|sources?|candidates?|files?))",
    re.I,
)
_PLURAL = re.compile(
    r"\b(?:all|each|every|both|these|those|other|remaining|several|multiple)"
    r"(?:\s+\w+){0,2}\s+(?:papers?|articles?|studies|documents?|sources?"
    r"|pdfs?|candidates?|files?)\b|\ball of them\b|\bwhole project\b",
    re.I,
)
# Explicit whole-project wording: "the project evidence", "summarize this
# collection". After a preposition ("one paper in this collection") it only
# locates something else and is not a request for the whole project.
_PROJECT = re.compile(
    r"\b(?:the|this|whole|entire)\s+(?:project|collection)\b"
    r"|\bproject(?:'s)?\s+(?:evidence|sources|documents|files)\b",
    re.I,
)
_LOCATIVE = re.compile(
    r"\b(?:in|within|inside|from|of|across|throughout|among|for|about|on"
    r"|to|into|at|by|with|than)\s+(?:the\s+)?$",
    re.I,
)
_REFERENT = (
    r"(?:it|(?:this|that|the (?:same|previous))\s+"
    r"(?:paper|article|study|document|work|pdf|manuscript|publication|one))"
)
_BACK = re.compile(
    rf"\b(?:{_REFERENT}|its|itself|the\s+(?:paper|study|article))\b",
    re.I,
)
# A pronoun is not necessarily a reference to an earlier document.
# In a standalone definition ("What is X, and how is it used?"), the
# subject is present in the question itself. Only a clear orphaned
# reference should demand an earlier documentary operand.
_ORPHAN_BACK = re.compile(
    r"\b(?:that|the (?:same|previous))\s+"
    r"(?:paper|article|study|document|work|pdf|manuscript|publication|one)\b"
    r"|^\s*(?:please\s+)?(?:(?:can|could|would) you\s+)?"
    r"(?:please\s+)?(?:it|its|itself|"
    r"(?:explain|summari[sz]e|read|describe|review|analyse|analyze|evaluate)"
    r"\s+(?:it|its)|(?:what|which|how|where|why|when|who)\s+"
    r"(?:\w+\s+){0,3}(?:it|its))\b",
    re.I,
)
# Documentary referents ("that paper", "the study") need an earlier
# document. A bare pronoun can instead refer to something named in the
# question itself ("the calibration procedure and its limits").
_DOCUMENT_REFERENT = re.compile(
    r"\b(?:(?:this|that|the (?:same|previous))\s+(?:paper|article|study"
    r"|document|work|pdf|manuscript|publication|one)"
    r"|the\s+(?:paper|study|article))\b",
    re.I,
)
_COMPARE_BACK = re.compile(
    rf"\b(?:with|against|to|versus|vs\.?|from|and)\s+{_REFERENT}\b"
    rf"|\b{_REFERENT}\s+(?:compare\w*|differ\w*)\b"
    rf"|\b(?:compare|contrast)\s+{_REFERENT}\b",
    re.I,
)
# A reference to a prior result can concern several established operands,
# unlike a reference to "that paper". Demonstrative plurals only inherit
# a set when the caller supplied conversational antecedents.
_RESULT_BACK = re.compile(
    r"\b(?:this|that|the (?:same|previous|earlier|above|last|first)"
    r"|our (?:first|earlier|previous|last))\s+"
    r"(?:comparison|contrast)\b", re.I,
)
# "Our first comparison" is the earliest earlier comparison, not the
# nearest one.
_FIRST_RESULT = re.compile(
    r"\b(?:the|our) first\s+(?:comparison|contrast)\b", re.I,
)
# Wording that adds named operands to an earlier set ("... too").
_ADDITION = re.compile(
    r"\b(?:too|also|as well|in addition|additionally|add(?:ed|ing)?|plus)\b",
    re.I,
)
_SET_BACK = re.compile(
    r"\b(both|these|those)\s+(?:papers|articles|studies|documents|sources"
    r"|pdfs|files|candidates)\b", re.I,
)
# Universal plurals name the whole remaining set ("all three studies"),
# unlike demonstratives ("these articles"), which need an established set.
_UNIVERSAL = re.compile(
    r"\b(?:all|every|each|other|remaining)(?:\s+\w+){0,2}\s+(?:papers?"
    r"|articles?|studies|documents?|sources?|pdfs?|files?)\b", re.I,
)
_REVISION = re.compile(
    r"^\s*(?:please\s+)?(?:make (?:it|that|the (?:answer|response)) "
    r"(?:shorter|longer|more concise|clearer|simpler)|"
    r"(?:shorten|expand|rewrite|revise|rephrase|translate|format) "
    r"(?:it|that|(?:the |your )?(?:previous |last )?(?:answer|response))"
    r"|(?:present|put|format) it as (?:a |an )?\w+)"
    r"(?:[\s.!?]|$)", re.I,
)
# Unknown document filenames are a positive signal of an unresolved
# operand, not license to search everything. Code prose can mention file
# names that are not sources, so only document extensions are used here.
_FILE = re.compile(
    r"(?<![\w./-])[\w./-]+\.(?:pdf|docx?|odt|rtf|tex|md|txt|bib|ipynb)"
    r"(?:[\w/-]+|\.+[\w/-]+)*(?![\w/-])", re.I,
)
# Unless the question itself presents the file as absent or hypothetical
# ("a missing BibTeX file (si_additions.bib)"): then it is a topic, not a
# document to read. "Read the missing file notes.pdf" still names one.
_ABSENT = re.compile(
    r"\b(?:an?\s+(?:missing|absent|non-?existent)|hypothetical)\s+"
    r"(?:[\w-]+\s+){0,3}\(?\s*$",
    re.I,
)
_OUTPUT_CLAUSE = re.compile(
    r"\b(?:save|export|write)\s+(?:it|the (?:answer|report|result))"
    r"\s+(?:as|to|in)\b", re.I,
)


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
    return bool(_RESULT_BACK.search(question)
                or _ORPHAN_BACK.search(question)
                or (_COMPARISON.search(question)
                    and _COMPARE_BACK.search(question)))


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
    match = _REVISION.search(question)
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
    return any(not _LOCATIVE.search(text[:match.start()])
               for match in _PROJECT.finditer(text))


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

    """

    status: _Status
    paths: tuple[Path, ...] = ()
    reason: str = ""
    antecedents: tuple[int, ...] = ()
    mentions: tuple[str, ...] = ()

    @property
    def resolved(self) -> bool:
        """Whether the decision can authorize a documentary scope."""
        return self.status in ("project", "restricted", "preferred")

    def scope(self) -> SourceScope:
        """Return a positive scope; never widen a negative decision."""
        if not self.resolved:
            raise DocumentResolutionError(self)
        return SourceScope(self.status, self.paths)

    def message(self) -> str:
        """Return a deterministic request for clarification or recovery."""
        names = ", ".join(path.as_posix() for path in self.paths)
        if self.status == "unavailable":
            return f"{self.reason} Re-select or name an available source."
        if self.status == "ambiguous":
            return (
                f"{self.reason} Please specify the exact relative filename."
                + (f" Possible files: {names}." if names else "")
            )
        if self.status == "output_only":
            return "This request concerns the previous answer, not sources."
        return (
            f"{self.reason} Please name the document(s) to use."
        )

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
            JSON-safe diagnostics and exact operand identities.

        """
        return {
            "status": self.status,
            "paths": [path.as_posix() for path in self.paths],
            "reason": self.reason,
            "antecedents": list(self.antecedents),
            "mentions": list(self.mentions),
            "semantic_revision": revision,
            "index_generation": index_generation,
        }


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


def recorded_operands(value: object) -> tuple[Path, ...]:
    """Accept only successful, exact, portable saved operand identities.

    Parameters
    ----------
    value: object
        Optional JSON-safe saved resolution. It is not access authority.

    Returns
    -------
    tuple[pathlib.Path, ...]
        Valid named operands, or empty for a missing or invalid record.

    """
    if not isinstance(value, Mapping) or value.get("status") != "restricted":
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
    paths: sequence of pathlib.Path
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


def _mentions(
    question: str, known: Sequence[Path],
    cards: Mapping[Path, Mapping[str, str]], authors: bool,
) -> tuple[str, list[tuple[int, int, tuple[Path, ...], str]]]:
    """Collect independently matched spans without flattening ambiguity.

    Parameters
    ----------
    question: str
        Actual request, not the expanded retrieval text.
    known: sequence of pathlib.Path
        Current and known inactive source identities.
    cards: mapping
        Accepted source-identifying metadata.
    authors: bool
        Permit author-prefix inference for documentary requests.

    Returns
    -------
    tuple
        Normalized wording and ordered spans with alternative paths and
        mention kind. An unmatched explicit operand has no alternatives.

    """
    text = _normalize(question)
    output = _OUTPUT_CLAUSE.search(text)
    if output:
        text = text[:output.start()]
    explicit = [(a, b, paths, "named")
                for a, b, paths in _explicit_mentions(text, known)]
    mentions = list(explicit)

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
        return any(a < right and left < b
                   for left, right, _, _ in mentions)

    # Recognize document descriptions before weaker stem/author inference.
    for a, b, paths in sorted(
        _description_mentions(text, cards),
        key=lambda item: (item[0] - item[1], item[0]),
    ):
        phrase = text[a:b]
        # Generic references to software/frameworks are often topical,
        # not descriptions of a particular paper.
        if (not paths and re.search(
            r"\b(?:framework|software|toolbox|toolkit|work|version)$", phrase
        ) and not re.search(r"\b(?:earlier|previous|older|newer|latest|"
                            r"original|first|20\d\d|19\d\d)\b", phrase)):
            continue
        if not overlaps(a, b):
            mentions.append((a, b, paths, "described"))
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
            mentions.append((a, b, tuple(paths), "named"))
    if authors:
        for match in re.finditer(
            r"(?<![\w./-])[a-z]{3,}\d*(?![\w/-]|\.+[\w/-])", text
        ):
            if overlaps(*match.span()):
                continue
            word = match.group()
            paths = tuple(
                path for path in known
                if path.suffix.casefold() in _DOCUMENT_SUFFIXES
                and (any(c.isdigit() for c in path.stem)
                     or _cites_author(text, word, question))
                and _starts_stem(path.stem, {word})
            )
            if paths:
                mentions.append((*match.span(), paths, "named"))
    for match in _FILE.finditer(text):
        if overlaps(*match.span()) or _ABSENT.search(text[:match.start()]):
            continue
        mentions.append((*match.span(), (), "named"))
    return text, sorted(mentions, key=lambda item: item[:2])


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
    known: sequence of pathlib.Path
        Current and known inactive source identities.
    cards: mapping
        Accepted document-identifying metadata.
    authors: bool
        Whether author-prefix inference is enabled.
    allow_set: bool, optional
        Accept a previously resolved set of exact operands. Without a
        successful saved resolution, multiple paths might be alternatives
        or incidental evidence, not an established set.
    comparison: bool, optional
        The request refers to an earlier comparison. Turns that asked for
        a comparison precede nearer turns about one of its documents.
    first: bool, optional
        With ``comparison``, take the earliest such turn ("our first
        comparison") instead of the nearest.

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
                    if _COMPARISON.search(_normalize(turn.question))]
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
            has_match = any(opts for _, _, opts, _ in matches)
            if any(not opts and (kind == "named" or has_match)
                   for _, _, opts, kind in matches):
                return DocumentResolution(
                    "unresolved", reason=f"Turn {turn.number} names an "
                    "unresolved document.", antecedents=(turn.number,),
                )
            if has_match:
                paths = _unique(tuple(
                    path for _, _, opts, _ in matches for path in opts
                ))
            else:
                paths = _unique(turn.paths)
        if not paths:
            continue
        if len(paths) != 1 and not (allow_set and recorded is not None):
            return DocumentResolution(
                "ambiguous", paths, f"Turn {turn.number} concerns several "
                "documents.", (turn.number,),
            )
        reason = (f"named in turn {turn.number}" if recorded is not None
                  or matches else f"the file discussed in turn {turn.number}")
        return DocumentResolution(
            "restricted", paths, reason, (turn.number,),
        )
    return DocumentResolution(
        "unresolved", reason="No unambiguous earlier document was found."
    )


def resolve_documents(
    request: ToolRequest, ask_router: Callable[[str, str, int], str],
    known: Sequence[Path], *,
    selected: Sequence[Path] | None = None,
    eligible: Sequence[Path] | None = None,
    cards: Mapping[Path, Mapping[str, str]] | None = None,
    authors: bool = True, route: bool = True,
    allow_revision: bool = True,
) -> DocumentResolution:
    """Resolve documentary intent using the typed question, not search text.

    Parameters
    ----------
    request: ToolRequest
        Original wording and eligible earlier turns.
    ask_router: callable
        Existing router fallback for unanchored topical follow-ups. SAME
        keeps the earlier document; ALL, or DIFFERENT (another, unnamed
        document), searches the project; any other reply asks.
    known: sequence of pathlib.Path
        All known spellings, including inactive sources.
    selected: sequence of pathlib.Path, optional
        Current source selection, excluding inactive identities.
    eligible: sequence of pathlib.Path, optional
        Policy-eligible operands within the current selection.
    cards: mapping, optional
        Accepted identifying metadata, not content passages.
    authors: bool, optional
        Enable author-prefix inference.
    route: bool, optional
        Enable the topical follow-up router fallback.
    allow_revision: bool, optional
        Recognize standalone answer revisions.

    Returns
    -------
    DocumentResolution
        Positive scope or a reason to stop before retrieval.

    """
    cards = cards or {}
    text, matches = _mentions(request.question, known, cards, authors)
    spellings = tuple(text[a:b] for a, b, _, _ in matches)
    paths = _unique(tuple(
        path for _, _, options, _ in matches for path in options
    ))
    reason = ("named in the question" if any(m[3] == "named" for m in matches)
              else "described in the question")
    if (matches and _asks_for_project(text) and not _COMPARISON.search(text)
            and all(kind == "described" for _, _, _, kind in matches)):
        # "Summarize this collection. Distinguish ... the KíLín article":
        # descriptions name parts of the requested whole, matched or not,
        # and neither narrow nor block it. A named file still does.
        return DocumentResolution(
            "project", reason="project-wide request", mentions=spellings,
        )
    missing_mentions = [text[a:b] for a, b, opts, _ in matches if not opts]
    if missing_mentions:
        names = ", ".join(missing_mentions)
        return DocumentResolution(
            "unresolved", paths, "A named or described source could not "
            f"be identified: {names}.", mentions=spellings,
        )
    if any(len(options) > 1 for _, _, options, _ in matches):
        return DocumentResolution(
            "ambiguous", paths, "A source mention identifies multiple files.",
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
            why = ("no longer selected" if missing else
                   "not eligible for this operation")
            return DocumentResolution(
                "unavailable", decision.paths, f"Source {names} is {why}.",
                decision.antecedents, decision.mentions,
            )
        return decision

    comparison = bool(_COMPARISON.search(text))
    project_wide = (
        _asks_for_project(text) or bool(_PLURAL.search(text))
        or asks_for_all_sources(
            request.question, allow_implicit_documents=authors,
        )
    )
    remainder = comparison and bool(_REMAINDER.search(text))
    back = bool(_COMPARE_BACK.search(text)) if comparison else False
    # Explicit names and requests for the whole project retain precedence.
    # Remove retrospective phrases when checking for a separate wider
    # request, e.g. "that comparison across all papers".
    result_back = bool(_RESULT_BACK.search(text))
    plural_back = _SET_BACK.search(text) if request.earlier else None
    remaining = _RESULT_BACK.sub(" ", text)
    if plural_back:
        remaining = _SET_BACK.sub(" ", remaining)
    set_back = bool(
        not paths and not back and not _ORPHAN_BACK.search(text)
        and (result_back or plural_back)
        and not _PLURAL.search(remaining)
        and not asks_for_all_sources(
            remaining, allow_implicit_documents=authors,
        )
    )
    antecedents = ()
    first = bool(_FIRST_RESULT.search(text))
    # "Revisit our first comparison using study_c.txt too": that
    # comparison's operands plus the named addition. A single earlier
    # document is not taken for the comparison's set; then the comparison
    # rules below ask instead.
    if (result_back and paths and request.earlier and not back
            and _ADDITION.search(_RESULT_BACK.sub(" ", text))):
        earlier = _antecedent(request, known, cards, authors, allow_set=True,
                              comparison=True, first=first)
        if earlier.resolved and len(earlier.paths) > 1:
            return available(DocumentResolution(
                "restricted", _unique((*earlier.paths, *paths)),
                f"{earlier.reason} and named in the question",
                earlier.antecedents, spellings,
            ))
    pronoun = bool(
        not paths and _BACK.search(text) and not project_wide
        and (request.earlier or authors and has_document_antecedent(text))
    )
    if (pronoun and not set_back and not back
            and not _DOCUMENT_REFERENT.search(text)
            and not has_document_antecedent(text)
            and not _antecedent(request, known, cards, authors).resolved):
        # "Explain the calibration procedure and its limits" after turns
        # about the whole project: the pronoun refers to something in the
        # question, and there is no earlier document to keep.
        pronoun = False
    if set_back or back or pronoun:
        if not paths and allow_revision and _REVISION.search(text):
            return DocumentResolution("output_only", reason="answer revision")
        earlier = _antecedent(
            request, known, cards, authors, allow_set=set_back,
            comparison=result_back, first=first,
        )
        # A generic plural can still mean the project. Without an
        # established set, preserve that existing interpretation, but
        # never widen an explicit reference to a prior comparison.
        if set_back and plural_back and not result_back and (
            not earlier.resolved or len(earlier.paths) < 2
        ):
            return DocumentResolution(
                "project", reason="project-wide request",
            )
        if not earlier.resolved:
            return earlier
        if set_back and plural_back and comparison and re.match(
            r"\s+(?:with|against|versus|vs\.?)\s+"
            r"(?!respect to\b|(?:a )?focus on\b)",
            text[plural_back.end():],
        ):
            return DocumentResolution(
                "unresolved", earlier.paths,
                "The comparison has an unresolved additional operand.",
                earlier.antecedents,
            )
        if set_back and plural_back and (
            len(earlier.paths) < 2 or (
                plural_back.group(1).casefold() == "both"
                and len(earlier.paths) != 2
            )
        ):
            return DocumentResolution(
                "unresolved", earlier.paths,
                "The earlier source set does not match the requested set.",
                earlier.antecedents,
            )
        paths = _unique((*earlier.paths, *paths))
        antecedents = earlier.antecedents
        if not matches:
            reason = earlier.reason
    if paths:
        # "Compare strengths and weaknesses within A" has one operand.
        # A connector following an explicit target, by contrast, signals
        # an additional operand unless it introduces a formatting action.
        tail = text[matches[-1][1]:] if matches else text
        if back:
            tail = _COMPARE_BACK.sub(" ", tail, count=1)
        external = comparison and bool(re.search(
            r"^\s*(?:,\s*)?(?:(?:compar\w*|contrast\w*|differ\w*)\s+)?"
            r"(?:with|against|versus|vs\.?|from|to|and)\s+"
            r"(?!explain\b|describe\b|summari[sz]e\b|present\b|use\b"
            r"|(?:the )?(?:same )?criteria\b|(?:an? )?emphasis\b"
            r"|respect to\b|details\b|grade\b|rank\b)",
            tail,
        ))
        single_vs_set = (len(paths) == 1 and comparison and project_wide
                         and not re.search(r"\b(?:in|within|of)\s+", text))
        if (not remainder and not external and single_vs_set
                and _UNIVERSAL.search(text) and not _SET_BACK.search(text)):
            # "How does study_c.txt change the comparison? ... across all
            # three fictional studies": the named file against the rest.
            return available(DocumentResolution(
                "preferred", paths, reason, antecedents, spellings,
            ))
        if not remainder and (external or single_vs_set):
            return DocumentResolution(
                "unresolved", paths, "The comparison has an unresolved "
                "second operand.", antecedents, spellings,
            )
        return available(DocumentResolution(
            "preferred" if remainder else "restricted", paths,
            reason, antecedents, spellings,
        ))
    if allow_revision and request.earlier and _REVISION.search(text):
        return DocumentResolution("output_only", reason="answer revision")
    if project_wide:
        return DocumentResolution("project", reason="project-wide request")
    if remainder:
        return DocumentResolution("project", reason="project-wide comparison")
    if comparison and re.search(r"\b(?:with|against|versus|vs)\b", text):
        return DocumentResolution(
            "unresolved", reason="The comparison operands are unclear."
        )
    if route and request.earlier:
        earlier = _antecedent(request, known, cards, authors)
        if earlier.resolved:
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
                return DocumentResolution(
                    "project", reason="another document, found by search",
                )
            if reply != "ALL":
                return DocumentResolution(
                    "unresolved", reason="The document is unspecified."
                )
    return DocumentResolution("project", reason="project-wide request")
