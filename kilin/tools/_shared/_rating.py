"""Rate citation suitability from checked evidence, not search rank.

A retrieval rank measures relative similarity among search hits, and is
not a calibrated probability that a paper supports a statement. Both
reference verification and citation suggestion use the same rubric. This
module gives eligible citations a deterministic half-star rating. The
existing support verdict sets the rating band; confirmed quotations
and overlap of distinctive statement words with the cited passage
provide evidence within that band.

The model's verdict and Python's check of its quotation are kept
separate. A positive verdict whose quotation was not found in the
passages, or that gave none, rests on the model's judgement alone: it is
not rated, and "supported" or "partly supported" ones are marked as to
check rather than counted as confirmed support.

Key Features
------------

- **Verdict-first rating**

    A partly supported statement cannot earn the same stars as a directly
    supported statement merely by sharing words with a passage.

- **No inference calls**

    The rating uses the already checked model verdict and passages, with
    no network access, embedding call, or additional language-model call.

- **Unconfirmed support**

    Support without a found quotation is unrated and marked to check.

Module Structure
----------------

- ``SuitabilityRating``

    A bounded, uncalibrated score and its star representation.

- ``citation_suitability``

    Calculate an evidence-aware rating for an eligible citation.

- ``unconfirmed``

    Whether a support verdict lacks a found quotation.

- ``quote_check``

    The words shown for Python's check of a quotation.

Examples
--------
>>> from kilin.tools._shared._rating import SuitabilityRating
>>> SuitabilityRating(78, 4.0).stars
4.0

"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final

from kilin.tools._shared.claims import (
    VERDICT_BACKGROUND,
    VERDICT_PARTLY,
    VERDICT_SUPPORTED,
    Support,
    Verdict,
)

__all__ = [
    "SuitabilityRating", "citation_suitability", "quote_check",
    "suitability_stars", "unconfirmed",
]

_WORD: Final[re.Pattern[str]] = re.compile(r"[^\W_]+", re.UNICODE)
_STOP_WORDS: Final[frozenset[str]] = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for",
    "from", "has", "have", "in", "into", "is", "it", "its", "of", "on",
    "or", "that", "the", "their", "these", "this", "to", "was", "were",
    "which", "with",
))
_BASE: Final[dict[str, int]] = {
    VERDICT_SUPPORTED: 70,
    VERDICT_PARTLY: 40,
    VERDICT_BACKGROUND: 10,
}


# Python's quotation checks that found no quotation in the passages.
_UNFOUND: Final[tuple[str, ...]] = ("missing", "rejected", "short")
# Words shown for each check; "not required" and "not checked" show none.
_QUOTE_CHECKS: Final[dict[str, str]] = {
    "exact": "quote found",
    "approximate": "quote close",
    "rejected": "quote not found",
    "short": "quote too short",
    "missing": "no quote",
}


@dataclass(frozen=True, slots=True)
class SuitabilityRating:
    """A heuristic score and a half-star suitability rating.

    Attributes
    ----------
    score: int
        Uncalibrated 0-100 suitability indicator, not a probability.
    stars: float
        Rating from 0.5 to 5 in half-star increments.

    """

    score: int
    stars: float


def citation_suitability(
    support: Support | Verdict,
) -> SuitabilityRating | None:
    """Rate whether a paper is suitable as a citation for a statement.

    Parameters
    ----------
    support: Support | Verdict
        Checked claim or statement, candidate paper, support verdict,
        confirmed quotation when present, and retrieved passages.

    Returns
    -------
    SuitabilityRating | None
        Verdict-first heuristic rating for a citation; None for
        unsupported, contradicted, failed or indeterminate assessments,
        and for a positive verdict whose quotation was not found in the
        passages or that gave none.

    Notes
    -----
    The model's qualitative verdict is not converted into a statistical
    confidence. Textual overlap only refines ratings *within* that
    verdict's band; it never overrides the verdict. A model-claimed
    quotation is counted only when Python verified it in the passages.
    A result built without a quotation check ("not checked") is rated
    from passage overlap, below the band's top.

    """

    base = _BASE.get(support.verdict)
    if base is None or support.evidence_status in _UNFOUND:
        return None

    confirmed = bool(support.quote and support.quote_chunk is not None)
    evidence = (
        support.quote if confirmed else _best_passage(support)
    )
    overlap = _word_coverage(_statement(support), evidence)
    score = base + (10 if confirmed else 0) + round(20 * overlap)
    # High overlap without a checked quote does not raise the star band.
    if not confirmed:
        limits = {
            VERDICT_SUPPORTED: 84,
            VERDICT_PARTLY: 54,
            VERDICT_BACKGROUND: 24,
        }
        score = min(score, limits[support.verdict])
    # Ten score points correspond to one half-star; 90-100 earns five.
    stars = min(5.0, (score // 10 + 1) / 2)
    return SuitabilityRating(score=score, stars=stars)


def unconfirmed(support: Support | Verdict) -> bool:
    """Return whether support rests on the model's judgement alone.

    Parameters
    ----------
    support: Support | Verdict
        Checked claim or statement and its candidate paper.

    Returns
    -------
    bool
        True for a supported or partly supported verdict whose quotation
        was not found in the passages, or that gave none: such support is
        to check, not confirmed. A background verdict may rest on
        passages describing a method without a matching sentence, so it
        is never to check; it is only unrated.

    """

    return (
        support.verdict in (VERDICT_SUPPORTED, VERDICT_PARTLY)
        and support.evidence_status in _UNFOUND
    )


def quote_check(support: Support | Verdict) -> str:
    """Return the words shown for Python's check of the quotation.

    Parameters
    ----------
    support: Support | Verdict
        Checked claim or statement and its candidate paper.

    Returns
    -------
    str
        "quote found", "quote close", "quote not found", "quote too
        short" (not looked for) or "no quote";
        ``""`` when a quotation was not needed or not checked.

    """

    return _QUOTE_CHECKS.get(support.evidence_status, "")


def _best_passage(support: Support | Verdict) -> str:
    """Select the passage covering most distinctive statement words.

    Parameters
    ----------
    support: Support | Verdict
        Candidate and passages already checked.

    Returns
    -------
    str
        Highest-coverage passage text, or an empty string.

    """

    return max(
        (passage.text for passage in support.passages),
        key=lambda text: _word_coverage(_statement(support), text),
        default="",
    )


def suitability_stars(rating: SuitabilityRating | None) -> str:
    """Format a rating, keeping inconclusive checks explicitly unrated.

    Parameters
    ----------
    rating: SuitabilityRating | None
        The heuristic rating of a supported, partly supported, or
        background citation; None when no rating is justified.

    Returns
    -------
    str
        Stars and the numerical score in parentheses, or unfilled
        stars marked unrated. The score is suitability out of 100,
        not a calibrated probability.

    """

    if rating is None:
        return "☆☆☆☆☆ (unrated)"
    full = int(rating.stars)
    half = int(rating.stars % 1 == 0.5)
    stars = "★" * full + "½" * half + "☆" * (5 - full - half)
    return f"{stars} ({rating.score}/100)"


def _statement(support: Support | Verdict) -> str:
    """Select claim context or a suggestion's supplied statement.

    Parameters
    ----------
    support: Support | Verdict
        Evaluated citation or proposed reference.

    Returns
    -------
    str
        Words relevant to the cited evidence, including an antecedent
        when a citation says only "this study" or similar.

    """

    if isinstance(support, Support):
        return support.statement
    claim = support.claim
    if claim.before:
        return f"{claim.before} {claim.sentence.text}"
    return claim.sentence.text


def _word_coverage(statement: str, evidence: str) -> float:
    """Measure coverage of the statement's distinctive word types.

    Parameters
    ----------
    statement: str
        Statement requiring a citation.
    evidence: str
        Confirmed quote or retrieved passage.

    Returns
    -------
    float
        Share of statement words present in the evidence, from 0 to 1.

    """

    wanted = {
        word.casefold() for word in _WORD.findall(statement)
        if word.casefold() not in _STOP_WORDS
    }
    if not wanted:
        return 0.0
    found = {word.casefold() for word in _WORD.findall(evidence)}
    return len(wanted & found) / len(wanted)
