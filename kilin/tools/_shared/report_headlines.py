"""Generate and repair headlines for template-driven reports.

Both report tools validate the normalized headline immediately after each
model call. Only bounded, targeted rewrites are requested; a usable title
that still exceeds its limit is retained for final report validation.
Publication and any deterministic fallback belong to the calling tool.

Key Features
------------

- **Bounded, targeted repairs**

    Check the normalized headline after every model call and request a
    rewrite only when needed, within the configured repair budget.

- **Explicit completion and fallback**

    Keep the shortest usable headline for final validation when repairs
    are exhausted. Reject an entirely unusable result and leave output
    publication to the calling tool.

Module Structure
----------------

- ``generate_headline``

    Generate a headline and perform bounded repairs of its length or form.

Examples
--------
>>> from kilin.tools._shared.report_headlines import generate_headline
>>> generate_headline(
...     "Write a headline", "Summarize the result", 30, 1,
...     lambda system, prompt, tokens: "A scientific finding",
...     lambda message: None,
... )
('A scientific finding', [])

"""

from __future__ import annotations

from collections.abc import Callable
import re
from typing import Final

from kilin._model_completion import IncompleteModelResponse, strip_thinking
from kilin.languages import MESSAGES

__all__ = ["generate_headline"]

_TEXTS: Final = MESSAGES.incomplete_answers

# Numbered source citations do not belong in a headline. Retain brackets
# used for other purposes, such as scientific notation.
_CITATION = re.compile(r"\s*\[\s*\d+(?:\s*[,\u2013-]\s*\d+)*\s*\]")


def _normalize(reply: str) -> str:
    """Return the first usable line without formatting or citations.

    Parameters
    ----------
    reply: str
        Completed model reply, possibly containing Markdown or thinking.

    Returns
    -------
    str
        A single headline, or an empty string after normalization.

    """

    line = next((x.strip() for x in strip_thinking(reply).splitlines()
                 if x.strip()), "")
    line = re.sub(r"\s+#+$", "", line.lstrip("#").strip())
    line = _CITATION.sub("", line).strip().rstrip(".")
    return line.strip().strip('"\u201c\u201d*').strip().rstrip(".").strip()


def generate_headline(
    system: str,
    prompt: str,
    limit: int,
    repair_attempts: int,
    ask_model: Callable[[str, str, int | None], str],
    progress: Callable[..., None],
    *,
    max_tokens: int | None = None,
) -> tuple[str, list[str]]:
    """Generate a headline and recheck each bounded repair.

    Parameters
    ----------
    system: str
        Headline-writing instructions for the model.
    prompt: str
        Initial prompt containing the report guidance and source material.
    limit: int
        Maximum headline length in characters.
    repair_attempts: int
        Maximum number of additional calls after the initial generation.
    ask_model: Callable[[str, str, int | None], str]
        Model adapter returning only completed replies.
    progress: Callable[..., None]
        Progress notification callback.
    max_tokens: int | None, optional
        Reply cap for each call. None inherits the tool's normal allowance.

    Returns
    -------
    tuple[str, list[str]]
        The first compliant headline, or the shortest nonempty candidate
        if the repair budget is exhausted, and the problems sent for repair.
        No candidate is mechanically truncated by this helper.

    Raises
    ------
    IncompleteModelResponse
        If no usable headline is produced. A failed model call raises its
        own error; the caller decides what stands in for the headline.

    """

    progress("Writing the headline")
    best = ""
    fixes: list[str] = []
    user = prompt
    for attempt in range(repair_attempts + 1):
        headline = _normalize(ask_model(system, user, max_tokens))
        if headline:
            if len(headline) <= limit:
                return headline, fixes
            if not best or len(headline) < len(best):
                best = headline
            problem = (
                f"The headline has {len(headline)} characters; it may "
                f"have at most {limit}."
            )
        else:
            problem = "The headline is empty."
        if attempt == repair_attempts:
            break

        fixes.append(problem)
        progress(f"Fixing: {problem}")
        if headline:
            # Leave a margin so approximate model counting is less likely
            # to produce another headline just beyond the exact limit.
            target = max(1, limit - max(1, limit // 10))
            user = (
                f"{problem}\n{headline}\n\nWrite a shorter headline saying "
                f"the same, aiming for at most {target} characters and "
                f"never more than {limit}. Return only the revised "
                "headline, on one line, without citations."
            )
        else:
            user = (
                f"{prompt}\n\n{problem} Write a nonempty headline of at "
                f"most {limit} characters. Return only the headline."
            )

    if not best:
        raise IncompleteModelResponse(
            _TEXTS.NO_HEADLINE, reason="invalid_output"
        )
    return best, fixes
