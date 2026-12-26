"""Validate the defaults owned by the writing_check tool.

Key Features
------------

- **Settings and internal values**

    A project type can change the values of ``SETTINGS``; the others belong
    to the tool.

- **Checked at import**

    A missing or unknown name, a wrong type and a value out of range are
    refused when the tool is imported.

Module Structure
----------------

- ``LEVELS`` and ``DEFAULT_...``

    The choices of the setting ``LEVEL``, and the values of ``SETTINGS``.

- ``LONG_SENTENCE_WORDS``, ``PROMOTIONAL_WORDS``, ``SPELLING_PAIRS`` and
  ``KNOWN_ACRONYMS``

    Values of ``CHECKS``: word lists and limits of the checks done in code.

- The other names

    Values of ``ESTIMATES``: how long the plan expects the work to take.

Examples
--------
>>> from kilin.tools.writing_check import _configuration
>>> _configuration.LONG_SENTENCE_WORDS > 0
True

"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from kilin.tools import CONFIRMATION_CHOICES
from kilin.tools._defaults import (
    DefaultValues, read_sections, refuse_unread,
)

__all__ = [
    "CALL_SECONDS", "DEFAULT_CHAT_FINDINGS", "DEFAULT_CONFIRMATION",
    "DEFAULT_LARGE_BATCHES", "DEFAULT_LEVEL", "DEFAULT_MAX_MODEL_CALLS",
    "DEFAULT_MAX_PROMPT_CHARACTERS", "DEFAULT_QUICK_PARAGRAPHS",
    "KNOWN_ACRONYMS", "LEVELS", "LONG_SENTENCE_WORDS", "PROMOTIONAL_WORDS",
    "PROMPT_OVERHEAD_TOKENS", "PROMPT_TOKENS_PER_SECOND", "REPLY_TOKENS",
    "REPLY_TOKENS_PER_SECOND", "SPELLING_PAIRS",
]


def _spelling_pairs(
    where: str, data: Mapping[str, object], name: str,
) -> tuple[tuple[str, str], ...]:
    """Return the ``us:uk`` entries of a list as pairs.

    Parameters
    ----------
    where: str
        Location for the error.
    data: Mapping[str, object]
        The values of the section, where ``name`` is a list of words.
    name: str
        Name of the value.

    Returns
    -------
    tuple[tuple[str, str], ...]
        The US and UK spelling of each entry.

    Raises
    ------
    ValueError
        If an entry is not two different words joined by one colon.

    """

    pairs = []
    for word in DefaultValues(where, data).words(name):
        us, colon, uk = word.partition(":")
        if not colon or not us or not uk or ":" in uk or us == uk:
            raise ValueError(
                f"{where}.{name} entries are us:uk, got {word!r}."
            )
        pairs.append((us, uk))
    return tuple(pairs)


# Which model passes run: grammar only, style only, both, or grammar and,
# when the question asks for it, style ("auto").
LEVELS: Final[tuple[str, ...]] = ("auto", "grammar", "style", "all")

_settings, _checks, _estimates = read_sections(
    __file__, "SETTINGS", "CHECKS", "ESTIMATES"
)

DEFAULT_LEVEL: Final = _settings.choice("LEVEL", LEVELS)
DEFAULT_CONFIRMATION: Final = _settings.choice(
    "CONFIRMATION", CONFIRMATION_CHOICES
)
DEFAULT_LARGE_BATCHES: Final = _settings.integer("LARGE_BATCHES", 0, 1000)
DEFAULT_MAX_MODEL_CALLS: Final = _settings.integer("MAX_MODEL_CALLS", 1, 500)
DEFAULT_MAX_PROMPT_CHARACTERS: Final = _settings.integer(
    "MAX_PROMPT_CHARACTERS", 2000, 100000
)
DEFAULT_QUICK_PARAGRAPHS: Final = _settings.integer(
    "QUICK_PARAGRAPHS", 1, 1000
)
DEFAULT_CHAT_FINDINGS: Final = _settings.integer("CHAT_FINDINGS", 0, 200)

LONG_SENTENCE_WORDS: Final = _checks.integer("LONG_SENTENCE_WORDS", 10, 200)
PROMOTIONAL_WORDS: Final = _checks.words("PROMOTIONAL_WORDS")
KNOWN_ACRONYMS: Final = frozenset(_checks.words("KNOWN_ACRONYMS"))
SPELLING_PAIRS: Final = _checks.checked("SPELLING_PAIRS", _spelling_pairs)

PROMPT_TOKENS_PER_SECOND: Final = _estimates.number(
    "PROMPT_TOKENS_PER_SECOND", 0.001, 1e9
)
REPLY_TOKENS_PER_SECOND: Final = _estimates.number(
    "REPLY_TOKENS_PER_SECOND", 0.001, 1e9
)
CALL_SECONDS: Final = _estimates.number("CALL_SECONDS", 0, 1e9)
PROMPT_OVERHEAD_TOKENS: Final = _estimates.integer(
    "PROMPT_OVERHEAD_TOKENS", 0, 100000
)
REPLY_TOKENS: Final = _estimates.integer("REPLY_TOKENS", 1, 131072)

refuse_unread(_settings, _checks, _estimates)
