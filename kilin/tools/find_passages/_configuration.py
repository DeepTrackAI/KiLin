"""Validate the defaults owned by the find_passages tool.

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

- ``DEFAULT_...``

    Values of ``SETTINGS``.

- ``MIN_WORDS``

    The value of ``HEURISTICS``.

- The other names

    Values of ``ESTIMATES``: how long the plan expects the work to take.

Examples
--------
>>> from kilin.tools.find_passages import _configuration
>>> _configuration.DEFAULT_BATCH_TOKENS > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools import CONFIRMATION_CHOICES
from kilin.tools._defaults import read_sections, refuse_unread

__all__ = [
    "CALL_SECONDS", "DEFAULT_BATCH_TOKENS", "DEFAULT_CONFIRMATION",
    "DEFAULT_LARGE_BATCHES", "DEFAULT_MAX_LISTED", "DEFAULT_MAX_MODEL_CALLS",
    "DEFAULT_QUICK_PASSAGES", "JUDGE_PROMPT_TOKENS",
    "JUDGE_REPLY_ESTIMATE_TOKENS", "MIN_WORDS", "PROMPT_TOKENS_PER_SECOND",
    "REPLY_TOKENS_PER_SECOND", "SENTENCE_NUMBER_TOKENS", "TOPIC_REPLY_TOKENS",
]

_settings, _heuristics, _estimates = read_sections(
    __file__, "SETTINGS", "HEURISTICS", "ESTIMATES"
)

DEFAULT_BATCH_TOKENS: Final = _settings.integer("BATCH_TOKENS", 500, 8000)
DEFAULT_MAX_MODEL_CALLS: Final = _settings.integer("MAX_MODEL_CALLS", 1, 500)
DEFAULT_QUICK_PASSAGES: Final = _settings.integer("QUICK_PASSAGES", 5, 200)
DEFAULT_MAX_LISTED: Final = _settings.integer("MAX_LISTED", 10, 1000)
DEFAULT_CONFIRMATION: Final = _settings.choice(
    "CONFIRMATION", CONFIRMATION_CHOICES
)
DEFAULT_LARGE_BATCHES: Final = _settings.integer("LARGE_BATCHES", 0, 100)

MIN_WORDS: Final = _heuristics.integer("MIN_WORDS", 1, 100)

TOPIC_REPLY_TOKENS: Final = _estimates.integer("TOPIC_REPLY_TOKENS", 1, 100000)
SENTENCE_NUMBER_TOKENS: Final = _estimates.integer(
    "SENTENCE_NUMBER_TOKENS", 0, 100000
)
PROMPT_TOKENS_PER_SECOND: Final = _estimates.number(
    "PROMPT_TOKENS_PER_SECOND", 0.001, 1e9
)
REPLY_TOKENS_PER_SECOND: Final = _estimates.number(
    "REPLY_TOKENS_PER_SECOND", 0.001, 1e9
)
JUDGE_PROMPT_TOKENS: Final = _estimates.integer(
    "JUDGE_PROMPT_TOKENS", 0, 100000
)
JUDGE_REPLY_ESTIMATE_TOKENS: Final = _estimates.integer(
    "JUDGE_REPLY_ESTIMATE_TOKENS", 0, 100000
)
CALL_SECONDS: Final = _estimates.number("CALL_SECONDS", 0, 1e9)

refuse_unread(_settings, _heuristics, _estimates)
