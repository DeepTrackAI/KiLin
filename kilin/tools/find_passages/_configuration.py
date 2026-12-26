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

    Values of ``ESTIMATES``: how long the plan expects the work to take,
    what a sentence adds to a batch besides its text, and the longest reply
    that names the topic.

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
from kilin.tools._shared.planning import read_speed

__all__ = [
    "DEFAULT_BATCH_TOKENS", "DEFAULT_CONFIRMATION", "DEFAULT_LARGE_BATCHES",
    "DEFAULT_MAX_LISTED", "DEFAULT_MAX_MODEL_CALLS", "DEFAULT_QUICK_PASSAGES",
    "JUDGE_PROMPT_TOKENS", "JUDGE_REPLY_ESTIMATE_TOKENS", "MIN_WORDS",
    "SENTENCE_NUMBER_TOKENS", "SPEED", "TOPIC_REPLY_TOKENS",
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

# Shorter pieces, such as headings and labels, are no sentences.
MIN_WORDS: Final = _heuristics.integer("MIN_WORDS", 1, 100)

SPEED: Final = read_speed(_estimates)
# Longest reply of the router model, one line of JSON.
TOPIC_REPLY_TOKENS: Final = _estimates.integer("TOPIC_REPLY_TOKENS", 1, 100000)
# Tokens that the number and the line break of a sentence add to a batch.
SENTENCE_NUMBER_TOKENS: Final = _estimates.integer(
    "SENTENCE_NUMBER_TOKENS", 0, 100000
)
# A prompt that judges sentences, without the sentences, and its reply.
JUDGE_PROMPT_TOKENS: Final = _estimates.integer(
    "JUDGE_PROMPT_TOKENS", 0, 100000
)
JUDGE_REPLY_ESTIMATE_TOKENS: Final = _estimates.integer(
    "JUDGE_REPLY_ESTIMATE_TOKENS", 0, 100000
)

refuse_unread(_settings, _heuristics, _estimates)
