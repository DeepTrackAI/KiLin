"""Validate the defaults owned by the find_fact tool.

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

- The other names

    Values of ``ESTIMATES``: how long the plan expects the work to take.

Examples
--------
>>> from kilin.tools.find_fact import _configuration
>>> _configuration.DEFAULT_PART_TOKENS > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools import CONFIRMATION_CHOICES, check_source_ids
from kilin.tools._defaults import read_sections, refuse_unread
from kilin.tools._shared.planning import read_speed

__all__ = [
    "ANSWER_REPLY_TOKENS", "DEFAULT_CONFIRMATION", "DEFAULT_EXTRA_SEARCHES",
    "DEFAULT_FINDINGS_TOKENS", "DEFAULT_LARGE_BATCHES",
    "DEFAULT_MAX_CHECK_CHARACTERS", "DEFAULT_MAX_MODEL_CALLS",
    "DEFAULT_PART_TOKENS", "DEFAULT_QUICK_PASSAGES",
    "DEFAULT_RELATED_EVIDENCE", "NOTES_PROMPT_TOKENS", "NOTE_REPLY_TOKENS",
    "QUICK_ANSWER_SECONDS", "SPEED",
]

_settings, _estimates = read_sections(__file__, "SETTINGS", "ESTIMATES")

DEFAULT_PART_TOKENS: Final = _settings.integer("PART_TOKENS", 1000, 16000)
DEFAULT_MAX_MODEL_CALLS: Final = _settings.integer("MAX_MODEL_CALLS", 1, 500)
DEFAULT_CONFIRMATION: Final = _settings.choice(
    "CONFIRMATION", CONFIRMATION_CHOICES
)
DEFAULT_LARGE_BATCHES: Final = _settings.integer("LARGE_BATCHES", 0, 100)
DEFAULT_QUICK_PASSAGES: Final = _settings.integer("QUICK_PASSAGES", 5, 500)
DEFAULT_FINDINGS_TOKENS: Final = _settings.integer(
    "FINDINGS_TOKENS", 1000, 200000
)
DEFAULT_EXTRA_SEARCHES: Final = _settings.integer("EXTRA_SEARCHES", 0, 5)
DEFAULT_MAX_CHECK_CHARACTERS: Final = _settings.integer(
    "MAX_CHECK_CHARACTERS", 128, 100000
)
DEFAULT_RELATED_EVIDENCE: Final = _settings.checked(
    "RELATED_EVIDENCE", check_source_ids
)

SPEED: Final = read_speed(_estimates)
NOTE_REPLY_TOKENS: Final = _estimates.integer("NOTE_REPLY_TOKENS", 1, 131072)
ANSWER_REPLY_TOKENS: Final = _estimates.integer(
    "ANSWER_REPLY_TOKENS", 1, 131072
)
# A notes prompt without its passages.
NOTES_PROMPT_TOKENS: Final = _estimates.integer(
    "NOTES_PROMPT_TOKENS", 0, 100000
)
# Fixed time of a quick answer.
QUICK_ANSWER_SECONDS: Final = _estimates.number("QUICK_ANSWER_SECONDS", 0, 1e9)

refuse_unread(_settings, _estimates)
