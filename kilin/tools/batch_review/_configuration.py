"""Validate the defaults owned by the batch_review tool.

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
>>> from kilin.tools.batch_review import _configuration
>>> _configuration.DEFAULT_PART_TOKENS > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools import CONFIRMATION_CHOICES, check_source_ids
from kilin.tools._defaults import read_sections, refuse_unread

__all__ = [
    "ANSWER_REPLY_TOKENS", "DEFAULT_CONFIRMATION", "DEFAULT_EVIDENCE_ROLES",
    "DEFAULT_LARGE_BATCHES", "DEFAULT_MAX_MODEL_CALLS", "DEFAULT_PART_TOKENS",
    "DEFAULT_RELATED_EVIDENCE", "DEFAULT_TARGET_ROLES", "NOTE_REPLY_TOKENS",
    "PROMPT_OVERHEAD_TOKENS", "PROMPT_TOKENS_PER_SECOND",
    "REPLY_TOKENS_PER_SECOND",
]

_settings, _estimates = read_sections(__file__, "SETTINGS", "ESTIMATES")

DEFAULT_PART_TOKENS: Final = _settings.integer("PART_TOKENS", 1000, 16000)
DEFAULT_MAX_MODEL_CALLS: Final = _settings.integer("MAX_MODEL_CALLS", 1, 200)
DEFAULT_CONFIRMATION: Final = _settings.choice(
    "CONFIRMATION", CONFIRMATION_CHOICES
)
DEFAULT_LARGE_BATCHES: Final = _settings.integer("LARGE_BATCHES", 0, 100)
DEFAULT_TARGET_ROLES: Final = _settings.checked(
    "TARGET_ROLES", check_source_ids
)
DEFAULT_EVIDENCE_ROLES: Final = _settings.checked(
    "EVIDENCE_ROLES", check_source_ids
)
DEFAULT_RELATED_EVIDENCE: Final = _settings.checked(
    "RELATED_EVIDENCE", check_source_ids
)

NOTE_REPLY_TOKENS: Final = _estimates.integer("NOTE_REPLY_TOKENS", 1, 131072)
ANSWER_REPLY_TOKENS: Final = _estimates.integer(
    "ANSWER_REPLY_TOKENS", 1, 131072
)
PROMPT_TOKENS_PER_SECOND: Final = _estimates.number(
    "PROMPT_TOKENS_PER_SECOND", 0.001, 1e9
)
REPLY_TOKENS_PER_SECOND: Final = _estimates.number(
    "REPLY_TOKENS_PER_SECOND", 0.001, 1e9
)
PROMPT_OVERHEAD_TOKENS: Final = _estimates.integer(
    "PROMPT_OVERHEAD_TOKENS", 0, 100000
)

refuse_unread(_settings, _estimates)
