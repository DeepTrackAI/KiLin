"""Validate the defaults owned by the suggest_reference tool.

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

- ``MIN_WORDS``, ``ROUTER_TOKENS`` and ``ROUTER_WORD_SHARE``

    Values of ``STATEMENT``: how the statement is taken from the question.

- The other names

    Values of ``ESTIMATES``: how long the plan expects the work to take.

Examples
--------
>>> from kilin.tools.suggest_reference import _configuration
>>> _configuration.MIN_WORDS > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools import CONFIRMATION_CHOICES, check_source_ids
from kilin.tools._defaults import read_sections, refuse_unread

__all__ = [
    "CALL_SECONDS", "DEFAULT_CANDIDATE_ROLES", "DEFAULT_CONFIRMATION",
    "DEFAULT_DISCOVERY_STRATEGY", "DEFAULT_DISCOVERY_TOKENS",
    "DEFAULT_EVIDENCE_ROLES", "DEFAULT_FILES", "DEFAULT_LARGE_BATCHES",
    "DEFAULT_PASSAGES", "DEFAULT_PASSAGE_TOKENS", "DEFAULT_QUICK_FILES",
    "DEFAULT_RELATED_EVIDENCE", "JUDGE_REPLY_TOKENS", "MIN_WORDS",
    "PROMPT_OVERHEAD_TOKENS", "PROMPT_TOKENS_PER_SECOND", "REPLY_SHARE",
    "REPLY_TOKENS_PER_SECOND", "ROUTER_TOKENS", "ROUTER_WORD_SHARE",
]

_settings, _statement, _estimates = read_sections(
    __file__, "SETTINGS", "STATEMENT", "ESTIMATES"
)

DEFAULT_CANDIDATE_ROLES: Final = _settings.checked(
    "CANDIDATE_ROLES", check_source_ids
)
DEFAULT_EVIDENCE_ROLES: Final = _settings.checked(
    "EVIDENCE_ROLES", check_source_ids
)
DEFAULT_RELATED_EVIDENCE: Final = _settings.checked(
    "RELATED_EVIDENCE", check_source_ids
)
DEFAULT_FILES: Final = _settings.integer("FILES", 1, 20)
DEFAULT_PASSAGES: Final = _settings.integer("PASSAGES", 1, 20)
DEFAULT_PASSAGE_TOKENS: Final = _settings.integer("PASSAGE_TOKENS", 300, 16000)
DEFAULT_QUICK_FILES: Final = _settings.integer("QUICK_FILES", 1, 20)
DEFAULT_CONFIRMATION: Final = _settings.choice(
    "CONFIRMATION", CONFIRMATION_CHOICES
)
DEFAULT_LARGE_BATCHES: Final = _settings.integer("LARGE_BATCHES", 0, 1000)
DEFAULT_DISCOVERY_STRATEGY: Final = _settings.choice(
    "DISCOVERY_STRATEGY", ("hybrid", "source_first")
)
DEFAULT_DISCOVERY_TOKENS: Final = _settings.integer(
    "DISCOVERY_TOKENS", 300, 16000
)

MIN_WORDS: Final = _statement.integer("MIN_WORDS", 1, 100)
ROUTER_TOKENS: Final = _statement.integer("ROUTER_TOKENS", 20, 2000)
ROUTER_WORD_SHARE: Final = _statement.number("ROUTER_WORD_SHARE", 0, 1)

JUDGE_REPLY_TOKENS: Final = _estimates.integer("JUDGE_REPLY_TOKENS", 1, 131072)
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
REPLY_SHARE: Final = _estimates.number("REPLY_SHARE", 0, 1)

refuse_unread(_settings, _statement, _estimates)
