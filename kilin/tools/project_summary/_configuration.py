"""Validate the defaults owned by the project_summary tool.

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

- ``QUICK_DOCUMENT_TOKENS`` and ``GROUP_TOKENS``

    Values of ``READING``: how much of a document the quick version reads,
    and how many tokens of notes one call writes from.

- ``TEMPLATE_RULES``

    The values of ``TEMPLATE_VALIDATION``, as the check of a template and of
    a report takes them.

- The other names

    Values of ``ESTIMATES``: how long the plan expects the work to take.

Examples
--------
>>> from kilin.tools.project_summary import _configuration
>>> _configuration.GROUP_TOKENS > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools import CONFIRMATION_CHOICES, check_source_ids
from kilin.tools._defaults import read_sections, refuse_unread
from kilin.tools._shared.report_templates import (
    TemplateRules, check_template_name,
)

__all__ = [
    "CALL_SECONDS", "DEFAULT_CONFIRMATION", "DEFAULT_DOCUMENT_TOKENS",
    "DEFAULT_EVIDENCE_ROLES", "DEFAULT_LARGE_BATCHES", "DEFAULT_MAX_DOCUMENTS",
    "DEFAULT_RELATED_EVIDENCE", "DEFAULT_REPAIR_ATTEMPTS",
    "DEFAULT_TARGET_ROLES", "DEFAULT_TEMPLATE", "GROUP_TOKENS",
    "MAP_PROMPT_TOKENS", "MAP_REPLY_TOKENS", "PROMPT_TOKENS_PER_SECOND",
    "QUICK_DOCUMENT_TOKENS", "REPLY_TOKENS_PER_SECOND",
    "SECTION_PROMPT_TOKENS", "SECTION_REPLY_TOKENS", "TEMPLATE_RULES",
]

_settings, _reading, _validation, _estimates = read_sections(
    __file__, "SETTINGS", "READING", "TEMPLATE_VALIDATION", "ESTIMATES"
)

DEFAULT_TEMPLATE: Final = _settings.checked("TEMPLATE", check_template_name)
DEFAULT_DOCUMENT_TOKENS: Final = _settings.integer(
    "DOCUMENT_TOKENS", 300, 16000
)
DEFAULT_MAX_DOCUMENTS: Final = _settings.integer("MAX_DOCUMENTS", 1, 2000)
DEFAULT_REPAIR_ATTEMPTS: Final = _settings.integer("REPAIR_ATTEMPTS", 0, 4)
DEFAULT_CONFIRMATION: Final = _settings.choice(
    "CONFIRMATION", CONFIRMATION_CHOICES
)
DEFAULT_LARGE_BATCHES: Final = _settings.integer("LARGE_BATCHES", 0, 1000)
DEFAULT_TARGET_ROLES: Final = _settings.checked(
    "TARGET_ROLES", check_source_ids
)
DEFAULT_EVIDENCE_ROLES: Final = _settings.checked(
    "EVIDENCE_ROLES", check_source_ids
)
DEFAULT_RELATED_EVIDENCE: Final = _settings.checked(
    "RELATED_EVIDENCE", check_source_ids
)

QUICK_DOCUMENT_TOKENS: Final = _reading.integer(
    "QUICK_DOCUMENT_TOKENS", 100, 16000
)
GROUP_TOKENS: Final = _reading.integer("GROUP_TOKENS", 1000, 64000)

TEMPLATE_RULES: Final = TemplateRules(
    limit_tolerance=_validation.number("LIMIT_TOLERANCE", 0, 1),
    min_total_words=_validation.integer("MIN_TOTAL_WORDS", 1, 100000),
)

PROMPT_TOKENS_PER_SECOND: Final = _estimates.number(
    "PROMPT_TOKENS_PER_SECOND", 0.001, 1e9
)
REPLY_TOKENS_PER_SECOND: Final = _estimates.number(
    "REPLY_TOKENS_PER_SECOND", 0.001, 1e9
)
CALL_SECONDS: Final = _estimates.number("CALL_SECONDS", 0, 1e9)
MAP_PROMPT_TOKENS: Final = _estimates.integer("MAP_PROMPT_TOKENS", 0, 100000)
MAP_REPLY_TOKENS: Final = _estimates.integer("MAP_REPLY_TOKENS", 1, 131072)
SECTION_PROMPT_TOKENS: Final = _estimates.integer(
    "SECTION_PROMPT_TOKENS", 0, 100000
)
SECTION_REPLY_TOKENS: Final = _estimates.integer(
    "SECTION_REPLY_TOKENS", 1, 131072
)

refuse_unread(_settings, _reading, _validation, _estimates)
