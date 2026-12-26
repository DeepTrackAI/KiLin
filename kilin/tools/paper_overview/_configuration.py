"""Validate the defaults owned by the paper_overview tool.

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

- ``OPENING_PASSAGES``

    The value of ``HEURISTICS``.

Examples
--------
>>> from kilin.tools.paper_overview import _configuration
>>> _configuration.DEFAULT_MAX_TOKENS > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools import check_source_ids
from kilin.tools._defaults import read_sections, refuse_unread

__all__ = [
    "DEFAULT_EVIDENCE_ROLES", "DEFAULT_MAX_TOKENS", "DEFAULT_RELATED_EVIDENCE",
    "DEFAULT_TARGET_ROLES", "OPENING_PASSAGES",
]

_settings, _heuristics = read_sections(__file__, "SETTINGS", "HEURISTICS")

DEFAULT_MAX_TOKENS: Final = _settings.integer("MAX_TOKENS", 1000, 20000)
DEFAULT_TARGET_ROLES: Final = _settings.checked(
    "TARGET_ROLES", check_source_ids
)
DEFAULT_EVIDENCE_ROLES: Final = _settings.checked(
    "EVIDENCE_ROLES", check_source_ids
)
DEFAULT_RELATED_EVIDENCE: Final = _settings.checked(
    "RELATED_EVIDENCE", check_source_ids
)

# Passages at the beginning (title, abstract, introduction) that are read
# first. Like the ranked ones, they are left out when they do not fit.
OPENING_PASSAGES: Final = _heuristics.integer("OPENING_PASSAGES", 1, 100)

refuse_unread(_settings, _heuristics)
