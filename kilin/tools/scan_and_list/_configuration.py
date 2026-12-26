"""Validate the defaults owned by the scan_and_list tool.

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

- ``UNSEARCHABLE_EXAMPLES``

    The value of ``HEURISTICS``.

Examples
--------
>>> from kilin.tools.scan_and_list import _configuration
>>> _configuration.DEFAULT_MAX_LISTED > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools._defaults import read_sections, refuse_unread

__all__ = [
    "DEFAULT_CASE_SENSITIVE", "DEFAULT_CONTEXT_LINES", "DEFAULT_MAX_LISTED",
    "DEFAULT_WHOLE_WORDS", "UNSEARCHABLE_EXAMPLES",
]

_settings, _heuristics = read_sections(__file__, "SETTINGS", "HEURISTICS")

DEFAULT_CASE_SENSITIVE: Final = _settings.flag("CASE_SENSITIVE")
DEFAULT_WHOLE_WORDS: Final = _settings.flag("WHOLE_WORDS")
DEFAULT_CONTEXT_LINES: Final = _settings.integer("CONTEXT_LINES", 0, 5)
DEFAULT_MAX_LISTED: Final = _settings.integer("MAX_LISTED", 1, 1000)

# Files without searchable text that the answer names.
UNSEARCHABLE_EXAMPLES: Final = _heuristics.integer(
    "UNSEARCHABLE_EXAMPLES", 0, 100
)

refuse_unread(_settings, _heuristics)
