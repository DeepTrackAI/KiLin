"""Validate the defaults owned by the show_source tool.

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

Examples
--------
>>> from kilin.tools.show_source import _configuration
>>> _configuration.DEFAULT_MAX_PASSAGES > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools._defaults import read_sections, refuse_unread

__all__ = [
    "DEFAULT_CONTEXT_SENTENCES", "DEFAULT_MAX_PASSAGES", "MIN_WORDS",
]

_settings, _heuristics = read_sections(__file__, "SETTINGS", "HEURISTICS")

DEFAULT_CONTEXT_SENTENCES: Final = _settings.integer(
    "CONTEXT_SENTENCES", 0, 10
)
DEFAULT_MAX_PASSAGES: Final = _settings.integer("MAX_PASSAGES", 1, 10)

MIN_WORDS: Final = _heuristics.integer("MIN_WORDS", 1, 100)

refuse_unread(_settings, _heuristics)
