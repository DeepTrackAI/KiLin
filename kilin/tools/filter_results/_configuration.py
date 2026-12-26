"""Validate the defaults owned by the filter_results tool.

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

- ``ITEM_NUMBER_TOKENS``

    The value of ``ESTIMATES``.

Examples
--------
>>> from kilin.tools.filter_results import _configuration
>>> _configuration.DEFAULT_BATCH_TOKENS > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools._defaults import read_sections, refuse_unread

__all__ = [
    "DEFAULT_BATCH_TOKENS", "DEFAULT_ITEM_CHARACTERS", "ITEM_NUMBER_TOKENS",
]

_settings, _estimates = read_sections(__file__, "SETTINGS", "ESTIMATES")

DEFAULT_BATCH_TOKENS: Final = _settings.integer("BATCH_TOKENS", 500, 8000)
DEFAULT_ITEM_CHARACTERS: Final = _settings.integer(
    "ITEM_CHARACTERS", 100, 2000
)

# Tokens that the number and the blank line of an item add to a batch.
ITEM_NUMBER_TOKENS: Final = _estimates.integer("ITEM_NUMBER_TOKENS", 0, 100000)

refuse_unread(_settings, _estimates)
