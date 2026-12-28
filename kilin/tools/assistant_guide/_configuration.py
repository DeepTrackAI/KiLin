"""Validate the defaults owned by the assistant_guide tool.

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

- ``DEFAULT_MAX_LISTED``

    The value of ``SETTINGS``.

Examples
--------
>>> from kilin.tools.assistant_guide import _configuration
>>> _configuration.DEFAULT_MAX_LISTED > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools._defaults import read_sections, refuse_unread

__all__ = [
    "DEFAULT_MAX_LISTED",
]

(_settings,) = read_sections(__file__, "SETTINGS")

DEFAULT_MAX_LISTED: Final = _settings.integer("MAX_LISTED", 1, 100)

refuse_unread(_settings)
