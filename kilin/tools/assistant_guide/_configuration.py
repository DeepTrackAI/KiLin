"""Validate the defaults owned by the assistant_guide tool.

Unknown configuration keys and incorrect types are rejected at import.
Project-type values override only the per-tool SETTINGS defaults.

Key Features
------------

- **Isolated configuration**

    Read and validate the tool-local JSON file.

Module Structure
----------------

- ``DEFAULT_MAX_LISTED``

    Validated default number of listed examples.

Examples
--------
>>> from kilin.tools.assistant_guide import _configuration
>>> bool(_configuration._DEFAULTS)
True

"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from kilin.tools._defaults import (
    load_tool_defaults,
    require_int,
    require_keys,
    require_section,
)

__all__ = [
    "DEFAULT_MAX_LISTED",
]

_DEFAULTS = load_tool_defaults(Path(__file__).with_name("defaults.json"))
require_keys(_DEFAULTS, {"SETTINGS"}, "assistant_guide")
_SETTINGS = require_section(_DEFAULTS, "SETTINGS", "assistant_guide")
require_keys(_SETTINGS, {"MAX_LISTED"}, "assistant_guide.SETTINGS")
DEFAULT_MAX_LISTED: Final[int] = require_int(
    _SETTINGS, "MAX_LISTED", "assistant_guide.SETTINGS", 1, 100
)
