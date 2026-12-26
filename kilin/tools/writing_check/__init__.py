"""Expose the registered ``writing_check`` tool.

The tool checks the grammar and style of one document, or of a part of it.

Key Features
------------

- **Suggestions only**

    It lists changes and does not change the document.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``WritingCheckSettings`` and ``parse_settings``

    The settings, and their check.

- ``run``

    Answer one question.

Examples
--------
>>> from kilin.tools.writing_check import parse_settings
>>> parse_settings({"level": "grammar"}, "example").level
'grammar'

"""

from kilin.tools import Tool
from ._followup import asks_rewrite
from .tool import (
    WritingCheckSettings,
    parse_settings,
    run,
)

__all__ = [
    "PLUGIN",
    "WritingCheckSettings",
    "parse_settings",
    "run",
]


PLUGIN = Tool(
    name="writing_check",
    summary="Check the grammar and style of one document or part of it, "
    "paragraph by paragraph, and suggest changes without making them; "
    "save the report to outputs/.",
    parse_settings=parse_settings,
    run=run,
    follows_up_when=asks_rewrite,
    version="0.3.0",
    api_version=1,
)
