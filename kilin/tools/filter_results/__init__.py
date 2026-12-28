"""Expose the registered ``filter_results`` tool.

The tool keeps those items of an earlier answer that match a follow-up
question.

Key Features
------------

- **No new search**

    Only the passages that the earlier answer listed are judged.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``FilterSettings`` and ``parse_settings``

    The settings, and their check.

- ``run``

    Answer one question.

- ``filter_prompt``

    The prompts that ask which items match.

Examples
--------
>>> from kilin.tools.filter_results import parse_settings
>>> parse_settings({"item_characters": 300}, "example").item_characters
300

"""

from kilin.tools import Tool

from .tool import (
    FilterSettings,
    filter_prompt,
    parse_settings,
    run,
)

__all__ = [
    "PLUGIN",
    "FilterSettings",
    "filter_prompt",
    "parse_settings",
    "run",
]


PLUGIN = Tool(
    name="filter_results",
    summary="Judge each item an earlier answer listed and keep those that "
    "match a follow-up.",
    parse_settings=parse_settings,
    run=run,
    follows_up=True,
    version="0.2.0",
    api_version=1,
)
