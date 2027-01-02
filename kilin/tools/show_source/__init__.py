"""Expose the registered ``show_source`` tool.

The tool shows the text that an earlier answer cited, with the sentences around
it, and explains it if the user wants more than to see it.

Key Features
------------

- **No new search**

    It works with the passages that were saved with the answer.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``SourceSettings`` and ``parse_settings``

    The settings, and their check.

- ``run``

    Answer one question.

- ``explain_prompt``

    The prompts that explain the shown text.

- ``newest_listed``

    The earlier turn that is meant, from ``kilin.tools._shared.earlier_turns``.

Examples
--------
>>> from kilin.tools.show_source import parse_settings
>>> parse_settings({"max_passages": 1}, "example").max_passages
1

"""

from kilin.tools import Tool

from kilin.tools._shared.earlier_turns import newest_listed
from .tool import (
    SourceSettings,
    explain_prompt,
    parse_settings,
    run,
)

__all__ = [
    "PLUGIN",
    "SourceSettings",
    "explain_prompt",
    "newest_listed",
    "parse_settings",
    "run",
]


PLUGIN = Tool(
    name="show_source",
    summary="Show the sentence an earlier answer cited, with the sentences "
    "around it, and explain it without searching again.",
    parse_settings=parse_settings,
    run=run,
    follows_up=True,
    second_opinion=True,
    version="0.4.0",
    api_version=1,
)
