"""Expose the registered ``paper_overview`` tool.

The tool summarizes one paper in the chat.

Key Features
------------

- **The right paper**

    When it is not clear which paper is meant, the user chooses.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``OverviewSettings`` and ``parse_settings``

    The settings, and their check.

- ``source_policies``

    Which files the settings let the tool read.

- ``run``

    Answer one question.

- ``overview_prompt``

    The prompts that summarize a paper from its passages.

Examples
--------
>>> from kilin.tools.paper_overview import parse_settings
>>> parse_settings({"max_tokens": 4000}, "example").max_tokens
4000

"""

from kilin.tools import Tool

from .tool import (
    OverviewSettings,
    overview_prompt,
    parse_settings,
    source_policies,
    run,
)

__all__ = [
    "source_policies",
    "PLUGIN",
    "OverviewSettings",
    "overview_prompt",
    "parse_settings",
    "run",
]


PLUGIN = Tool(
    name="paper_overview",
    summary="Summarize one paper in the chat; ask which paper when it is "
    "unclear.",
    parse_settings=parse_settings,
    source_policies=source_policies,
    run=run,
    version="0.3.0",
    api_version=1,
)
