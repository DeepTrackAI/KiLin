"""Expose the registered ``find_fact`` tool.

The tool finds a fact, or a complete list, in one document or in all of them.

Key Features
------------

- **Complete or quick**

    Every passage is read. The user can choose a quick answer from the most
    relevant ones instead.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``FactSettings`` and ``parse_settings``

    The settings, and their check.

- ``source_policies``

    Which files the settings let the tool read.

- ``run``

    Answer one question.

- ``fact_prompt`` and ``ranked_prompt``

    The prompts that answer from what was found, or from ranked passages.

Examples
--------
>>> from kilin.tools.find_fact import parse_settings
>>> parse_settings({"extra_searches": 0}, "example").extra_searches
0

"""

from kilin.tools import Tool

from .tool import (
    FactSettings,
    fact_prompt,
    parse_settings,
    ranked_prompt,
    run,
    source_policies,
)

__all__ = [
    "PLUGIN",
    "FactSettings",
    "fact_prompt",
    "parse_settings",
    "ranked_prompt",
    "run",
    "source_policies",
]


PLUGIN = Tool(
    name="find_fact",
    summary="Find a specific fact in one paper or every paper by reading "
    "every passage; the user can choose a quick answer instead.",
    parse_settings=parse_settings,
    source_policies=source_policies,
    run=run,
    version="0.3.0",
    api_version=1,
)
