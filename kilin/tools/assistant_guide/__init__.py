"""Expose the registered ``assistant_guide`` tool.

The tool answers "What can you do for me?" with one example question for each
kind of request.

Key Features
------------

- **Examples from the project**

    The questions are about the project's own files. No model writes them.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``GuideSettings`` and ``parse_settings``

    The settings, and their check.

- ``run``

    Answer one question.

Examples
--------
>>> from kilin.tools.assistant_guide import parse_settings
>>> parse_settings({"max_listed": 5}, "example").max_listed
5

"""

from kilin.tools import Tool

from .tool import (
    GuideSettings,
    parse_settings,
    run,
)

__all__ = [
    "PLUGIN",
    "GuideSettings",
    "parse_settings",
    "run",
]


PLUGIN = Tool(
    name="assistant_guide",
    summary="Answer what KíLín can do with one ready-to-send example question "
    "per kind of request, about the project's own files.",
    parse_settings=parse_settings,
    run=run,
    version="0.2.1",
    api_version=1,
)
