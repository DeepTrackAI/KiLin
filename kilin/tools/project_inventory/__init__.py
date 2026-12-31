"""Expose the registered ``project_inventory`` tool.

The tool counts and lists the files of a project.

Key Features
------------

- **Exact counts**

    The numbers come from the list of selected files and the index. No model
    is asked.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``InventorySettings`` and ``parse_settings``

    The settings, and their check.

- ``run``

    Answer one question.

- ``file_types_in``

    The types of files that a question names.

Examples
--------
>>> from kilin.tools.project_inventory import file_types_in
>>> file_types_in("How many notebooks are there?")
('.ipynb',)

"""

from kilin.tools import Tool

from .tool import (
    InventorySettings,
    file_types_in,
    parse_settings,
    run,
)

__all__ = [
    "PLUGIN",
    "InventorySettings",
    "file_types_in",
    "parse_settings",
    "run",
]


PLUGIN = Tool(
    name="project_inventory",
    summary="Count and list the project's files by type and folder, with "
    "which have searchable text.",
    parse_settings=parse_settings,
    run=run,
    second_opinion=True,
    version="0.2.1",
    api_version=1,
)
