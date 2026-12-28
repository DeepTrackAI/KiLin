"""Expose the registered ``batch_review`` tool.

The tool reads one whole document and answers a question about it.

Key Features
------------

- **Complete reading**

    The document is read in parts. The answer is written from notes that cite
    its passages.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``ReviewSettings`` and ``parse_settings``

    The settings, and their check.

- ``source_policies``

    Which files the settings let the tool read.

- ``run``

    Answer one question.

- ``answer_prompt``

    The prompts that answer the question from the notes.

Examples
--------
>>> from kilin.tools.batch_review import parse_settings
>>> parse_settings({"part_tokens": 4000}, "example").part_tokens
4000

"""

from kilin.tools import Tool

from .tool import (
    ReviewSettings,
    answer_prompt,
    parse_settings,
    source_policies,
    run,
)

__all__ = [
    "source_policies",
    "PLUGIN",
    "ReviewSettings",
    "answer_prompt",
    "parse_settings",
    "run",
]


PLUGIN = Tool(
    name="batch_review",
    summary="Read one whole document in parts, taking notes with passage "
    "numbers, then answer from the notes.",
    parse_settings=parse_settings,
    source_policies=source_policies,
    run=run,
    version="0.3.0",
    api_version=1,
)
