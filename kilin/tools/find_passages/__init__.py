"""Expose the registered ``find_passages`` tool.

The tool lists the sentences about a topic, or the files that have such
sentences.

Key Features
------------

- **Words of the documents**

    Every sentence is read, and those about the topic are copied word for
    word.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``PassageSettings`` and ``parse_settings``

    The settings, and their check.

- ``run``

    Answer one question.

- ``topic_prompt`` and ``judge_prompt``

    The prompts that ask for the topic, and for the sentences about it.

- ``split_sentences``

    The sentences of some passages, from ``kilin.tools._shared.sentences``.

Examples
--------
>>> from kilin.tools.find_passages import parse_settings
>>> parse_settings({"max_listed": 20}, "example").max_listed
20

"""

from kilin.tools import Tool

from kilin.tools._shared.sentences import split_sentences
from .tool import (
    PassageSettings,
    judge_prompt,
    parse_settings,
    run,
    topic_prompt,
)

__all__ = [
    "PLUGIN",
    "PassageSettings",
    "judge_prompt",
    "parse_settings",
    "run",
    "split_sentences",
    "topic_prompt",
]


PLUGIN = Tool(
    name="find_passages",
    summary="Read every sentence in scope and list the ones about a topic, "
    "copied word for word.",
    parse_settings=parse_settings,
    run=run,
    second_opinion=True,
    version="0.3.1",
    api_version=1,
)
