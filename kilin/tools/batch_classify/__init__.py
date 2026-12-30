"""Expose the registered ``batch_classify`` tool.

The tool finds every exact mention of a term and sorts the mentions into
groups.

Key Features
------------

- **Exact counts**

    Code finds and counts the mentions. The answering model only sorts them.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``ClassifySettings`` and ``parse_settings``

    The settings, and their check.

- ``run``

    Answer one question.

- ``Label`` and ``UNCLEAR``

    The group of a mention with the reason, and the group of unclear ones.

- ``validated_categories`` and ``parse_labels``

    The groups that the router model proposes, and the labels that the
    answering model gives, as far as they can be used.

Examples
--------
>>> from kilin.tools.batch_classify import parse_labels
>>> reply = '[{"id": 1, "category": "own code", "reason": "we wrote"}]'
>>> parse_labels(reply, [1], ["own code", "citation"])[1].category
'own code'

"""

from kilin.tools import Tool

from .tool import (
    UNCLEAR,
    ClassifySettings,
    Label,
    parse_settings,
    run,
    parse_labels,
    validated_categories,
)

__all__ = [
    "PLUGIN",
    "UNCLEAR",
    "ClassifySettings",
    "Label",
    "parse_settings",
    "run",
    "parse_labels",
    "validated_categories",
]


PLUGIN = Tool(
    name="batch_classify",
    summary="Sort every exact mention into categories with the answering "
    "model, and count each category.",
    parse_settings=parse_settings,
    run=run,
    second_opinion=True,
    repetitive_replies=True,
    version="0.2.1",
    api_version=1,
)
