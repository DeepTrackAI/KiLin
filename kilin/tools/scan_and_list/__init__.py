"""Expose the registered ``scan_and_list`` tool.

The tool lists and counts every exact mention of a term.

Key Features
------------

- **Exact counts**

    Code finds and counts the mentions. The answering model is not asked.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``ScanSettings`` and ``parse_settings``

    The settings, and their check.

- ``run``

    Answer one question.

- ``mention_report``

    The answer for the mentions that a scan found.

- ``quoted_terms``, ``term_pattern``, ``scan_mentions`` and
  ``mention_evidence``

    The terms of a question, the pattern that finds one, the scan, and its
    mentions as evidence, from ``kilin.tools._shared``.

- ``MAX_TERMS``, ``Mention`` and ``MentionScan``

    The most terms of a question, one mention, and the result of a scan.

Examples
--------
>>> from kilin.tools.scan_and_list import quoted_terms, term_pattern
>>> quoted_terms('list all mentions of "XYZ 2"')
('XYZ 2',)
>>> bool(term_pattern("XYZ 2", False, True).search("we used xyz-2"))
True

"""

from kilin.tools import Tool

from kilin.tools._shared.mentions import (
    Mention,
    MentionScan,
    mention_evidence,
    scan_mentions,
)
from kilin.tools._shared.terms import MAX_TERMS, quoted_terms, term_pattern
from .tool import (
    ScanSettings,
    mention_report,
    parse_settings,
    run,
)

__all__ = [
    "MAX_TERMS",
    "PLUGIN",
    "Mention",
    "MentionScan",
    "ScanSettings",
    "mention_evidence",
    "mention_report",
    "parse_settings",
    "quoted_terms",
    "run",
    "scan_mentions",
    "term_pattern",
]


PLUGIN = Tool(
    name="scan_and_list",
    summary="List and count every exact mention of the question's terms.",
    parse_settings=parse_settings,
    run=run,
    second_opinion=True,
    version="0.1.2",
    api_version=1,
)
