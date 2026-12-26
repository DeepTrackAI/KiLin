"""Expose the registered ``scan_and_list`` tool.

Its implementation and configuration are local to this package.
Common algorithms are provided by private ``kilin.tools._shared``
modules, not by other registered tools.

Key Features
------------

- **Tool execution**

    Parse validated settings and execute the named tool.

- **Independent defaults**

    Read this package's ``defaults.json`` configuration.

Module Structure
----------------

- ``PLUGIN``

    Versioned descriptor discovered by the tool registry.

- ``parse_settings`` and ``run``

    The registry entry points for this tool.

Examples
--------
>>> from kilin.tools.scan_and_list import parse_settings
>>> callable(parse_settings)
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
    version="0.1.0",
    api_version=1,
)
