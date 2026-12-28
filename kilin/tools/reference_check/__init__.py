"""Expose the registered ``reference_check`` tool.

The tool compares the list of references of a paper with the files of the
project, and finds where each reference is cited.

Key Features
------------

- **Claims**

    It also judges whether a cited paper supports the sentence that cites it.
    Only this step asks the answering model.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``ReferenceCheckSettings`` and ``parse_settings``

    The settings, and their check.

- ``source_policies``

    Which files the settings let the tool read.

- ``run``

    Answer one question.

- ``check_references`` and ``ReferenceReport``

    The part of the check that needs no model, and its result.

- ``report_claims``

    The sentences of a result that can be judged.

Examples
--------
>>> from kilin.tools.reference_check import parse_settings
>>> parse_settings({"passages": 3}, "example").passages
3

"""

from kilin.tools import Tool
from .tool import (
    ReferenceCheckSettings,
    ReferenceReport,
    check_references,
    parse_settings,
    source_policies,
    report_claims,
    run,
)

__all__ = [
    "PLUGIN",
    "ReferenceCheckSettings",
    "ReferenceReport",
    "check_references",
    "parse_settings",
    "source_policies",
    "report_claims",
    "run",
]


PLUGIN = Tool(
    name="reference_check",
    summary="Check one paper's reference list against the project's files, "
    "find where each reference is cited, optionally check claims, "
    "and give offline or explicitly authorized online links for "
    "missing works; save the report to outputs/.",
    parse_settings=parse_settings,
    run=run,
    source_policies=source_policies,
    version="0.3.0",
    api_version=1,
)
