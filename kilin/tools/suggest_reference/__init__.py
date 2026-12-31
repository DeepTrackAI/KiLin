"""Expose the registered ``suggest_reference`` tool.

The tool finds papers of the project that could be cited for a statement.

Key Features
------------

- **Judged as in the reference check**

    A paper is judged by the service that ``reference_check`` uses, too:
    ``kilin.tools._shared.claims``.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``SuggestReferenceSettings`` and ``parse_settings``

    The settings, and their check.

- ``source_policies``

    Which files the settings let the tool read.

- ``run``

    Answer one question.

- ``request_of``

    The statement of a question, or the name whose paper it asks for.

- ``named_subject`` and ``name_statement``

    Such a name ("cite for BRAPH2"), and the statement that a paper introduces
    it.

- ``candidate_files`` and ``chat_answer``

    The papers that are worth checking, and the answer.

Examples
--------
>>> from kilin.tools.suggest_reference import named_subject
>>> named_subject("Which paper should I cite for BRAPH2?")
'BRAPH2'

"""

from kilin.tools import Tool

from .tool import (
    SuggestReferenceSettings,
    candidate_files,
    name_statement,
    named_subject,
    parse_settings,
    source_policies,
    request_of,
    run,
)

__all__ = [
    "PLUGIN",
    "SuggestReferenceSettings",
    "candidate_files",
    "name_statement",
    "named_subject",
    "parse_settings",
    "source_policies",
    "request_of",
    "run",
]


PLUGIN = Tool(
    name="suggest_reference",
    summary="Find the papers in the project that could be cited for a "
    "statement, judging each with a quote from its own passages.",
    parse_settings=parse_settings,
    run=run,
    second_opinion=True,
    source_policies=source_policies,
    version="0.3.1",
    api_version=1,
)
