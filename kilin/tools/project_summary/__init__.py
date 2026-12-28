"""Expose the registered ``project_summary`` tool.

The tool writes one report on all the documents of a project by a project
template (``scope: project``).

Key Features
------------

- **Notes on each document**

    The tool reads an excerpt of each document, takes notes, and writes the
    report from them.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``ProjectSummarySettings`` and ``parse_settings``

    The settings, and their check.

- ``source_policies``

    Which files the settings let the tool read.

- ``run``

    Answer one question.

- ``routing``

    The words and the description by which the router finds the project's
    templates.

- ``workspace_resources`` and ``SHIPPED_TEMPLATES_DIR``

    The templates that a new project gets, and the folder of this package they
    come from.

- ``TEMPLATE_CHOOSE``, ``choose_template`` and ``project_templates``

    The setting that leaves the choice to the question and the user, the
    choice, and the templates to choose from.

Examples
--------
>>> from kilin.tools.project_summary import parse_settings
>>> parse_settings({"max_documents": 10}, "example").max_documents
10

"""

from kilin.tools import Tool
from .tool import (
    SHIPPED_TEMPLATES_DIR,
    TEMPLATE_CHOOSE,
    ProjectSummarySettings,
    source_policies,
    choose_template,
    parse_settings,
    project_templates,
    routing,
    run,
    workspace_resources,
)

__all__ = [
    "PLUGIN",
    "SHIPPED_TEMPLATES_DIR",
    "TEMPLATE_CHOOSE",
    "ProjectSummarySettings",
    "source_policies",
    "choose_template",
    "parse_settings",
    "project_templates",
    "routing",
    "run",
    "workspace_resources",
]


PLUGIN = Tool(
    name="project_summary",
    summary="Write one report on all the documents of a project with a "
    "project template, reading every document, and save it to "
    "outputs/.",
    parse_settings=parse_settings,
    run=run,
    source_policies=source_policies,
    routing=routing,
    workspace_resources=workspace_resources,
    version="0.3.0",
    api_version=1,
)
