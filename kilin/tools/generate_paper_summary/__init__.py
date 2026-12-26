"""Produce a validated paper summary using project-owned templates.

The tool reads one paper, writes a report on it by a template, checks the
report, and saves it.

Key Features
------------

- **Templates of the project**

    A new project gets the templates of this package that its project type
    uses. The user can change, add and delete them.

Module Structure
----------------

- ``PLUGIN``

    What KíLín reads to find the tool: its name, versions and functions.

- ``SummarySettings`` and ``parse_settings``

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

- ``TEMPLATE_CHOOSE``, ``choose_template`` and ``template_names``

    The setting that leaves the choice to the question and the user, the
    choice, and the names of the templates in a folder.

- ``templates_answer``

    The answer to a question about the templates.

- ``load_template``, ``parse_template`` and ``check_report``

    Read a template and check a report, with the limits of this tool.

- ``paper_citation`` and ``REFERENCE_LAYOUT``

    How a paper is cited, and how its list of references is read.

Examples
--------
>>> from kilin.tools.generate_paper_summary import parse_settings
>>> parse_settings({}, "example").template
'research_briefing'

"""

from kilin.tools import Tool

from kilin.tools._shared.report_templates import template_names
from ._report_template import (
    SHIPPED_TEMPLATES_DIR,
    check_report,
    load_template,
    parse_template,
)
from .tool import (
    REFERENCE_LAYOUT,
    TEMPLATE_CHOOSE,
    SummarySettings,
    choose_template,
    paper_citation,
    parse_settings,
    source_policies,
    routing,
    run,
    templates_answer,
    workspace_resources,
)

__all__ = [
    "source_policies",
    "PLUGIN",
    "REFERENCE_LAYOUT",
    "SHIPPED_TEMPLATES_DIR",
    "SummarySettings",
    "TEMPLATE_CHOOSE",
    "check_report",
    "choose_template",
    "load_template",
    "paper_citation",
    "parse_settings",
    "parse_template",
    "routing",
    "run",
    "template_names",
    "templates_answer",
    "workspace_resources",
]


PLUGIN = Tool(
    name="generate_paper_summary",
    summary="Summarize one paper with a report template, check the structure, "
    "and save the Markdown to outputs/.",
    parse_settings=parse_settings,
    source_policies=source_policies,
    run=run,
    routing=routing,
    workspace_resources=workspace_resources,
    version="0.3.0",
    api_version=1,
)
