"""Produce a validated paper summary using project-owned templates.

This tool package owns its code, ``defaults.json`` and shipped Markdown
templates. A project type may override the tool's ordinary settings; only
its selected packaged template is installed in a new project's workspace.
Shared model execution, output handling, and planning remain private
infrastructure in ``kilin.tools`` rather than other executable tools.

Key Features
------------

- **Tool-local configuration**

    Validate per-tool defaults and merge project-type settings explicitly.

- **Own packaged resources**

    Declare template files for project creation without GUI involvement.

- **Report validation**

    Parse templates, check report structure, and preserve user edits.

Module Structure
----------------

- ``PLUGIN``

    Versioned descriptor discovered by the tool registry.

- ``SummarySettings``, ``parse_settings``, ``run`` and
  ``workspace_resources``

    Validated tool settings, execution, and packaged resource selection.

- ``SHIPPED_TEMPLATES_DIR``, ``load_template``, ``parse_template`` and
  ``check_report``

    The templates of this package, and the checks with its limits.

- ``REFERENCE_LAYOUT`` and ``paper_citation``

    How the reference list of a paper is read, and how it is cited.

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
