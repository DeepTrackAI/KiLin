"""Read report templates and check reports with this tool's limits.

The module also names the folder with the templates that the tool ships.

Key Features
------------

- **Shared format**

    The format of a template, its parser and the checks of a report are those
    of the other report tool (``kilin.tools._shared.report_templates``), with
    the limits in ``_configuration.TEMPLATE_RULES``.

Module Structure
----------------

- ``SHIPPED_TEMPLATES_DIR``

    The research briefing, the popular science and technical summaries, the
    experimental protocol, and the guide to the format.

- ``load_template``, ``parse_template``, ``section_problem`` and
  ``check_report``

    The shared functions with this tool's limits.

Examples
--------
>>> from kilin.tools.generate_paper_summary._report_template import (
...     SHIPPED_TEMPLATES_DIR, check_report, load_template,
... )
>>> template = load_template("research_briefing", SHIPPED_TEMPLATES_DIR)
>>> template.headline_characters
90
>>> check = check_report("# Headline\\n\\n## The Bio\\nText.", template)
>>> check.valid
False

"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from kilin.tools._shared import report_templates as _shared
from kilin.tools._shared.report_templates import (
    ReportCheck, ReportTemplate, TemplateSection,
)
from ._configuration import TEMPLATE_RULES

__all__ = [
    "SHIPPED_TEMPLATES_DIR",
    "check_report",
    "load_template",
    "parse_template",
    "section_problem",
]

# Templates shipped with KíLín; the core selects relevant files.
SHIPPED_TEMPLATES_DIR: Final[Path] = Path(__file__).parent / "templates"


def load_template(name: str, directory: Path) -> ReportTemplate:
    """Read and validate one template file with this tool's limits.

    Parameters
    ----------
    name: str
        Template ID, such as ``"research_briefing"``.
    directory: pathlib.Path
        Explicit project-owned template folder.

    Returns
    -------
    ReportTemplate
        The template (``kilin.tools._shared.report_templates``).

    Raises
    ------
    ValueError
        If there is no such file, or it breaks a rule of the format.

    """

    return _shared.load_template(name, directory, TEMPLATE_RULES)


def parse_template(text: str, name: str) -> ReportTemplate:
    """Read and validate a template's text with this tool's limits.

    Parameters
    ----------
    text: str
        The template's Markdown.
    name: str
        Template ID, used in the result and in error messages.

    Returns
    -------
    ReportTemplate
        The validated template.

    Raises
    ------
    ValueError
        If the text breaks a rule of the format.

    """

    return _shared.parse_template(text, name, TEMPLATE_RULES)


def section_problem(section: TemplateSection, content: str) -> str | None:
    """Describe what is wrong with one section's content, if anything.

    Parameters
    ----------
    section: TemplateSection
        The template section.
    content: str
        The section's content, without its heading.

    Returns
    -------
    str | None
        The problem, or None when the content is within its limits.

    """

    return _shared.section_problem(section, content, TEMPLATE_RULES)


def check_report(markdown: str, template: ReportTemplate) -> ReportCheck:
    """Check a Markdown report against its template with this tool's limits.

    Parameters
    ----------
    markdown: str
        The report.
    template: ReportTemplate
        The template.

    Returns
    -------
    ReportCheck
        The result (``kilin.tools._shared.report_templates``).

    """

    return _shared.check_report(markdown, template, TEMPLATE_RULES)
