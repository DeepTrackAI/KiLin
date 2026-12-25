"""Recognize in English what a message says about a report.

Key Features
------------
- A report about one document or about the whole project.
- Questions about the templates of reports.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.languages.en.reports import LIST_TEMPLATES
>>> LIST_TEMPLATES.search("Which templates do we have?") is None
False

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "CHECK_TEMPLATE", "DOCUMENT_SCOPE", "LIST_TEMPLATES", "PROJECT_SCOPE",
    "USES_TEMPLATE",
]

# A report about the whole project: "Summarize all papers".
PROJECT_SCOPE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:whole|entire)\s+(?:project|collection)|"
    r"(?:all|every)\s+(?:of\s+)?(?:the\s+)?"
    r"(?:papers|documents|articles)|"
    r"(?:project|collection)\s+(?:report(?:\s+templates?)?|templates?)|"
    r"summari[sz]e\s+(?:this|the|my|our)\s+(?:project|collection))\b",
    re.I,
)
# A report about one document.
DOCUMENT_SCOPE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:one|single|individual)\s+(?:paper|document|article)|"
    r"(?:paper|document)\s+report)\b", re.I,
)
# In front of the name of a template: "use the template short_report".
USES_TEMPLATE: Final[str] = (
    r"\b(?:use|using|with|template)\s+(?:the\s+)?(?:template\s+)?")
# "Which templates are available?".
LIST_TEMPLATES: Final[re.Pattern[str]] = re.compile(
    r"\b(?:list|which|what|show|available)\b[^\n]{0,40}\btemplates\b"
    r"|\btemplates\b[^\n]{0,40}\b(?:do\s+(?:i|we)\s+have|available)\b",
    re.I,
)
# "Check my template".
CHECK_TEMPLATE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:check|validate|test|verify)\b[^\n]{0,40}\btemplate\b", re.I,
)
