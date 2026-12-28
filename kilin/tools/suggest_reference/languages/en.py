"""Recognize in English what needs a reference, and present the papers.

Key Features
------------
- "Which paper should I cite for BRAPH2?".
- Words that belong to the name of a thing, and words that name nothing.
- The answer: how many papers could be cited, and what the user has to check.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.
Words in braces, such as ``{name}``, are filled in. A pair of texts is for one
thing and for several.

Examples
--------
>>> from kilin.tools.suggest_reference.languages.en import ARTICLE
>>> ARTICLE.sub("", "the BRAPH toolbox")
'BRAPH toolbox'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ABOUT_STARS", "ARTICLE", "CANCELLED", "CONFIRMED", "CONTEXT",
    "INCONCLUSIVE", "IT_SAYS", "LOOKING_FOR", "NAME_KINDS", "NAME_REQUEST",
    "NONE", "NONE_CONFIRMED", "NOT_NAMES", "NO_OTHER_PAPERS", "NO_PAPERS",
    "NO_STATEMENT", "ONE_TO_CHECK", "OTHERS", "QUICK", "RELATED_SOURCE",
    "SOME_CONFIRMED", "STATEMENT", "TO_CHECK", "WITHOUT_QUOTE",
]

# A request for the paper that introduces a named software, method or
# dataset: "which paper should I cite for BRAPH2?", "the reference for
# TrackMate in my paper", "the article that introduced U-Net".
NAME_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:cite|citation|reference|source)s?\s+(?:for|of)\s+"
    r"|\bcite\s+"
    r"|\b(?:paper|article|publication|work|study)\s+(?:that\s+|which\s+)?"
    r"(?:introduce[sd]?|present(?:s|ed)?|propose[sd]?)\s+)"
    r"(?P<name>[^:\"“”«»?!]+?)"
    r"(?:\s+(?:in|for)\s+(?:my|our|the|a|this)\s+\w+)?\s*[?!.]*\s*$",
    re.IGNORECASE,
)
# In front of a name: "the BRAPH toolbox".
ARTICLE: Final[re.Pattern[str]] = re.compile(
    r"^(?:the|a|an)\s+", re.IGNORECASE)
# Words a name may contain besides its own: what kind of thing it is.
NAME_KINDS: Final[frozenset[str]] = frozenset({
    "software", "toolbox", "toolkit", "package", "library", "framework",
    "tool", "method", "model", "algorithm", "dataset", "database",
    "atlas", "pipeline", "platform", "program", "plugin", "plug-in",
    "version", "network", "architecture",
})
# Words that point back at text rather than name something ("cite this").
NOT_NAMES: Final[frozenset[str]] = frozenset({
    "this", "that", "these", "those", "it", "them", "my", "our", "its",
    "i", "me",
})

# What the tool answers.
# Nothing can be checked.
NO_PAPERS: Final[str] = "The project has no eligible indexed paper to check."
NO_OTHER_PAPERS: Final[str] = (
    "The project has no other paper to check the statement against."
)
NO_STATEMENT: Final[str] = (
    "Which sentence needs a reference? Write it after a colon, for example: "
    "suggest a reference for: anomalous diffusion is common in living cells."
)
CANCELLED: Final[str] = (
    "Not checked (cancelled). The papers most related to the statement are "
    "{papers}."
)
# The first line.
STATEMENT: Final[str] = "**Statement:** “{statement}”"
LOOKING_FOR: Final[str] = "**Looking for:** the paper that introduces {name}"
# Above the papers: all with a quote, none, or some.
CONFIRMED: Final[tuple[str, str]] = (
    "**The paper checked could be cited for it:**",
    "**{confirmed} of the {number} papers checked could be cited for it:**",
)
# The only paper, without a quote.
ONE_TO_CHECK: Final[str] = (
    "**The paper checked may support it, but no quotation confirms this. "
    "Please check it:**"
)
NONE_CONFIRMED: Final[tuple[str, str]] = (
    "**No paper checked is confirmed by a quotation, but {number} of the "
    "{checked} may support it, if you check it:**",
    "**No paper checked is confirmed by a quotation, but {number} of the "
    "{checked} may support it, if you check them:**",
)
SOME_CONFIRMED: Final[tuple[str, str]] = (
    "**{confirmed} of the {checked} papers checked could be cited for it, "
    "and {number} more may be, if you check it:**",
    "**{confirmed} of the {checked} papers checked could be cited for it, "
    "and {number} more may be, if you check them:**",
)
# Above the papers without a quote.
TO_CHECK: Final[str] = "**To check:** {why}"
WITHOUT_QUOTE: Final[str] = (
    "judged to support it, but no quote from the paper's passages confirms "
    "it, so the verdict rests on the model alone and is not rated."
)
NONE: Final[tuple[str, str]] = (
    "No direct or partial support was established in the paper checked. This "
    "does not establish that it does not support the statement. Only the "
    "project's files are searched: add the paper you have in mind to the "
    "project to check it.",
    "No direct or partial support was established among the {number} papers "
    "checked. This does not establish that none supports the statement. Only "
    "the project's files are searched: add the paper you have in mind to the "
    "project to check it.",
)
CONTEXT: Final[str] = (
    "**Contextual or methodological references, not direct claim support:**"
)
# In front of a quote, from the paper itself or from a file that belongs to it.
IT_SAYS: Final[str] = "It says"
RELATED_SOURCE: Final[str] = "Related source `{path}`"
# The last lines.
ABOUT_STARS: Final[str] = (
    "*Stars and scores in parentheses (out of 100) indicate heuristic "
    "citation suitability, based on the support verdict, confirmed evidence, "
    "and textual overlap; they are not probabilities or paper-quality "
    "ratings.*"
)
INCONCLUSIVE: Final[tuple[str, str]] = (
    "*{number} assessment was inconclusive (unclear, failed, no text, or no "
    "matching passage).*",
    "*{number} assessments were inconclusive (unclear, failed, no text, or "
    "no matching passage).*",
)
OTHERS: Final[str] = "Also checked: {papers}."
QUICK: Final[tuple[str, str]] = (
    "Only the most related of {total} papers was checked (the quick version).",
    "Only the {number} most related of {total} papers were checked (the quick "
    "version).",
)
