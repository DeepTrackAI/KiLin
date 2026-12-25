"""Recognize in English that a message asks for the paper of a thing.

Key Features
------------
- "Which paper should I cite for BRAPH2?".
- Words that belong to the name of a thing, and words that name nothing.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.tools.suggest_reference.languages.en import ARTICLE
>>> ARTICLE.sub("", "the BRAPH toolbox")
'BRAPH toolbox'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["ARTICLE", "NAME_KINDS", "NAME_REQUEST", "NOT_NAMES"]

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
