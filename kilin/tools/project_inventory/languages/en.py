"""Name types of files in English.

Key Features
------------
- Words for a type of file in a message, and its name in the answer.
- Questions for a list, and for files without readable text.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.tools.project_inventory.languages.en import TYPE_WORDS
>>> TYPE_WORDS["notebooks"]
('.ipynb',)

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "LIST_WORDS", "R_FILES", "TEXT_FILES", "TYPE_NAMES", "TYPE_WORDS",
    "UNREADABLE_WORDS", "WORD_FILES",
]

# Words that name file types, mapped to suffixes.
TYPE_WORDS: Final[dict[str, tuple[str, ...]]] = {
    "pdf": (".pdf",),
    "pdfs": (".pdf",),
    "markdown": (".md",),
    "readme": (".md",),
    "readmes": (".md",),
    "txt": (".txt",),
    "doc": (".doc",),
    "docx": (".docx",),
    "latex": (".tex",),
    "tex": (".tex",),
    "bib": (".bib",),
    "bibtex": (".bib",),
    "bbl": (".bbl",),
    "bibliographies": (".bib", ".bbl"),
    "notebook": (".ipynb",),
    "notebooks": (".ipynb",),
    "python": (".py",),
    "matlab": (".m",),
    "script": (".py", ".m", ".js", ".r"),
    "scripts": (".py", ".m", ".js", ".r"),
    "javascript": (".js",),
    "js": (".js",),
    "json": (".json",),
    "html": (".html",),
    "webpage": (".html",),
    "webpages": (".html",),
}
# "Text" alone is too common ("searchable text"); "text files" counts.
TEXT_FILES: Final[re.Pattern[str]] = re.compile(r"\btext files?\b")
# "Word" alone is too common ("the word MRI"); "Word files" counts.
WORD_FILES: Final[re.Pattern[str]] = re.compile(
    r"\bword (?:files?|documents?|docs?)\b")
# "R" alone is too common; "R files" and "R scripts" count.
R_FILES: Final[re.Pattern[str]] = re.compile(
    r"\br (?:files?|scripts?|code)\b")
# How the answer names each suffix.
TYPE_NAMES: Final[dict[str, str]] = {
    ".pdf": "PDF",
    ".md": "Markdown",
    ".txt": "text",
    ".doc": "Word",
    ".docx": "Word",
    ".tex": "LaTeX",
    ".bib": "BibTeX",
    ".bbl": "LaTeX bibliography",
    ".ipynb": "notebook",
    ".py": "Python",
    ".m": "MATLAB",
    ".js": "JavaScript",
    ".json": "JSON",
    ".html": "HTML",
    ".r": "R",
}
# Questions about files that could not be read list only those files.
UNREADABLE_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(no (searchable )?text|not (been )?indexed|unindexed|failed|"
    r"could ?n[o']t be read|unreadable|missing text|empty)\b",
    flags=re.I,
)
# Questions with these words get a file list even when not narrowed.
LIST_WORDS: Final[re.Pattern[str]] = re.compile(
    r"\b(list|which|what files|show|name|names|enumerate)\b", flags=re.I
)
