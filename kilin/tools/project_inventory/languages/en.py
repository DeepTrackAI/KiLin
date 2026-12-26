"""Tell in English which files a project has.

Key Features
------------
- Words for a type of file in a message, and its name in the answer.
- Questions for a list, and for files without readable text.
- The answer: how many files there are, of which types, and in which folders.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.
Words in braces, such as ``{name}``, are filled in. A pair of texts is for one
thing and for several.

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
    "ALL_SEARCHABLE", "BY_FOLDER", "BY_TYPE", "FILES", "FILES_OF_TYPE",
    "IN_FOLDERS", "LIST_WORDS", "MORE_FILES", "MORE_FOLDERS", "NOTE",
    "NOT_SEARCHABLE", "NO_ENDING", "PARTS", "R_FILES", "SOME_SEARCHABLE",
    "SOURCE_FILES", "TEXT_FILES", "TOP_LEVEL", "TYPE_NAMES", "TYPE_WORDS",
    "UNREADABLE_WORDS", "WITHOUT_TEXT", "WORD_FILES",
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

# What the tool answers.
SOURCE_FILES: Final[tuple[str, str]] = (
    "{number} source file", "{number} source files")
ALL_SEARCHABLE: Final[str] = (
    "This project has **{files}**, all with searchable text."
)
SOME_SEARCHABLE: Final[str] = (
    "This project has **{files}**; {searchable} have searchable text and "
    "{others} do not."
)
# Titles of the lists.
BY_TYPE: Final[str] = "**By type**"
BY_FOLDER: Final[str] = "**By folder**"
WITHOUT_TEXT: Final[str] = "**No searchable text**"
# Files that are in no folder.
TOP_LEVEL: Final[str] = "(top level)"
# A file without an ending.
NO_ENDING: Final[str] = "no extension"
# The title of a list that the user asked for: "3 PDF files in papers".
FILES: Final[str] = "files"
FILES_OF_TYPE: Final[str] = "{types} files"
IN_FOLDERS: Final[str] = "{files} in {folders}"
# How much of a file can be searched.
PARTS: Final[str] = "{number} parts"
NOT_SEARCHABLE: Final[str] = "no searchable text"
# The rest of a long list.
MORE_FOLDERS: Final[str] = "- and {number} more folders"
MORE_FILES: Final[str] = "- and {number} more"
# The last line.
NOTE: Final[str] = (
    "Counts are of files KíLín selected for this project; a folder of PDFs "
    "can hold tutorials as well as papers."
)
