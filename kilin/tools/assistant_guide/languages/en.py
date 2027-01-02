"""Tell in English what KíLín can do, and how to add files.

Key Features
------------
- The parts of the answer to "What can you do for me?".
- The steps for adding and removing files.
- Words for a question about files.

Module Structure
----------------
The comment above a constant tells what it is for. The code uses the names in
``__all__``. Names with an underscore are parts of the patterns below them.

Examples
--------
>>> from kilin.tools.assistant_guide.languages.en import FILE_ACTION
>>> FILE_ACTION.search("How do I upload my papers?")[0]
'upload'

"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "ABOUT_SOURCES", "CLOSING", "FILE_ACTION", "FILE_STEPS", "FILE_USE",
    "MORE_SOURCES", "NOW_ASK", "NO_EXAMPLES", "NO_SOURCES", "NO_SOURCES_YET",
    "REMEMBERS", "WITHOUT_SOURCES", "WITH_SOURCES",
]

# With sources: the examples, then how to add more files.
WITH_SOURCES: Final[str] = (
    "Here is what I can do with the files in this project, with one "
    "example for each kind of request. Copy an example into the question "
    "box and send it to try it:"
)
# Behind the examples.
CLOSING: Final[str] = (
    "You can also ask your own question in your own words; I pick the "
    "right kind of request for it."
)
# What else is worth to know, whatever the project type.
REMEMBERS: Final[str] = (
    "I also remember what you tell me: write \u201cFrom now on, answer in "
    "short sentences.\u201d or \u201cWe decided to use the 532 nm "
    "laser.\u201d, or click **Remember this** below a message or an answer. "
    "It then holds in this chat, or in the whole project if you choose so."
)
# In front of the steps, if there are files already.
MORE_SOURCES: Final[str] = "To add more files:"
# How to add and remove files; ends every answer.
FILE_STEPS: Final[tuple[str, ...]] = (
    "1. Drag files or folders onto **sources** in the Workspace panel on "
    "the right.",
    "2. Or click **+** in the message box, choose **Attach file** or "
    "**Attach folder**, and send your question.",
    "",
    "To remove a file, right-click it under **sources** and choose "
    "**Delete**.",
)
# Without sources: the steps, then the project type's fixed suggestions.
NO_SOURCES: Final[str] = (
    "This project has no sources yet, so I cannot answer from your files. "
    "To add them:"
)
# Sources can exist even when no question template can be filled.
NO_EXAMPLES: Final[str] = (
    "This project has sources, but no source-specific example questions "
    "are available yet. You can still ask about the indexed files."
)
# In front of the fixed suggestions of the project type.
WITHOUT_SOURCES: Final[str] = "Here are the kinds of things you can ask:"
# A question about files, such as "How do I add my papers?": what sources
# are and the steps only.
NO_SOURCES_YET: Final[str] = "This project has no sources yet."
# What sources are, for a question about files.
ABOUT_SOURCES: Final[str] = (
    "Sources are the files I read and answer from. When you add them, I "
    "copy them into this project and index them so I can search them; "
    "your original files are not changed. To add files:"
)
# Behind the steps, for such a question and in a project without sources.
NOW_ASK: Final[str] = (
    'Once they are indexed, ask "What can you do for me?" to see example '
    "questions about your own files."
)
# A question about files rather than about KíLín in general: it names an
# action on files, such as "how to drag files".
FILE_ACTION: Final[re.Pattern[str]] = re.compile(
    r"\b(add|adding|upload|uploading|import|attach|drag|drop|remove|delete"
    r"|put|place)\b",
    re.IGNORECASE,
)
# Or it asks what they are, or what becomes of them: "What do you mean by
# sources?", "What do you do with my papers?". Not "What can you do with my
# papers?" or "How can you help me to review a paper?".
FILE_USE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:mean|happens?\s+(?:with|to)"
    r"|(?:do|does|will)\s+\w+\s+do\s+(?:with|to))\b"
    r".*\b(?:files?|folders?|papers?|pdfs?|documents?|sources?)\b",
    re.IGNORECASE,
)
