"""Give the search for a reference its words in the chosen language.

Key Features
------------
- The words and answers of the tool stand in one file for each language.
- They follow the languages that ``kilin.languages`` has for messages and for
  documents. Without the chosen one, the tool uses its English words.

Module Structure
----------------
- ``MESSAGES``

    What users write, and what the tool answers without a model.

- ``DOCUMENTS``

    The text of documents.

Examples
--------
>>> from kilin.tools.suggest_reference.languages import MESSAGES
>>> MESSAGES.NAME_REQUEST.search("Which paper do I cite for BRAPH2?")["name"]
'BRAPH2'

"""

from __future__ import annotations

from typing import Final

from kilin.languages import of_documents, of_messages

from . import en

__all__ = ["DOCUMENTS", "MESSAGES"]

_LANGUAGES: Final = {"en": en}
MESSAGES: Final = of_messages(_LANGUAGES)
DOCUMENTS: Final = of_documents(_LANGUAGES)
