"""Give KíLín the words of a language.

KíLín recognizes by their words what a message asks for, which document it
means and where a section of a paper begins, and it gives some answers without
a model. These words and answers stand here instead of between the code, in one
folder for each language. English, ``en``, is the reference: every other
language has the same files with the same names.

Key Features
------------
- Messages and documents each have their own language, because a user can ask
  in one language about papers in another one.
- A file of a language has only words, patterns and texts, and no logic.
- A tool or a plugin has its own words in its own folder, in the same form.
- One function writes how many there are of something.

Module Structure
----------------
- ``MESSAGES``

    Words of what users write, and of what KíLín answers without a model.

- ``DOCUMENTS``

    Words of the documents.

- ``MESSAGE_LANGUAGE``, ``DOCUMENT_LANGUAGE``

    The languages that are used.

- ``of_messages``, ``of_documents``

    The words of a package that has languages of its own.

- ``counted``

    A number with its word, such as "3 chats".

- ``completeness``

    Compare a language with the reference.

Notes
-----
English is the only language so far, and nothing in the app chooses one. What
is written for a model is not here: prompts are always in English. See
``docs/languages.md`` for how to add a language.

Examples
--------
>>> from kilin.languages import DOCUMENTS
>>> DOCUMENTS.number_words.UNITS["twelve"]
12

"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, TypeVar

from kilin.languages import en

__all__ = [
    "DOCUMENTS", "DOCUMENT_LANGUAGE", "MESSAGES", "MESSAGE_LANGUAGE",
    "counted", "of_documents", "of_messages",
]

MESSAGE_LANGUAGE: Final[str] = "en"
DOCUMENT_LANGUAGE: Final[str] = "en"
# Used by a package that does not have the chosen language.
_REFERENCE: Final[str] = "en"

_Words = TypeVar("_Words")


def of_messages(languages: Mapping[str, _Words]) -> _Words:
    """Return the words for messages and for answers without a model.

    Parameters
    ----------
    languages: Mapping[str, _Words]
        Words of a package by language, such as ``{"en": en}``.

    Returns
    -------
    _Words
        Those of ``MESSAGE_LANGUAGE``, or the English ones if the package
        does not have this language.

    """

    return languages.get(MESSAGE_LANGUAGE, languages[_REFERENCE])


def of_documents(languages: Mapping[str, _Words]) -> _Words:
    """Return the words for the text of documents.

    Parameters
    ----------
    languages: Mapping[str, _Words]
        Words of a package by language, such as ``{"en": en}``.

    Returns
    -------
    _Words
        Those of ``DOCUMENT_LANGUAGE``, or the English ones if the package
        does not have this language.

    """

    return languages.get(DOCUMENT_LANGUAGE, languages[_REFERENCE])


def counted(
    number: int, forms: tuple[str, str], **places: object,
) -> str:
    """Write how many there are of something.

    Parameters
    ----------
    number: int
        How many there are.
    forms: tuple[str, str]
        The text for one, and the text for any other number, such as
        ``("{number} chat", "{number} chats")``.
    **places: object
        What else to fill in, by the name of the place.

    Returns
    -------
    str
        "1 chat", "0 chats" or "3 chats".

    """

    return forms[number != 1].format(number=number, **places)


_LANGUAGES: Final = {"en": en}
MESSAGES: Final = of_messages(_LANGUAGES)
DOCUMENTS: Final = of_documents(_LANGUAGES)
