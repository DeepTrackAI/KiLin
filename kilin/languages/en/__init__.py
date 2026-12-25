"""Hold the English words of KíLín, the reference for other languages.

Key Features
------------
- Each file has the words for one subject.
- The comment above a constant tells what it is for, with an example.
- The name of the file and of the constant leads to the code that uses it.

Module Structure
----------------
- ``about_chat``

    Recognize questions about the conversation in English.

- ``chats``

    Describe chats in English: their outline, and what was said in them.

- ``common_words``

    Common words, abbreviations and endings of English.

- ``number_words``

    Numbers and dates that are written as words in English.

- ``to_remember``

    Recognize in English what KíLín is asked to remember.

Examples
--------
>>> from kilin.languages import en
>>> en.number_words.TENS["forty"]
40

"""

from kilin.languages.en import (
    about_chat, chats, common_words, number_words, to_remember,
)

__all__ = [
    "about_chat", "chats", "common_words", "number_words", "to_remember",
]
