"""Hold the English words of KíLín, the reference for other languages.

Key Features
------------
- Each file has the words for one subject.
- The comment above a constant tells what it is for, with an example.
- The name of the file and of the constant leads to the code that uses it.

Module Structure
----------------
- ``common_words``

    Common words, abbreviations and endings of English.

- ``number_words``

    Numbers and dates that are written as words in English.

Examples
--------
>>> from kilin.languages import en
>>> en.number_words.TENS["forty"]
40

"""

from kilin.languages.en import common_words, number_words

__all__ = ["common_words", "number_words"]
