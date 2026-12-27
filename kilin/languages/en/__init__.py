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

- ``all_documents``

    Recognize in English that a message is about several documents.

- ``answer_language``

    Recognize in English which language an answer should have.

- ``chat_answers``

    Write the answers about the chat in English.

- ``chats``

    Describe chats in English: title, outline, and what was said in them.

- ``citations``

    Recognize in English how an answer cites its sources.

- ``common_words``

    Common words, abbreviations and endings of English.

- ``document_choice``

    Recognize in English which documents a message means.

- ``document_names``

    Recognize in English how a message names a document.

- ``document_use``

    Recognize in English what a request does with the documents it names.

- ``incomplete_answers``

    Tell in English why an answer is missing or incomplete.

- ``number_words``

    Numbers and dates that are written as words in English.

- ``papers``

    Recognize the parts of an English paper and its citations.

- ``reports``

    Name reports, templates and lists of references in English.

- ``routing``

    Tell in English whether a message asks for something, and for what.

- ``to_remember``

    Recognize in English what KíLín is asked to remember.

- ``verdicts``

    Name in English how well a source supports a statement.

Examples
--------
>>> from kilin.languages import en
>>> en.number_words.TENS["forty"]
40

"""

from . import (
    about_chat, all_documents, answer_language, chat_answers, chats,
    citations, common_words, document_choice, document_names, document_use,
    incomplete_answers, number_words, papers, reports, routing,
    to_remember, verdicts,
)

__all__ = [
    "about_chat", "all_documents", "answer_language", "chat_answers",
    "chats", "citations", "common_words", "document_choice",
    "document_names", "document_use", "incomplete_answers", "number_words",
    "papers", "reports", "routing", "to_remember", "verdicts",
]
