"""Compare a language with English, the reference.

A language is complete if it has the same files with the same names as
English, and if everything has the form that the code expects.

Key Features
------------
- Find names that a language lacks, and names that the code does not know.
- Compare the forms: the named parts of a pattern, the places to fill in a
  text, the keys of a table.
- Work for the languages of a tool or a plugin as well.

Module Structure
----------------
- ``differences``

    What a language lacks or has in another form.

Notes
-----
That a pattern recognizes the right messages is for tests with real messages.

Examples
--------
>>> from kilin.languages import en
>>> from kilin.languages.completeness import differences
>>> differences(en, en)
[]

"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import re
from types import ModuleType

__all__ = ["differences"]


def differences(reference: ModuleType, language: ModuleType) -> list[str]:
    """List what a language lacks or has in another form.

    Parameters
    ----------
    reference: ModuleType
        The English words: a folder or one file of it.
    language: ModuleType
        The same folder or file of another language.

    Returns
    -------
    list[str]
        One sentence for each difference, and nothing for a complete
        language.

    """

    here, there = _public(reference), _public(language)
    found = [f"{name} is unknown." for name in there if name not in here]
    for name, value in here.items():
        if name not in there:
            found.append(f"{name} is missing.")
        elif isinstance(value, ModuleType) and isinstance(
                there[name], ModuleType):
            found += [f"{name}.{text}" for text in differences(
                value, there[name])]
        else:
            found += [f"{name} {text}" for text in _compared(
                value, there[name], words=name.endswith("_WORDS"))]
    return found


def _public(module: ModuleType) -> dict[str, object]:
    """Collect what a file or a folder offers to the code.

    Parameters
    ----------
    module: ModuleType
        A folder or a file with ``__all__``.

    Returns
    -------
    dict[str, object]
        The files of a folder, or the constants of a file, without the parts
        of patterns.

    """

    return {name: getattr(module, name) for name in module.__all__}


def _compared(
    value: object, other: object, *, words: bool = False,
) -> Iterator[str]:
    """Compare the form of two constants.

    Parameters
    ----------
    value: object
        What English has.
    other: object
        What the other language has.
    words: bool, optional
        Whether the keys of a table are words. Defaults to False.

    Yields
    ------
    str
        What is different, as the end of a sentence.

    """

    if type(value) is not type(other):
        yield f"is no {type(value).__name__}."
    elif not other and value:
        yield "is empty."
    elif isinstance(value, re.Pattern):
        if (set(value.groupindex) != set(other.groupindex)
                or value.groups != other.groups):
            yield "has other groups."
    elif isinstance(value, str):
        if _places(value) != _places(other):
            yield "has other places to fill in."
    elif isinstance(value, tuple) and _places(str(value)):
        # The texts for one thing and for several.
        if len(value) != len(other):
            yield "has another number of texts."
        for one, another in zip(value, other):
            yield from _compared(one, another)
    elif isinstance(value, Mapping):
        yield from _compared_tables(value, other, words)


def _compared_tables(
    value: Mapping[object, object], other: Mapping[object, object],
    words: bool,
) -> Iterator[str]:
    """Compare two tables.

    Parameters
    ----------
    value: Mapping[object, object]
        What English has.
    other: Mapping[object, object]
        What the other language has.
    words: bool
        Whether the keys are words, as in a table with ``WORDS`` at the end
        of its name. So are those of a table of numbers: ``{"two": 2}``.

    Yields
    ------
    str
        What is different, as the end of a sentence. If the keys are words,
        what they mean has to be the same, otherwise the keys.

    """

    if words or all(isinstance(item, int) for item in value.values()):
        if set(value.values()) != set(other.values()):
            yield "has other values."
    elif set(value) != set(other):
        yield "has other keys."
    else:
        for key, one in value.items():
            for text in _compared(one, other[key]):
                yield f"with the key {key!r} {text}"


def _places(text: str) -> set[str]:
    """Return the names of the places to fill in a text.

    Parameters
    ----------
    text: str
        Text such as "Topics in {place}".

    Returns
    -------
    set[str]
        Its names. The braces of a pattern, as in "[a-z]{2,}", are none.

    """

    return set(re.findall(r"\{([a-z_]+)[^{}]*\}", text))
