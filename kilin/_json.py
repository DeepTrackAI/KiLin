"""Refuse JSON files that repeat a key.

``json`` keeps only the last value of a repeated key. A setting or a record
that someone added twice by hand would then be lost without a message. The
readers of project files, settings, plugins and recordings use this check.

Key Features
------------
- The message names the file and every key that it repeats.
- Objects inside other objects are checked too.

Module Structure
----------------
- ``unique_keys``: a hook for ``json.loads`` and ``json.load``.

Examples
--------
>>> import json
>>> from kilin._json import unique_keys
>>> json.loads('{"a": 1, "b": 2}', object_pairs_hook=unique_keys("x.json"))
{'a': 1, 'b': 2}
>>> json.loads('{"a": 1, "a": 2}', object_pairs_hook=unique_keys("x.json"))
Traceback (most recent call last):
    ...
ValueError: Repeated keys in x.json: 'a'.

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

__all__ = ["unique_keys"]


def unique_keys(
    name: object,
) -> Callable[[list[tuple[str, object]]], dict[str, object]]:
    """Return a hook that refuses repeated keys.

    Parameters
    ----------
    name: object
        What is read, for the message, such as a path or a file name.

    Returns
    -------
    collections.abc.Callable
        Value for ``object_pairs_hook``. It raises ``ValueError`` if an
        object repeats a key.

    """

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        """Make the dictionary of one object.

        Parameters
        ----------
        pairs: list[tuple[str, object]]
            Keys and values in the order of the file.

        Returns
        -------
        dict[str, object]
            The object.

        Raises
        ------
        ValueError
            If a key is repeated.

        """

        result = dict(pairs)
        if len(result) != len(pairs):
            counts = Counter(key for key, _ in pairs)
            keys = sorted(repr(key) for key in counts if counts[key] > 1)
            raise ValueError(f"Repeated keys in {name}: {', '.join(keys)}.")
        return result

    return unique
