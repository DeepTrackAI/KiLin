"""Take values from saved conversations, and read no unchanged file again.

The file of a conversation also has its diagnostic trace, so it can be many
megabytes. What needs a few values of every chat with each question, such as
the tokens of all answers, would read the whole project each time.
``ConversationValues`` keeps the values, and reads only files that changed.

Key Features
------------
- Validate every version of a file before a value is taken from it.
- Recognize a changed file by its identity, its size and its time.
- Keep nothing of a file that was written just now: some file systems count
  time in steps of two seconds, so its next change could look the same.

Module Structure
----------------
- ``ConversationValues``: the values of one kind, by file.

Examples
--------
Count the turns of every chat in a project.

>>> from kilin._conversation_values import ConversationValues
>>> turns = ConversationValues(lambda path, state: len(state["turns"]))
>>> [turns.read(path) for path in paths]  # doctest: +SKIP

"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from time import time_ns
from typing import Final, Generic, TypeVar

from kilin.conversation_format import (
    conversation_state,
    read_conversation_json,
)

__all__ = []

_Value = TypeVar("_Value")
# More than the two seconds of the coarsest file systems.
_SETTLED_NS: Final[int] = 3_000_000_000


class ConversationValues(Generic[_Value]):
    """Values of saved conversations, kept until their files change.

    Parameters
    ----------
    take: Callable[[pathlib.Path, dict[str, object]], _Value]
        Takes the value from a file and its validated saved state. Everybody
        who reads the conversation gets the same value, so nobody may change
        it.

    Methods
    -------
    read(path)
        Return the value of one conversation.
    keep(paths)
        Forget the values of all other conversations.

    """

    def __init__(
        self, take: Callable[[Path, dict[str, object]], _Value],
    ) -> None:
        """Begin without any value.

        Parameters
        ----------
        take: Callable[[pathlib.Path, dict[str, object]], _Value]
            Takes the value from a file and its validated saved state.

        """

        self._take = take
        self._values: dict[Path, tuple[tuple[int, int, int], _Value]] = {}

    def read(self, path: Path) -> _Value:
        """Return the value of a conversation, from its file if that changed.

        Parameters
        ----------
        path: pathlib.Path
            File of the conversation.

        Returns
        -------
        _Value
            What ``take`` returned for this version of the file.

        Raises
        ------
        OSError
            If the file cannot be read.
        ValueError
            If the conversation is malformed.

        """

        now = time_ns()
        # Before reading: a change in between is then seen the next time.
        stat = path.stat()
        version = stat.st_ino, stat.st_size, stat.st_mtime_ns
        known = self._values.get(path)
        if known is not None and known[0] == version:
            return known[1]
        value = self._take(path, conversation_state(
            read_conversation_json(path.read_text(encoding="utf-8"))
        ))
        if now - stat.st_mtime_ns >= _SETTLED_NS:
            self._values[path] = version, value
        return value

    def keep(self, paths: Iterable[Path]) -> None:
        """Forget the values of all other conversations.

        Parameters
        ----------
        paths: Iterable[pathlib.Path]
            Files that exist now.

        """

        known = self._values
        self._values = {
            path: known[path] for path in paths if path in known
        }
