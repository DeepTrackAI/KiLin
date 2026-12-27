"""Draw, read and calculate the seeds of projects and turns.

Every project has a seed, and every turn its own. A turn's seed is calculated
once, when the question is asked, from three numbers that are the same each
time the same steps are taken: the project's seed, the number of the chat and
the number of the turn. It is saved with the answer. From then on only the
saved seed counts: handed over again, it repeats every random choice of the
turn.

Key Features
------------
- Keep the seeds that KíLín draws or calculates short enough to read and copy.
- Accept every seed that the model backends accept, when it is set by hand.
- Use no file name, time stamp or random identifier in the calculation.

Module Structure
----------------
- ``MAX_SEED``

    The largest seed that can be set.

- ``new_seed``

    A random seed, for a project that was not given one.

- ``turn_seed``

    The seed of one turn, calculated from the project's.

- ``parse_seed``

    A seed that was typed or read from a file, or None for an automatic one.

Examples
--------
>>> from kilin._seeds import parse_seed, turn_seed
>>> turn_seed(42, chat=1, turn=1) == turn_seed(42, chat=1, turn=1)
True
>>> parse_seed(" 42 ")
42
>>> parse_seed("") is None
True

"""

from __future__ import annotations

from hashlib import sha256
import re
from secrets import randbits
from typing import Final

__all__ = ["MAX_SEED", "new_seed", "parse_seed", "turn_seed"]

# The largest seed that both model backends accept.
MAX_SEED: Final[int] = 2**63 - 1


def new_seed() -> int:
    """Draw a seed.

    Returns
    -------
    int
        Random whole number of up to 32 bits, at most ten digits.

    """

    return randbits(32)


def turn_seed(project: int, *, chat: int, turn: int) -> int:
    """Calculate the seed of one turn.

    Parameters
    ----------
    project: int
        Seed of the project.
    chat: int
        Number that the chat was given when it was created, or 0 for a chat
        without one.
    turn: int
        Number of the turn in its chat, from 1.

    Returns
    -------
    int
        First 32 bits of the SHA-256 of ``project/chat/turn``.

    """

    digest = sha256(f"{project}/{chat}/{turn}".encode("ascii")).digest()
    return int.from_bytes(digest[:4], "big")


def parse_seed(value: object) -> int | None:
    """Read a seed that was typed or saved as text.

    The app sends seeds as text, because JavaScript rounds large numbers.

    Parameters
    ----------
    value: object
        Whole number, its decimal digits, or an empty value: None, blank text
        or ``none``.

    Returns
    -------
    int | None
        The seed, or None for an empty value.

    Raises
    ------
    ValueError
        If the value is anything else, or larger than ``MAX_SEED``.

    """

    if isinstance(value, str):
        value = value.strip()
        if value.casefold() in ("", "none"):
            return None
        if re.fullmatch(r"[0-9]{1,19}", value):
            value = int(value)
    if value is None:
        return None
    if type(value) is not int or not 0 <= value <= MAX_SEED:
        raise ValueError(
            f"A seed must be a whole number from 0 to {MAX_SEED}."
        )
    return value
