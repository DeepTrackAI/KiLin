"""Read the ``defaults.json`` of a tool and check its values.

The file lies beside the code of the tool. A project type can change the
values of its section ``SETTINGS``; the other sections belong to the tool.
The private module ``_configuration`` of every tool package reads each value
once, with the type and the range that the tool needs.

Key Features
------------

- **Errors when the tool is imported**

    A missing or unknown name, a wrong type and a value out of range are
    refused, with the section and the name.

- **No second list of names**

    A name is known because the tool reads it.

Module Structure
----------------

- ``load_tool_defaults``

    The content of a file, as a copy that the caller may change.

- ``require_section``

    One section of this content.

- ``read_sections``, ``DefaultValues`` and ``refuse_unread``

    The sections of a tool, their checked values, and the check that nothing
    in them is unknown.

Examples
--------
>>> from kilin.tools._defaults import DefaultValues, refuse_unread
>>> settings = DefaultValues("example.SETTINGS", {"SIZE": 3})
>>> settings.integer("SIZE", 1, 10)
3
>>> refuse_unread(settings)

"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from typing import TypeVar

__all__ = [
    "DefaultValues",
    "load_tool_defaults",
    "read_sections",
    "refuse_unread",
    "require_section",
]

_Value = TypeVar("_Value")


@lru_cache(maxsize=None)
def _read_json(path: Path) -> dict[str, object]:
    """Read one packaged JSON file and verify its root object.

    Parameters
    ----------
    path: pathlib.Path
        Absolute configuration filename.

    Returns
    -------
    dict[str, object]
        Cached parsed defaults.

    Raises
    ------
    ValueError
        If the file contains invalid JSON or is not an object.
    OSError
        If the file cannot be read.

    """

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path}: {error.msg}"
        ) from error
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return data


def load_tool_defaults(path: Path) -> dict[str, object]:
    """Return an independent copy of a tool's packaged defaults.

    Parameters
    ----------
    path: pathlib.Path
        Path to the tool-owned ``defaults.json`` file.

    Returns
    -------
    dict[str, object]
        Parsed defaults that callers may modify independently.

    """

    return deepcopy(_read_json(Path(path).resolve()))


def require_section(
    defaults: Mapping[str, object], name: str, tool: str
) -> dict[str, object]:
    """Return one section of a tool's defaults.

    Parameters
    ----------
    defaults: Mapping[str, object]
        The content of ``defaults.json``.
    name: str
        The section, such as ``"SETTINGS"``.
    tool: str
        The tool, for the error.

    Returns
    -------
    dict[str, object]
        The values of the section by name.

    Raises
    ------
    ValueError
        If the section is missing or not a JSON object.

    """

    section = defaults.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"{tool}.{name} must be an object.")
    return section


class DefaultValues:
    """The values of one section, each checked when it is read.

    Every method that reads a value raises ``ValueError`` when the value is
    missing or not what the tool needs.

    """

    def __init__(self, where: str, values: Mapping[str, object]) -> None:
        """Keep the values until the tool reads them.

        Parameters
        ----------
        where: str
            The section, for errors, such as ``"find_fact.SETTINGS"``.
        values: Mapping[str, object]
            The values of the section by name.

        """

        self.where = where
        self._values = values
        self._unread = set(values)

    @property
    def unread(self) -> list[str]:
        """Return the names that the tool has not read.

        Returns
        -------
        list[str]
            The names in alphabetical order.

        """

        return sorted(self._unread)

    def _value(self, name: str, needed: str,
               valid: Callable[[object], bool]) -> object:
        """Return a value that passes a check.

        Parameters
        ----------
        name: str
            Name of the value.
        needed: str
            What the value must be, for the error.
        valid: Callable[[object], bool]
            Whether a value is what the tool needs.

        Returns
        -------
        object
            The value.

        Raises
        ------
        ValueError
            If the value is missing or does not pass the check.

        """

        self._unread.discard(name)
        if name not in self._values or not valid(self._values[name]):
            raise ValueError(f"{self.where}.{name} must be {needed}.")
        return self._values[name]

    def integer(self, name: str, low: int, high: int) -> int:
        """Return a whole number.

        Parameters
        ----------
        name: str
            Name of the value.
        low: int
            Smallest allowed value.
        high: int
            Largest allowed value.

        Returns
        -------
        int
            The value.

        """

        return self._value(
            name, f"an integer from {low} to {high}",
            lambda value: type(value) is int and low <= value <= high,
        )

    def number(self, name: str, low: float, high: float) -> float:
        """Return a number, whole or not.

        Parameters
        ----------
        name: str
            Name of the value.
        low: float
            Smallest allowed value.
        high: float
            Largest allowed value.

        Returns
        -------
        float
            The value.

        """

        return float(self._value(
            name, f"a number from {low} to {high}",
            lambda value: type(value) in (int, float)
            and low <= value <= high,
        ))

    def flag(self, name: str) -> bool:
        """Return true or false.

        Parameters
        ----------
        name: str
            Name of the value.

        Returns
        -------
        bool
            The value.

        """

        return self._value(
            name, "true or false", lambda value: type(value) is bool,
        )

    def choice(self, name: str, choices: Sequence[str]) -> str:
        """Return one of some fixed texts.

        Parameters
        ----------
        name: str
            Name of the value.
        choices: Sequence[str]
            The allowed texts.

        Returns
        -------
        str
            The value.

        """

        return self._value(
            name, f"one of: {', '.join(choices)}",
            lambda value: value in choices,
        )

    def words(self, name: str) -> tuple[str, ...]:
        """Return a list of words in lower case, each of them once.

        Parameters
        ----------
        name: str
            Name of the value.

        Returns
        -------
        tuple[str, ...]
            The words in the order of the file.

        """

        return tuple(self._value(
            name, "distinct lowercase words",
            lambda value: isinstance(value, list) and bool(value)
            and all(
                isinstance(word, str) and word == word.lower()
                and word.split() == [word]
                for word in value
            )
            and len(set(value)) == len(value),
        ))

    def bounds(self, name: str) -> tuple[int, int]:
        """Return the smallest and the largest value of a range.

        Parameters
        ----------
        name: str
            Name of the value.

        Returns
        -------
        tuple[int, int]
            Two positive whole numbers, the smaller one first.

        """

        low, high = self._value(
            name, "two positive bounds",
            lambda value: isinstance(value, list) and len(value) == 2
            and all(type(item) is int for item in value)
            and 0 < value[0] <= value[1],
        )
        return low, high

    def checked(
        self, name: str,
        check: Callable[[str, Mapping[str, object], str], _Value],
    ) -> _Value:
        """Return a value that is checked like a setting of a project type.

        Parameters
        ----------
        name: str
            Name of the value.
        check: Callable[[str, Mapping[str, object], str], object]
            ``check(where, values, name)``, such as ``check_source_ids``.

        Returns
        -------
        object
            What the check returns.

        """

        self._value(name, "given", lambda value: value is not None)
        return check(self.where, self._values, name)


def read_sections(module: str, *names: str) -> tuple[DefaultValues, ...]:
    """Return the sections of a tool's ``defaults.json``.

    Parameters
    ----------
    module: str
        ``__file__`` of a module in the package of the tool.
    *names: str
        The sections, all of them except ``MODEL_CALLS``: this one is read
        when the tool is registered (see ``_model_calls``).

    Returns
    -------
    tuple[DefaultValues, ...]
        The sections in the order of ``names``.

    Raises
    ------
    ValueError
        If a section is missing, unknown or not an object.
    OSError
        If the file cannot be read.

    """

    path = Path(module).with_name("defaults.json")
    tool = path.parent.name
    defaults = load_tool_defaults(path)
    unknown = sorted(set(defaults) - {*names, "MODEL_CALLS"})
    if unknown:
        raise ValueError(f"{tool} has unknown sections: {unknown}.")
    return tuple(
        DefaultValues(f"{tool}.{name}", require_section(defaults, name, tool))
        for name in names
    )


def refuse_unread(*sections: DefaultValues) -> None:
    """Refuse names that the tool has not read, such as misspelled ones.

    Parameters
    ----------
    *sections: DefaultValues
        Sections of which the tool has read all the values that it needs.

    Raises
    ------
    ValueError
        If a section has other names.

    """

    for section in sections:
        if section.unread:
            raise ValueError(
                f"{section.where} has unknown names: {section.unread}."
            )
