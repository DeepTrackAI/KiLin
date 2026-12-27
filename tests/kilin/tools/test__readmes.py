"""Compare the tables in the READMEs of the tools with the code.

A README lists every setting and every internal value of its tool, with the
packaged value and what else is accepted. The packaged value is in
``defaults.json``. What is accepted is noted while the tool's
``_configuration`` reads the file.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
from typing import get_args
import unittest
from unittest.mock import patch

import kilin.tools
from kilin.tools._defaults import DefaultValues
from kilin.tools._model_calls import ThinkingPolicy

PACKAGE = Path(kilin.tools.__file__).parent
COMMON = Path(__file__).parents[3] / "docs" / "tool_packages.md"
TOOLS = sorted(path.parent.name for path in PACKAGE.glob("*/defaults.json"))
# The speeds of the model are the same everywhere, so one page has them.
SPEEDS = ("PROMPT_TOKENS_PER_SECOND", "REPLY_TOKENS_PER_SECOND",
          "CALL_SECONDS")
_ROW = re.compile(
    r"^\| `(?P<name>[A-Z_.]+)` \| (?P<value>[^|]+) \| (?P<accepted>[^|]+) \|",
    re.MULTILINE,
)


def _rows(path: Path) -> dict[str, tuple[str, str]]:
    """Return the values in the tables of a page.

    Parameters
    ----------
    path: pathlib.Path
        A Markdown file.

    Returns
    -------
    dict[str, tuple[str, str]]
        Packaged value and accepted values, as the page writes them, by the
        name of the value.

    Raises
    ------
    AssertionError
        If a name has two rows.

    """

    found = _ROW.findall(path.read_text(encoding="utf-8"))
    rows = {name: (value, accepted) for name, value, accepted in found}
    assert len(rows) == len(found), f"{path}: a value has two rows"
    return rows


def _written(value: object) -> str:
    """Write a value as the READMEs do.

    Parameters
    ----------
    value: object
        A value of ``defaults.json``.

    Returns
    -------
    str
        A number without needless zeros, a word or a truth value as code,
        "none" for an empty list, and how many entries a list of words has.

    """

    if isinstance(value, (bool, str)):
        return f"`{str(value).lower()}`"
    if isinstance(value, list):
        if not value:
            return "none"
        if isinstance(value[0], int):
            return ", ".join(map(str, value))
        return f"{len(value)} {'pairs' if ':' in value[0] else 'words'}"
    return str(int(value) if value == int(value) else value)


def _accepted(tool: str) -> dict[str, str]:
    """Return what a tool accepts for its values, as the READMEs write it.

    Parameters
    ----------
    tool: str
        Name of the tool.

    Returns
    -------
    dict[str, str]
        Range or choices by section and name, such as
        ``{"SETTINGS.MAX_LISTED": "1–100"}``. Values with a check of their
        own, such as roles, are not in it.

    """

    noted: dict[str, str] = {}

    def note(section: DefaultValues, name: str, text: str) -> None:
        noted[f"{section.where.rpartition('.')[2]}.{name}"] = text

    class Notes(DefaultValues):
        """Note what a value may be, and read it."""

        def integer(self, name, low, high):
            note(self, name, f"{_written(low)}–{_written(high)}")
            return super().integer(name, low, high)

        def number(self, name, low, high):
            note(self, name, f"{_written(low)}–{_written(high)}")
            return super().number(name, low, high)

        def choice(self, name, choices):
            note(self, name, ", ".join(f"`{choice}`" for choice in choices))
            return super().choice(name, choices)

        def flag(self, name):
            note(self, name, "`true`, `false`")
            return super().flag(name)

        def words(self, name):
            note(self, name, "lowercase words")
            return super().words(name)

    import_module(f"kilin.tools.{tool}")
    spec = spec_from_file_location(
        f"kilin.tools.{tool}._copy", PACKAGE / tool / "_configuration.py"
    )
    with patch("kilin.tools._defaults.DefaultValues", Notes):
        spec.loader.exec_module(module_from_spec(spec))
    return noted


class TestReadmes(unittest.TestCase):

    def test_tables_have_every_value_of_the_code(self) -> None:
        self.assertEqual(len(TOOLS), 15)
        for tool in TOOLS:
            defaults = json.loads(
                (PACKAGE / tool / "defaults.json").read_text(encoding="utf-8")
            )
            rows = _rows(PACKAGE / tool / "README.md")
            rows.update(_rows(COMMON))
            accepted = _accepted(tool)
            accepted["MODEL_CALLS.THINKING"] = ", ".join(
                f"`{choice}`" for choice in get_args(ThinkingPolicy)
            )
            expected = set(SPEEDS)
            for section, values in defaults.items():
                for name, value in values.items():
                    shown = (name if section == "SETTINGS" or name in SPEEDS
                             else f"{section}.{name}")
                    expected.add(shown)
                    with self.subTest(tool=tool, value=shown):
                        self.assertIn(shown, rows)
                        self.assertEqual(rows[shown][0], _written(value))
                        # A range in words has a check of its own.
                        text = accepted.get(f"{section}.{name}")
                        if text is not None and not (
                            text == "lowercase words"
                            and ":" in rows[shown][1]
                        ):
                            self.assertEqual(rows[shown][1], text)
            with self.subTest(tool=tool):
                self.assertEqual(set(rows), expected)

    def test_settings_outside_their_range_are_refused(self) -> None:
        checked = 0
        for tool in TOOLS:
            parse = kilin.tools.registered_tools()[tool].parse_settings
            for name, (_, accepted) in _rows(
                PACKAGE / tool / "README.md"
            ).items():
                limits = re.fullmatch(r"(\d+)–(\d+)", accepted)
                if limits is None or "." in name:
                    continue
                low, high = map(int, limits.groups())
                key = name.lower()
                with self.subTest(tool=tool, setting=key):
                    for value in (low, high):
                        self.assertEqual(
                            getattr(parse({key: value}, "here"), key), value
                        )
                    for value in (low - 1, high + 1):
                        with self.assertRaisesRegex(ValueError, key):
                            parse({key: value}, "here")
                checked += 1
        self.assertGreater(checked, 40)


if __name__ == "__main__":
    unittest.main()
