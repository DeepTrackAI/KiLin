"""Test how tools read and check their ``defaults.json``.

Test the reader with small examples, and then every packaged file: a value
that is missing, unknown or of a wrong type must stop the import of its tool.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin.tools
from kilin.tools._defaults import (
    DefaultValues,
    load_tool_defaults,
    read_sections,
    refuse_unread,
    require_section,
)

TOOLS = sorted(
    path.parent for path in
    Path(kilin.tools.__file__).parent.glob("*/_configuration.py")
)


class TestToolDefaults(unittest.TestCase):
    """Read a file and its sections."""

    def setUp(self) -> None:
        """Create an isolated tool directory."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "example" / "defaults.json"
        self.path.parent.mkdir()

    def _write(self, data: object) -> None:
        """Write temporary packaged defaults.

        Parameters
        ----------
        data: object
            JSON-compatible value to write.

        """

        self.path.write_text(json.dumps(data), encoding="utf-8")

    def test_loaded_defaults_are_independent_and_cached(self) -> None:
        self._write({"NESTED": {"words": ["first", "second"]}})
        first = load_tool_defaults(self.path)
        first["NESTED"]["words"].append("third")
        self.path.unlink()
        self.assertEqual(
            load_tool_defaults(self.path),
            {"NESTED": {"words": ["first", "second"]}},
        )

    def test_invalid_json_and_root_shape(self) -> None:
        self.path.write_text("{bad", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid JSON"):
            load_tool_defaults(self.path)
        self._write(["not", "an object"])
        with self.assertRaisesRegex(ValueError, "JSON object"):
            load_tool_defaults(self.path)

    def test_missing_defaults_file(self) -> None:
        with self.assertRaises(OSError):
            load_tool_defaults(self.path)

    def test_section(self) -> None:
        defaults = {"SETTINGS": {"SIZE": 8}, "OTHER": 1}
        self.assertEqual(
            require_section(defaults, "SETTINGS", "example"), {"SIZE": 8}
        )
        for name in ("OTHER", "MISSING"):
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, f"example.{name} must be an object"
            ):
                require_section(defaults, name, "example")

    def test_sections_of_a_tool(self) -> None:
        module = str(self.path.with_name("_configuration.py"))
        self._write({
            "SETTINGS": {"SIZE": 8}, "ESTIMATES": {"SPEED": 2},
            "MODEL_CALLS": {"THINKING": "off"},
        })
        settings, estimates = read_sections(module, "SETTINGS", "ESTIMATES")
        self.assertEqual(settings.where, "example.SETTINGS")
        self.assertEqual(settings.integer("SIZE", 1, 10), 8)
        self.assertEqual(estimates.number("SPEED", 1, 10), 2.0)
        with self.assertRaisesRegex(ValueError, r"example.*\['ESTIMATES'\]"):
            read_sections(module, "SETTINGS")
        with self.assertRaisesRegex(ValueError, "example.OTHER"):
            read_sections(module, "SETTINGS", "ESTIMATES", "OTHER")


class TestDefaultValues(unittest.TestCase):
    """Check each kind of value."""

    def _refused(self, read, values) -> None:
        """Assert that a method refuses values and names their place.

        Parameters
        ----------
        read: Callable[[DefaultValues], object]
            Reads the value ``X``.
        values: Iterable[object]
            Values to refuse; ``X`` is missing once, too.

        """

        for section in ({}, *({"X": value} for value in values)):
            with self.subTest(section=section), self.assertRaisesRegex(
                ValueError, r"example\.SETTINGS\.X"
            ):
                read(DefaultValues("example.SETTINGS", section))

    def test_integer(self) -> None:
        for value in (0, 1, 3):
            section = DefaultValues("example", {"X": value})
            self.assertEqual(section.integer("X", 0, 3), value)
        self._refused(lambda section: section.integer("X", 0, 3),
                      (True, False, -1, 4, 1.0, "2", None))

    def test_number(self) -> None:
        section = DefaultValues("example", {"X": 1})
        value = section.number("X", 0, 2)
        self.assertEqual((type(value), value), (float, 1.0))
        self._refused(
            lambda section: section.number("X", 0, 2),
            (True, -0.1, 3, float("inf"), float("nan"), "1", None),
        )

    def test_flag(self) -> None:
        for value in (True, False):
            self.assertIs(
                DefaultValues("example", {"X": value}).flag("X"), value
            )
        self._refused(lambda section: section.flag("X"), (0, 1, "true", None))

    def test_choice(self) -> None:
        section = DefaultValues("example", {"X": "never"})
        self.assertEqual(section.choice("X", ("always", "never")), "never")
        self._refused(
            lambda section: section.choice("X", ("always", "never")),
            ("", "Never", None, True, ["never"]),
        )

    def test_words(self) -> None:
        section = DefaultValues("example", {"X": ["b", "a"]})
        self.assertEqual(section.words("X"), ("b", "a"))
        self._refused(
            lambda section: section.words("X"),
            ([], "a", ["A"], ["a", "a"], ["a b"], [" a"], [""], [1], None),
        )

    def test_bounds(self) -> None:
        for value in ([1, 3], [2, 2]):
            section = DefaultValues("example", {"X": value})
            self.assertEqual(section.bounds("X"), tuple(value))
        self._refused(
            lambda section: section.bounds("X"),
            ([2, 1], [0, 3], [True, 2], [1], [1, 2, 3], (1, 2), [], None),
        )

    def test_check_of_a_project_type(self) -> None:
        def check(where, data, name, default="unused"):
            if data.get(name, default) != "good":
                raise ValueError(f"{where}.{name} is not good.")
            return "checked"

        section = DefaultValues("example", {"X": "good"})
        self.assertEqual(section.checked("X", check), "checked")
        self._refused(lambda section: section.checked("X", check),
                      ("bad", None))

    def test_unknown_names(self) -> None:
        section = DefaultValues("example.SETTINGS", {"B": 1, "A": 2, "X": 3})
        self.assertEqual(section.integer("X", 1, 3), 3)
        self.assertEqual(section.unread, ["A", "B"])
        with self.assertRaisesRegex(
            ValueError, r"example\.SETTINGS has unknown names: \['A', 'B'\]"
        ):
            refuse_unread(DefaultValues("other", {}), section)
        section.integer("A", 1, 3)
        section.integer("B", 1, 3)
        refuse_unread(section)


class TestPackagedDefaults(unittest.TestCase):
    """Check the file of every tool, and what happens when it is wrong."""

    def _import(self, tool: Path, defaults: dict[str, object]):
        """Import a tool's configuration with other defaults.

        Parameters
        ----------
        tool: pathlib.Path
            Folder of the tool.
        defaults: dict[str, object]
            Content of its ``defaults.json``.

        Returns
        -------
        types.ModuleType
            A second copy of the module.

        """

        import_module(f"kilin.tools.{tool.name}")
        spec = spec_from_file_location(
            f"kilin.tools.{tool.name}._copy", tool / "_configuration.py"
        )
        module = module_from_spec(spec)
        with patch("kilin.tools._defaults._read_json",
                   return_value=defaults):
            spec.loader.exec_module(module)
        return module

    def test_every_value_is_needed_and_checked(self) -> None:
        self.assertEqual(len(TOOLS), 15)
        for tool in TOOLS:
            defaults = json.loads(
                (tool / "defaults.json").read_text(encoding="utf-8")
            )
            self._import(tool, defaults)
            defaults.pop("MODEL_CALLS", None)
            for section, values in defaults.items():
                changes = [("UNKNOWN", 1)]
                changes += [(name, None) for name in values]
                changes += [(name, {}) for name in values]
                for name, value in changes:
                    changed = deepcopy(defaults)
                    if value is None:
                        del changed[section][name]
                    else:
                        changed[section][name] = value
                    with self.subTest(tool=tool.name, section=section,
                                      name=name, value=value):
                        with self.assertRaisesRegex(ValueError, name):
                            self._import(tool, changed)
                with self.subTest(tool=tool.name, section=section):
                    with self.assertRaisesRegex(ValueError, section):
                        self._import(tool, {
                            name: other for name, other in defaults.items()
                            if name != section
                        })

    def test_settings_are_the_defaults_of_the_tool(self) -> None:
        for tool in TOOLS:
            package = import_module(f"kilin.tools.{tool.name}")
            defaults = load_tool_defaults(tool / "defaults.json")["SETTINGS"]
            settings = package.parse_settings({}, "test")
            with self.subTest(tool=tool.name):
                self.assertEqual(
                    {name.lower(): tuple(value) if isinstance(value, list)
                     else value for name, value in defaults.items()},
                    {name: getattr(settings, name)
                     for name in type(settings).__dataclass_fields__},
                )


if __name__ == "__main__":
    unittest.main()
