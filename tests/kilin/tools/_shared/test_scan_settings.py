"""Test the settings that the tools for mentions have in common."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from types import SimpleNamespace
import unittest

from kilin.tools._shared.scan_settings import SCAN_SETTING_NAMES, scan_fields


class TestScanSettings(unittest.TestCase):

    def setUp(self) -> None:
        self.defaults = SimpleNamespace(
            case_sensitive=True, whole_words=False, context_lines=2,
            max_listed=50,
        )

    def test_defaults_of_the_tool(self) -> None:
        self.assertEqual(scan_fields({}, "test", self.defaults),
                         vars(self.defaults))
        self.assertEqual(set(SCAN_SETTING_NAMES), set(vars(self.defaults)))

    def test_ranges(self) -> None:
        for name, values, wrong in (
            ("case_sensitive", (True, False), (0, "yes")),
            ("whole_words", (True, False), (1, None)),
            ("context_lines", (0, 5), (-1, 6, 1.0)),
            ("max_listed", (1, 1000), (0, 1001, True)),
        ):
            for value in values:
                with self.subTest(name=name, value=value):
                    fields = scan_fields({name: value}, "test", self.defaults)
                    self.assertEqual(fields[name], value)
            for value in wrong:
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, f"test.*{name}"):
                        scan_fields({name: value}, "test", self.defaults)


if __name__ == "__main__":
    unittest.main()
