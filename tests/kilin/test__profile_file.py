"""Test reading and writing ``profile.ini`` as plain text.

The tests of the modules that keep settings there check the values.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from configparser import Error
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin._profile_file import (
    PROFILE_FILE, parse_profile, profile_text, read_profile, write_profile,
)


class TestProfileFile(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / PROFILE_FILE

    def test_every_text_is_saved_as_it_is(self) -> None:
        profile = parse_profile("[models]\nchat = old\n")
        values = {
            "chat": "/models/100% local", "other": "%(chat)s %%",
            "json": '["a", "50 %"]', "name": "KíLín 麒麟", "empty": "",
        }
        for name, value in values.items():
            profile.set("models", name, value)
        write_profile(self.root, profile)
        self.assertEqual(dict(read_profile(self.root)["models"]), values)
        self.assertEqual(self.path.read_text(encoding="utf-8"),
                         profile_text(profile))

    def test_what_a_module_does_not_know_stays_in_the_file(self) -> None:
        self.path.write_text(
            "[first]\nb = 2\na = 1\n\n[tool.own]\nlimit = 5\n\n",
            encoding="utf-8",
        )
        before = self.path.read_text(encoding="utf-8")
        write_profile(str(self.root), read_profile(str(self.root)))
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    def test_a_missing_file_is_empty_and_a_damaged_one_is_refused(
        self,
    ) -> None:
        self.assertEqual(read_profile(self.root).sections(), [])
        self.assertFalse(self.path.exists())
        for text in ("no section = 1\n", "[a]\nx = 1\nx = 2\n",
                     "[a]\n[a]\n"):
            with self.subTest(text=text):
                self.path.write_text(text, encoding="utf-8")
                for read in (lambda: read_profile(self.root),
                             lambda: parse_profile(text)):
                    with self.assertRaises(Error):
                        read()

    def test_a_failed_write_keeps_the_old_file(self) -> None:
        self.path.write_text("[a]\nx = 1\n\n", encoding="utf-8")
        profile = read_profile(self.root)
        profile.set("a", "x", "2")
        with patch("kilin.atomic_writes.Path.replace",
                   side_effect=OSError("disk is full")):
            with self.assertRaisesRegex(OSError, "disk is full"):
                write_profile(self.root, profile)
        self.assertEqual([path.name for path in self.root.iterdir()],
                         [PROFILE_FILE])
        self.assertEqual(self.path.read_text(encoding="utf-8"),
                         "[a]\nx = 1\n\n")


if __name__ == "__main__":
    unittest.main()
