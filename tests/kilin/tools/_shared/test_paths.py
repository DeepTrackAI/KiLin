"""Test the short names of files."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.tools._shared.paths import short_names


class TestShortNames(unittest.TestCase):

    def test_folders_only_where_names_repeat(self) -> None:
        for paths, names in (
            ((), []),
            (("a/x.pdf", "b/y.pdf"), ["x.pdf", "y.pdf"]),
            (("a/x.md", "b/x.md", "c/y.md"), ["a/x.md", "b/x.md", "y.md"]),
            (("p/a/x.md", "q/a/x.md"), ["p/a/x.md", "q/a/x.md"]),
            (("x.md", "a/x.md"), ["x.md", "a/x.md"]),
        ):
            files = [Path(path) for path in paths]
            with self.subTest(paths=paths):
                self.assertEqual(
                    short_names(files), dict(zip(files, names))
                )

    def test_same_file_twice(self) -> None:
        file = Path("a/x.md")
        self.assertEqual(short_names([file, file]), {file: "x.md"})


if __name__ == "__main__":
    unittest.main()
