"""Verify the shared rule for stored relative paths and its variant."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest

from kilin._paths import relative_posix_path


class TestRelativePosixPath(unittest.TestCase):
    """One rule for manifests, workspace records, resources and traces."""

    def test_normalized_relative_paths_are_accepted(self) -> None:
        for path in (
            "a", "src/code.py", ".hidden/file", "dir/a:b.py", "notes.",
            "trailing /x", "π/ü.md", "...", "a..b",
        ):
            with self.subTest(path=path):
                self.assertTrue(relative_posix_path(path))

    def test_other_paths_are_rejected(self) -> None:
        for path in (
            "", "/abs", "a//b", "a/", "./a", "a/./b", "..", "a/../b",
            "a\\b", "C:/x", "c:x", "a\x00b", "//server/share",
        ):
            with self.subTest(path=path):
                self.assertFalse(relative_posix_path(path))
                self.assertFalse(relative_posix_path(path, portable=True))

    def test_portable_paths_avoid_what_windows_cannot_create(self) -> None:
        self.assertTrue(relative_posix_path("src/code.py", portable=True))
        for path in (
            "dir/a:b.py", "notes.", "dir. /x", "trailing /x",
            "dir/CON.txt", "aux/data", "LPT9.txt", "COM¹.txt",
            "dir/CONIN$", "dir/NUL .txt", 'dir/a"b', "dir/a?b",
            "dir/a*b", "dir/a|b", "dir/a<b", "dir/a>b", "dir/a\x1fb",
        ):
            with self.subTest(path=path):
                self.assertTrue(relative_posix_path(path))
                self.assertFalse(relative_posix_path(path, portable=True))


if __name__ == "__main__":
    unittest.main()
