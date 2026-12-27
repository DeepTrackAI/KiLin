"""Verify the shared rules for stored paths and for links."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin._paths import (
    is_linked, relative_posix_path, workspace_child_path,
)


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


class TestIsLinked(unittest.TestCase):
    """One rule for links and junctions, whatever they lead to."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "file").touch()
        (self.root / "folder").mkdir()

    def test_symbolic_links_are_linked(self) -> None:
        for name in ("file", "folder", "missing"):
            with self.subTest(name=name):
                self.assertFalse(is_linked(self.root / name))
                link = self.root / f"link to {name}"
                try:
                    link.symlink_to(self.root / name)
                except OSError:
                    self.skipTest("Symbolic links are unavailable.")
                self.assertTrue(is_linked(link))

    def test_junctions_are_linked(self) -> None:
        folder = self.root / "folder"
        with patch.object(Path, "is_junction", autospec=True,
                          side_effect=lambda path: path == folder):
            self.assertTrue(is_linked(folder))
            self.assertFalse(is_linked(self.root / "file"))


class TestWorkspaceChildPath(unittest.TestCase):
    """Check the spelling of a path, and that it stays in the workspace.

    ``test__paths__linked_folders.py`` has the links.

    """

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_nonportable_components_are_rejected(self) -> None:
        for relative in (
            "logs/C:trace.json", "logs/NUL.json", "logs/part. /trace.json",
            "logs/a?b.json", "logs/../trace.json", "/logs/trace.json",
        ):
            with self.subTest(relative=relative):
                with self.assertRaises(ValueError):
                    workspace_child_path(self.root, relative)
        self.assertEqual(workspace_child_path(self.root, "logs/new.json"),
                         self.root / "logs/new.json")

    def test_resolved_path_must_remain_in_workspace(self) -> None:
        child = self.root / "logs/trace.json"
        resolve = Path.resolve

        def escaped(path, strict=False):
            if path == child:
                return self.root.parent / "outside.json"
            return resolve(path, strict=strict)

        with patch.object(Path, "resolve", escaped):
            with self.assertRaisesRegex(ValueError, "escaped its root"):
                workspace_child_path(self.root, "logs/trace.json")


if __name__ == "__main__":
    unittest.main()
