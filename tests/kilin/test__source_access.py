"""Check which files of a project may be read as its documents.

Only a selected, regular file below the project's real ``sources`` folder is
given. Everything else is refused in the same way, without an error.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin._source_access import selected_source_file


class TestSelectedSourceFile(unittest.TestCase):

    def setUp(self) -> None:
        """Make a project with one document and a private file beside it."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.outside = Path(temporary.name).resolve()
        self.root = self.outside / "project"
        self.sources = self.root / "sources"
        self.path = Path("papers/draft.md")
        self.file = self.sources / self.path
        self.file.parent.mkdir(parents=True)
        self.file.write_text("Text", encoding="utf-8")
        self.private = self.root / "profile.ini"
        self.private.write_text("Settings", encoding="utf-8")

    def _find(self, path: Path) -> Path | None:
        """Look for a path that is always selected."""

        return selected_source_file(self.root, self.sources, path, (path,))

    def _link(self, link: Path, target: Path) -> None:
        """Make a link, or skip where the system does not allow it."""

        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except OSError:
            self.skipTest("Links cannot be made here.")

    def test_only_a_selected_file_is_given(self) -> None:
        self.assertEqual(self._find(self.path), self.file)
        for selected in ((), (Path("papers/other.md"),), (Path("papers"),)):
            with self.subTest(selected=selected):
                self.assertIsNone(selected_source_file(
                    self.root, self.sources, self.path, selected,
                ))

    def test_paths_that_leave_the_folder_are_refused(self) -> None:
        for path in (Path("../profile.ini"), self.private, self.file,
                     Path("papers/../../profile.ini"),
                     Path("papers/../papers/draft.md"), Path("."),
                     "papers/draft.md"):
            with self.subTest(path=path):
                self.assertIsNone(selected_source_file(
                    self.root, self.sources, path, (Path(path),),
                ))

    def test_missing_files_and_folders_are_refused(self) -> None:
        for name in ("papers/missing.md", "missing/draft.md", "papers",
                     "papers/draft.md/part.md"):
            with self.subTest(name=name):
                self.assertIsNone(self._find(Path(name)))

    def test_links_are_refused_wherever_they_point(self) -> None:
        links = self.sources / "links"
        links.mkdir()
        self._link(links / "private.md", self.private)
        self._link(links / "draft.md", self.file)
        self._link(self.sources / "again", self.file.parent)
        for name in ("links/private.md", "links/draft.md", "again/draft.md"):
            with self.subTest(name=name):
                self.assertTrue((self.sources / name).is_file())
                self.assertIsNone(self._find(Path(name)))

    def test_the_folder_must_be_that_of_the_project(self) -> None:
        other = self.outside / "other" / "sources" / self.path
        other.parent.mkdir(parents=True)
        other.write_text("Text", encoding="utf-8")
        for root, sources, path in (
            (self.root, self.sources.parent, Path("sources") / self.path),
            (self.root, self.outside / "other" / "sources", self.path),
            (self.outside / "missing", self.sources, self.path),
        ):
            with self.subTest(root=root.name, sources=sources.name):
                self.assertTrue((sources / path).is_file())
                self.assertIsNone(
                    selected_source_file(root, sources, path, (path,))
                )

    def test_a_link_to_the_folder_is_not_the_folder(self) -> None:
        for link in (self.outside / "sources", self.root / "documents"):
            self._link(link, self.sources)
            with self.subTest(link=link.name):
                self.assertTrue((link / self.path).is_file())
                self.assertIsNone(selected_source_file(
                    self.root, link, self.path, (self.path,),
                ))

    def test_a_folder_that_became_a_link_is_refused(self) -> None:
        moved = self.outside / "moved"
        self.sources.rename(moved)
        self._link(self.sources, moved)
        self.assertTrue(self.file.is_file())
        self.assertIsNone(self._find(self.path))

    def test_a_project_can_be_opened_through_a_link(self) -> None:
        alias = self.outside / "alias"
        self._link(alias, self.root)
        self.assertEqual(selected_source_file(
            alias, alias / "sources", self.path, (self.path,),
        ), self.file)


if __name__ == "__main__":
    unittest.main()
