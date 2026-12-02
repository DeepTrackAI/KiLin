"""Exercise nested editable directories without initializing models.

The same operations serve the Python API and the desktop workspace tree.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import kilin


class TestNestedProjectFiles(unittest.TestCase):
    """Check nested destinations, collisions, containment and provenance."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = kilin.initialize_project(self.root / "project", "code")
        self.original = self.root / "report.md"
        self.original.write_text("original", encoding="utf-8")

    def test_nested_operations_and_creation_provenance(self) -> None:
        profile = self.project.root / "profile.ini"
        before = profile.read_bytes()
        for root in ("outputs", "templates"):
            with self.subTest(root=root):
                folder = kilin.create_project_folder(
                    self.project, root, "custom"
                )
                nested = kilin.create_project_folder(
                    self.project, folder, "reports"
                )
                self.assertIn(nested + "/", kilin.list_project_files(
                    self.project
                ))
                first = kilin.add_project_files(
                    self.project, nested, [self.original]
                )
                self.assertEqual(first, [nested + "/report.md"])
                self.assertEqual(kilin.add_project_files(
                    self.project, nested, [self.original]
                ), [nested + "/report-2.md"])
                self.original.write_text("edited", encoding="utf-8")
                self.assertEqual(kilin.add_project_files(
                    self.project, nested, [self.original], replace=True
                ), first)
                self.assertEqual(
                    (self.project.root / first[0]).read_text(), "edited"
                )
                self.assertEqual(kilin.remove_project_files(
                    self.project, [folder]
                ), [folder])
                self.assertFalse((self.project.root / folder).exists())
        self.assertEqual(profile.read_bytes(), before)
        reopened = kilin.open_project(self.project.root)
        self.assertEqual(reopened.creation_provenance,
                         self.project.creation_provenance)

    def test_invalid_paths_and_names_do_not_create_entries(self) -> None:
        for folder in ("sources", "outputs/../sources", "outputs//a",
                       "templates/missing", "templates/.. ", "outputs/."):
            with self.subTest(folder=folder), self.assertRaises(ValueError):
                kilin.add_project_files(self.project, folder, [self.original])
        for name in ("", "..", "a/b", "a\\b", "a\x00b", "a. ", "C:x"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                kilin.create_project_folder(self.project, "templates", name)
        self.assertEqual(list((self.project.root / "templates").iterdir()), [])

    def test_creation_never_replaces_existing_entries(self) -> None:
        kilin.add_project_files(self.project, "templates", [self.original])
        kilin.create_project_folder(self.project, "templates", "custom")
        for name in ("report.md", "custom"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                kilin.create_project_folder(self.project, "templates", name)
        target = self.project.root / "templates/report.md"
        self.assertEqual(target.read_text(), "original")

    def test_nested_symlink_and_recursive_copy_are_rejected(self) -> None:
        folder = kilin.create_project_folder(
            self.project, "templates", "custom"
        )
        with self.assertRaisesRegex(ValueError, "subtree"):
            kilin.add_project_files(
                self.project, folder, [self.project.root / "templates"]
            )
        outside = self.root / "outside"
        outside.mkdir()
        link = self.project.root / folder / "link"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (NotImplementedError, OSError):
            self.skipTest("Symbolic links are unavailable")
        with self.assertRaises(ValueError):
            kilin.add_project_files(self.project, folder + "/link",
                                    [self.original])
        with self.assertRaises(ValueError):
            kilin.create_project_folder(self.project, folder + "/link", "x")
        self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
