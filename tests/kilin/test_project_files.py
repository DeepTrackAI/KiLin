"""Test GUI-independent management of outputs and template files.

Use disposable project directories to exercise file operations, naming,
replacement, deletion, containment, and project inventory without models.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections import UserList
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.project import initialize_project
from kilin.project_files import (
    add_project_files,
    list_project_files,
    remove_project_files,
    replace_project_file,
)


class TestProjectFiles(unittest.TestCase):
    """Exercise user-owned files in the two editable workspace folders."""

    def setUp(self) -> None:
        """Create an isolated project and external files."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        folder = self.root / "project"
        folder.mkdir()
        self.project = initialize_project(folder, "code")
        self.original = self.root / "report.md"
        self.original.write_text("# Original\n", encoding="utf-8")

    def test_both_editable_folders_accept_files(self) -> None:
        """Outputs and templates are equally editable through the core."""

        for folder in ("outputs", "templates"):
            with self.subTest(folder=folder):
                paths = add_project_files(
                    self.project, folder, [self.original]
                )
                self.assertEqual(paths, [f"{folder}/report.md"])
                target = self.project.root / paths[0]
                self.assertEqual(
                    target.read_text(encoding="utf-8"), "# Original\n"
                )
                self.assertEqual(
                    remove_project_files(self.project, paths), paths
                )
                self.assertFalse(target.exists())
        self.assertTrue(self.original.is_file())

    def test_name_collision_and_explicit_replacement(self) -> None:
        """New files use suffixes unless replacement is requested."""

        first = add_project_files(
            self.project, "outputs", [self.original]
        )
        second = add_project_files(
            self.project, "outputs", [self.original]
        )
        self.assertEqual(first, ["outputs/report.md"])
        self.assertEqual(second, ["outputs/report-2.md"])
        self.original.write_text("# Changed\n", encoding="utf-8")
        replaced = add_project_files(
            self.project, "outputs", [self.original], replace=True
        )
        self.assertEqual(replaced, first)
        self.assertEqual(
            (self.project.root / first[0]).read_text(encoding="utf-8"),
            "# Changed\n",
        )
        self.assertTrue((self.project.root / second[0]).exists())

    def test_replace_existing_file_in_both_folders(self) -> None:
        """Explicit replacement keeps the selected destination name."""

        for folder in ("outputs", "templates"):
            with self.subTest(folder=folder):
                path = add_project_files(
                    self.project, folder, [self.original]
                )[0]
                replacement = self.root / "replacement.txt"
                replacement.write_text("Replaced\n", encoding="utf-8")
                self.assertEqual(
                    replace_project_file(self.project, path, replacement),
                    path,
                )
                self.assertEqual(
                    (self.project.root / path).read_text(encoding="utf-8"),
                    "Replaced\n",
                )

    def test_folder_addition_and_deletion(self) -> None:
        """Nested directories and their files may be added or deleted."""

        source = self.root / "custom"
        source.mkdir()
        (source / "nested").mkdir()
        (source / "nested/example.md").write_text(
            "Example\n", encoding="utf-8"
        )
        paths = add_project_files(self.project, "templates", [source])
        self.assertEqual(paths, ["templates/custom"])
        self.assertIn(
            "templates/custom/nested/example.md",
            list_project_files(self.project),
        )
        self.assertEqual(remove_project_files(self.project, paths), paths)
        self.assertFalse((self.project.root / paths[0]).exists())
        self.assertTrue((source / "nested/example.md").exists())

    def test_empty_folders_remain_listed(self) -> None:
        """Core inventory includes empty outputs and templates folders."""

        listed = list_project_files(self.project)
        self.assertIn("outputs/", listed)
        self.assertIn("templates/", listed)
        self.assertIn("indexes/", listed)
        self.assertIn("memory/", listed)
        self.assertIn("profile.ini", listed)

    def test_inventory_rejects_linked_sources_before_traversal(self) -> None:
        """An opened project cannot authorize a replaced source root."""

        for predicate in ("is_symlink", "is_junction"):
            with self.subTest(predicate=predicate):
                with patch.object(
                    Path, predicate, autospec=True,
                    side_effect=lambda path: path == self.project.source,
                ), patch.object(Path, "walk") as walk:
                    with self.assertRaisesRegex(ValueError, "link"):
                        list_project_files(self.project)
                    walk.assert_not_called()

    def test_inventory_rejects_noncanonical_captured_source(self) -> None:
        """A fabricated source path must fail before any file listing."""

        for source in (
            self.project.root, self.root / "external",
            self.project.source / "nested",
        ):
            with self.subTest(source=source):
                captured = replace(self.project, source=source)
                with patch.object(Path, "walk") as walk:
                    with self.assertRaisesRegex(ValueError, "sources"):
                        list_project_files(captured)
                    walk.assert_not_called()

    def test_inventory_rejects_redirected_saved_profile(self) -> None:
        """Recheck the saved profile even when the captured path is valid."""

        profile = self.project.root / "profile.ini"
        redirected = profile.read_text(encoding="utf-8").replace(
            "source = sources", "source = documents"
        )
        profile.write_text(redirected, encoding="utf-8")
        with patch.object(Path, "walk") as walk:
            with self.assertRaisesRegex(ValueError, "project.source"):
                list_project_files(self.project)
            walk.assert_not_called()
        self.assertEqual(profile.read_text(encoding="utf-8"), redirected)
        self.assertTrue(self.project.source.is_dir())
        self.assertFalse((self.project.root / "documents").exists())

    def test_inventory_prunes_nested_links_before_enumerating(self) -> None:
        """Linked descendants must not expose their names or target files."""

        hidden = self.project.source / "linked"
        hidden.mkdir()
        (hidden / "hidden.py").write_text("hidden\n", encoding="utf-8")
        visible = self.project.source / "regular"
        visible.mkdir()
        (visible / "visible.py").write_text("visible\n", encoding="utf-8")
        scan = os.scandir

        def guarded_scan(path):
            if Path(path) == hidden:
                raise AssertionError("Linked target must not be enumerated.")
            return scan(path)

        for predicate in ("is_symlink", "is_junction"):
            with self.subTest(predicate=predicate):
                with patch.object(
                    Path, predicate, autospec=True,
                    side_effect=lambda path: path == hidden,
                ), patch("os.scandir", side_effect=guarded_scan):
                    listed = list_project_files(self.project)
                self.assertIn("sources/regular/", listed)
                self.assertIn("sources/regular/visible.py", listed)
                self.assertNotIn("sources/linked/", listed)
                self.assertNotIn("sources/linked/hidden.py", listed)

    def test_inventory_keeps_unavailable_types_and_missing_folders(
        self,
    ) -> None:
        """Read-only listing needs no plugin and repairs no derived folder."""

        profile = self.project.root / "profile.ini"
        saved = profile.read_text(encoding="utf-8").replace(
            "type_id = code", "type_id = unavailable_type"
        )
        profile.write_text(saved, encoding="utf-8")
        self.project.indexes.rmdir()
        (self.project.root / "memory").rmdir()
        with patch(
            "kilin.project._require_project_type",
            side_effect=AssertionError("Listing must not load project types"),
        ):
            listed = list_project_files(self.project)
        self.assertIn("sources/", listed)
        self.assertIn("profile.ini", listed)
        self.assertNotIn("indexes/", listed)
        self.assertNotIn("memory/", listed)
        self.assertEqual(profile.read_text(encoding="utf-8"), saved)
        self.assertFalse(self.project.indexes.exists())
        self.assertFalse((self.project.root / "memory").exists())

    def test_invalid_paths_and_managed_root_are_rejected(self) -> None:
        """Deletion cannot escape, or remove, a protected project folder."""

        for path in (
            "outputs", "templates", "profile.ini", "outputs/../logs/x",
            "/outputs/report.md", "outputs\\report.md", "C:/x",
        ):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    remove_project_files(self.project, [path])
        self.assertTrue((self.project.root / "profile.ini").exists())

    def test_linked_targets_and_parents_are_rejected(self) -> None:
        """A link cannot redirect a deletion outside a project."""

        outside = self.root / "outside.txt"
        outside.write_text("safe\n", encoding="utf-8")
        linked = self.project.root / "outputs/link.txt"
        linked.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "link"):
            remove_project_files(self.project, ["outputs/link.txt"])
        with self.assertRaisesRegex(ValueError, "link"):
            replace_project_file(
                self.project, "outputs/link.txt", self.original
            )
        self.assertEqual(outside.read_text(encoding="utf-8"), "safe\n")

    def test_junction_parent_is_not_editable(self) -> None:
        linked = self.project.root / "outputs" / "linked"
        linked.mkdir()
        protected = linked / "protected.md"
        protected.write_text("protected", encoding="utf-8")
        with patch.object(Path, "is_junction", autospec=True,
                          side_effect=lambda path: path == linked):
            with self.assertRaisesRegex(ValueError, "link|junction"):
                remove_project_files(
                    self.project, ["outputs/linked/protected.md"]
                )
            with self.assertRaisesRegex(ValueError, "link|junction"):
                add_project_files(
                    self.project, "outputs/linked", [self.original]
                )
        self.assertEqual(protected.read_text(encoding="utf-8"), "protected")
        self.assertFalse((linked / self.original.name).exists())

    def test_copy_does_not_descend_into_junction(self) -> None:
        source = self.root / "folder"
        linked = source / "linked"
        linked.mkdir(parents=True)
        (linked / "protected.md").write_text("protected", encoding="utf-8")
        with patch.object(Path, "is_junction", autospec=True,
                          side_effect=lambda path: path == linked):
            with self.assertRaisesRegex(ValueError, "link|junction"):
                add_project_files(self.project, "outputs", [source])
        self.assertFalse((self.project.root / "outputs/folder").exists())

    def test_case_aliases_cannot_partially_delete_a_batch(self) -> None:
        path = self.project.root / "outputs/report.md"
        path.write_text("first", encoding="utf-8")
        alias = path.with_name("REPORT.md")
        if not alias.exists():
            alias.write_text("second", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            remove_project_files(
                self.project, ["outputs/report.md", "outputs/REPORT.md"]
            )
        self.assertEqual(path.read_text(encoding="utf-8"), "first")
        self.assertTrue(alias.is_file())

    def test_all_removal_paths_are_checked_before_deleting(self) -> None:
        """Invalid second paths do not delete a valid first file."""

        path = add_project_files(
            self.project, "outputs", [self.original]
        )[0]
        with self.assertRaises(ValueError):
            remove_project_files(
                self.project, [path, "templates/does-not-exist.md"]
            )
        self.assertTrue((self.project.root / path).is_file())

    def test_duplicate_and_nested_removals_are_rejected(self) -> None:
        """Overlapping selections delete nothing, whatever their sequence."""

        source = self.root / "custom"
        (source / "nested").mkdir(parents=True)
        (source / "nested/example.md").write_text(
            "Example\n", encoding="utf-8"
        )
        folder = add_project_files(self.project, "templates", [source])[0]
        child = f"{folder}/nested/example.md"
        for selection in (list, tuple, UserList):
            for paths, message in (
                ([child, child], "Duplicate"),
                ([folder, child], "child"),
                ([child, folder], "child"),
            ):
                with self.subTest(selection=selection.__name__, paths=paths):
                    with self.assertRaisesRegex(ValueError, message):
                        remove_project_files(self.project, selection(paths))
                    self.assertTrue((self.project.root / child).is_file())

    def test_add_rejects_importing_own_managed_directory(self) -> None:
        """A folder may not recursively import itself."""

        with self.assertRaisesRegex(ValueError, "already"):
            add_project_files(
                self.project, "outputs", [self.project.root / "outputs"]
            )

    def test_bad_replacement_or_invalid_folder(self) -> None:
        """Only existing output/template files can be replaced."""

        with self.assertRaises(ValueError):
            replace_project_file(
                self.project, "templates/missing.md", self.original
            )
        with self.assertRaises(ValueError):
            add_project_files(self.project, "sources", [self.original])

    def test_any_sequence_of_paths_is_accepted(self) -> None:
        """Sequences other than lists behave like a list (issue 140)."""

        for selection in (UserList, tuple):
            with self.subTest(selection=selection.__name__):
                paths = add_project_files(
                    self.project, "outputs",
                    selection([self.original]),
                )
                self.assertEqual(paths, ["outputs/report.md"])
                paths = add_project_files(
                    self.project, "templates",
                    selection([str(self.original)]),
                )
                self.assertEqual(paths, ["templates/report.md"])
                self.assertEqual(
                    remove_project_files(
                        self.project,
                        selection(["outputs/report.md", *paths]),
                    ),
                    ["outputs/report.md", "templates/report.md"],
                )
                for folder in ("outputs", "templates"):
                    self.assertFalse(
                        (self.project.root / folder / "report.md").exists()
                    )

    def test_selections_that_are_not_path_sequences_are_rejected(
        self,
    ) -> None:
        """Strings are never read as one name per character (issue 140)."""

        path = add_project_files(
            self.project, "outputs", [self.original]
        )[0]
        for selection in (
            path, path.encode(), {path: True}, {path}, [], UserList(),
            None, [None], [123],
        ):
            with self.subTest(selection=selection):
                with self.assertRaises(ValueError):
                    add_project_files(self.project, "templates", selection)
                with self.assertRaises(ValueError):
                    remove_project_files(self.project, selection)
        self.assertTrue((self.project.root / path).is_file())
        self.assertEqual(
            list((self.project.root / "templates").iterdir()), []
        )

    def test_only_files_and_folders_with_common_names_are_copied(
        self,
    ) -> None:
        """Check a folder completely before the first file is copied."""

        with self.assertRaisesRegex(TypeError, "QAProject"):
            add_project_files(self.project.root, "outputs", [self.original])
        with self.assertRaisesRegex(ValueError, "true or false"):
            add_project_files(self.project, "outputs", [self.original],
                              replace="yes")
        folder = self.root / "folder"
        folder.mkdir()
        (folder / "good.md").write_text("good", encoding="utf-8")
        for name, prepare, message in (
            ("link", lambda path: path.symlink_to(self.original),
             "links"),
            ("pipe", lambda path: os.mkfifo(path), "regular file"),
            ("a:b.md", lambda path: path.write_text("x"),
             "Invalid workspace filename"),
        ):
            with self.subTest(name=name):
                path = folder / name
                if ":" in name and os.name == "nt":
                    self.skipTest("Windows has no such names")
                try:
                    prepare(path)
                except (OSError, AttributeError) as error:
                    self.skipTest(f"Not possible on this system: {error}")
                with self.assertRaisesRegex(ValueError, message):
                    add_project_files(self.project, "outputs", [folder])
                if name != "a:b.md":
                    with self.assertRaisesRegex(ValueError, "link|regular"):
                        add_project_files(self.project, "outputs", [path])
                path.unlink()
        with patch.object(Path, "walk", autospec=True, side_effect=(
            lambda path, on_error: on_error(PermissionError("denied"))
        )):
            with self.assertRaisesRegex(PermissionError, "denied"):
                add_project_files(self.project, "outputs", [folder])
        self.assertEqual(list((self.project.root / "outputs").iterdir()), [])

    def test_a_file_is_not_replaced_by_a_folder(self) -> None:
        """Replacing a file with itself changes nothing."""

        [path] = add_project_files(self.project, "outputs", [self.original])
        with self.assertRaisesRegex(ValueError, "file to replace it with"):
            replace_project_file(self.project, path, self.root)
        copy = self.project.root / path
        self.assertEqual(replace_project_file(self.project, path, copy), path)
        self.assertEqual(copy.read_text("utf-8"), "# Original\n")

    def test_the_inventory_ends_at_its_limit(self) -> None:
        """A very large project gives a shorter list, not an error."""

        outputs = self.project.root / "outputs"
        for number in range(6):
            (outputs / f"report-{number}.md").write_text("x")
        try:
            (outputs / "link.md").symlink_to(self.original)
        except OSError as error:
            self.skipTest(f"No links on this system: {error}")
        complete = list_project_files(self.project)
        self.assertNotIn("outputs/link.md", complete)
        for limit in (3, len(complete) - 1, len(complete)):
            with self.subTest(limit=limit), patch(
                "kilin.project_files._INVENTORY_LIMIT", limit,
            ):
                files = list_project_files(self.project)
                self.assertEqual(len(files), limit)
                self.assertLessEqual(set(files), set(complete))


if __name__ == "__main__":
    unittest.main()
