"""Test mirror ownership, rejected operations, and partial synchronization.

Every case uses disposable filesystem trees. Rejection checks compare file
bytes, directory entries, and symbolic-link targets before and after the
operation, including metadata outside the managed source folder.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import project
from kilin._source_ownership import (
    read_mirror_manifest, source_ownership, validate_mirror_manifest,
)


class TestMirrorOwnership(unittest.TestCase):

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.original = self.root / "original"
        self.original.mkdir()
        self.write(self.original, "a.py", "a original\n")
        self.write(self.original, "old.py", "old original\n")
        self.mirror = project.prepare_project_workspace(
            self.original, "code", self.root / "workspaces",
        )
        self.manifest = self.mirror.root / "source_snapshot.json"

    @staticmethod
    def write(root, relative, text):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    @staticmethod
    def inventory(root):
        entries = {}
        for path in root.rglob("*"):
            name = path.relative_to(root).as_posix()
            if path.is_symlink():
                entries[name] = ("link", str(path.readlink()))
            elif path.is_dir():
                entries[name] = ("directory",)
            else:
                entries[name] = ("file", path.read_bytes())
        return entries

    def synchronize(self, **options):
        return project.synchronize_project_workspace(
            self.original, self.mirror.root, **options,
        )

    def assert_rejected_unchanged(self, message):
        before = self.inventory(self.root)
        observed = []
        with self.assertRaisesRegex(ValueError, message):
            self.synchronize(on_organization=observed.append)
        self.assertEqual(self.inventory(self.root), before)
        self.assertEqual(observed, [])

    def test_missing_provenance_never_adopts_an_existing_project(self):
        self.manifest.unlink()
        self.write(self.mirror.source, "manual.py", "manual\n")
        self.assert_rejected_unchanged("requires saved mirror provenance")

    def test_conflicting_import_and_mirror_ownership_rejects_all_writes(self):
        (self.mirror.root / "sources.json").write_text("{}")
        self.assert_rejected_unchanged("Conflicting source ownership")

    def test_wrong_original_identity_cannot_authorize_synchronization(self):
        value = read_mirror_manifest(self.mirror.root)
        value["source_directory"] = str(self.root / "different")
        self.manifest.write_text(json.dumps(value))
        self.assert_rejected_unchanged("conflicts with saved mirror")

    def test_invalid_provenance_fields_preserve_all_saved_data(self):
        valid = read_mirror_manifest(self.mirror.root)
        invalid = [
            "{broken", "[]", '"a"',
            {"source_directory": str(self.original)},
            {key: value for key, value in valid.items()
             if key != "source_directory"},
            {**valid, "original": str(self.original)},
            {**valid, "format_version": True},
            {**valid, "format_version": 999},
            {**valid, "source_directory": "relative"},
            {**valid, "source_directory": str(self.original / "..")},
            {**valid, "files": []},
        ]
        for value in invalid:
            with self.subTest(value=value):
                self.manifest.write_text(
                    value if isinstance(value, str) else json.dumps(value)
                )
                self.assert_rejected_unchanged("mirror|manifest")

    def test_unsafe_duplicate_or_overlapping_file_paths_are_rejected(self):
        valid = read_mirror_manifest(self.mirror.root)
        record = valid["files"]["a.py"]
        for names in (
            ("../outside.py",), ("/absolute.py",), ("C:/outside.py",),
            ("a//b.py",), ("a/./b.py",), ("a\\b.py",),
            ("a.py", "a.py/child.py"), ("A/a.py", "a/b.py"),
            (".kilin_versions/a.py",),
        ):
            with self.subTest(names=names):
                value = {**valid, "files": {name: record for name in names}}
                self.manifest.write_text(json.dumps(value))
                self.assert_rejected_unchanged("manifest|Mirror|path")
        self.manifest.write_text(
            '{"files": {}, "files": {}, "format_version": 1, '
            '"source_directory": ' + json.dumps(str(self.original)) + '}',
        )
        self.assert_rejected_unchanged(
            "Repeated keys in source_snapshot.json: 'files'"
        )

    def test_untracked_collision_rejects_before_any_copy_or_deletion(self):
        (self.original / "old.py").unlink()
        self.write(self.original, "a.py", "changed original\n")
        self.write(self.original, "new.py", "new original\n")
        self.write(self.mirror.source, "new.py", "manual local\n")
        self.assert_rejected_unchanged("conflicts with untracked file")

    def test_directory_collision_preserves_its_untracked_descendants(self):
        self.write(self.original, "new.py", "new original\n")
        self.write(self.mirror.source, "new.py/manual.txt", "manual\n")
        self.assert_rejected_unchanged("destination is not a file")

    def test_untracked_file_cannot_be_replaced_by_a_source_directory(self):
        self.write(self.original, "nested/new.py", "new original\n")
        self.write(self.mirror.source, "nested", "manual local\n")
        self.assert_rejected_unchanged("parent is not a folder")

    def test_owned_file_replaced_by_directory_is_not_recursively_deleted(self):
        (self.mirror.source / "a.py").unlink()
        self.write(self.mirror.source, "a.py/manual.txt", "manual\n")
        self.assert_rejected_unchanged("destination is not a file")

    def test_tracked_original_file_can_become_a_directory(self):
        (self.original / "a.py").unlink()
        self.write(self.original, "a.py/nested.py", "nested original\n")
        self.synchronize()
        self.assertTrue((self.mirror.source / "a.py").is_dir())
        self.assertEqual((self.mirror.source / "a.py/nested.py").read_text(),
                         "nested original\n")
        self.assertEqual(set(read_mirror_manifest(self.mirror.root)["files"]),
                         {"a.py/nested.py", "old.py"})

    def test_fully_tracked_original_directory_can_become_a_file(self):
        self.write(self.original, "nested.py/first.py", "first\n")
        self.write(self.original, "nested.py/deeper/second.py", "second\n")
        self.synchronize()
        shutil.rmtree(self.original / "nested.py")
        self.write(self.original, "nested.py", "replacement original\n")
        self.synchronize()
        self.assertEqual((self.mirror.source / "nested.py").read_text(),
                         "replacement original\n")
        self.assertEqual(set(read_mirror_manifest(self.mirror.root)["files"]),
                         {"a.py", "nested.py", "old.py"})

    def test_directory_to_file_preserves_untracked_files_and_empty_folders(
        self,
    ):
        self.write(self.original, "nested.py/tracked.py", "tracked\n")
        self.synchronize()
        shutil.rmtree(self.original / "nested.py")
        self.write(self.original, "nested.py", "replacement original\n")
        local = self.mirror.source / "nested.py"
        untracked = self.write(local, "manual.txt", "manual local\n")
        self.assert_rejected_unchanged("destination is not a file")
        untracked.unlink()
        (local / "manual-empty").mkdir()
        self.assert_rejected_unchanged("destination is not a file")

    def test_linked_parent_cannot_redirect_a_tracked_operation(self):
        self.write(self.original, "nested/a.py", "nested original\n")
        self.synchronize()
        outside = self.root / "outside"
        (self.mirror.source / "nested").rename(outside)
        try:
            (self.mirror.source / "nested").symlink_to(
                outside, target_is_directory=True,
            )
        except (OSError, NotImplementedError):
            self.skipTest("Creating directory symlinks is unavailable")
        self.write(self.original, "nested/a.py", "changed original\n")
        self.assert_rejected_unchanged("parent cannot be a link")

    def test_junction_parent_rejects_before_any_operation(self):
        self.write(self.original, "nested/a.py", "nested original\n")
        self.synchronize()
        parent = self.mirror.source / "nested"
        actual = Path.is_junction

        def junction(path):
            return path == parent or actual(path)

        with patch.object(Path, "is_junction", junction):
            self.assert_rejected_unchanged("parent cannot be a link")

    def test_ownership_metadata_links_and_directories_are_not_missing(self):
        payload = self.manifest.read_bytes()
        self.manifest.unlink()
        self.manifest.mkdir()
        self.assert_rejected_unchanged("must be a regular file")
        self.manifest.rmdir()
        outside = self.root / "outside.json"
        outside.write_bytes(payload)
        for target in (outside, self.root / "missing.json"):
            with self.subTest(target=target.name):
                try:
                    self.manifest.symlink_to(target)
                except (OSError, NotImplementedError):
                    self.skipTest("Creating file symlinks is unavailable")
                try:
                    self.assert_rejected_unchanged("must be a regular file")
                finally:
                    self.manifest.unlink()

    def test_untracked_files_links_empty_folders_and_versions_survive(self):
        self.write(self.mirror.source, "manual.py", "manual selected\n")
        self.write(self.mirror.source, "private.data", "manual unselected\n")
        self.write(self.mirror.source, ".kilin_versions/a.py", "archive\n")
        (self.mirror.source / "manual-empty").mkdir()
        outside = self.write(self.root, "outside.py", "outside\n")
        with self.subTest(entry="manual-link.py"):
            try:
                (self.mirror.source / "manual-link.py").symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Creating file symlinks is unavailable")
        (self.original / "old.py").unlink()
        self.write(self.original, "a.py", "updated original\n")
        before = self.inventory(self.mirror.source)
        self.synchronize()
        after = self.inventory(self.mirror.source)
        for name in set(before) - {"a.py", "old.py"}:
            self.assertEqual(after[name], before[name])
        self.assertEqual(set(read_mirror_manifest(self.mirror.root)["files"]),
                         {"a.py"})
        self.assertEqual(outside.read_text(), "outside\n")

    def test_partial_copy_records_success_and_can_resume_without_adoption(
        self,
    ):
        (self.original / "old.py").unlink()
        self.write(self.original, "b.py", "b original\n")
        self.write(self.original, "c.py", "c original\n")
        original_bytes = self.inventory(self.original)
        copy = shutil.copy2

        def fail_c(source, destination, **options):
            if source.name == "c.py":
                destination.write_bytes(b"incomplete")
                raise OSError("copy failed")
            return copy(source, destination, **options)

        with patch.object(project.shutil, "copy2", side_effect=fail_c):
            with self.assertRaisesRegex(OSError, "copy failed"):
                self.synchronize()
        saved = read_mirror_manifest(self.mirror.root)
        self.assertEqual(set(saved["files"]), {"a.py", "b.py"})
        self.assertFalse((self.mirror.source / "old.py").exists())
        self.assertFalse((self.mirror.source / "c.py").exists())
        self.assertFalse(list(self.mirror.source.glob("*.tmp")))
        copied_inode = (self.mirror.source / "b.py").stat().st_ino
        self.synchronize()
        self.assertEqual((self.mirror.source / "b.py").stat().st_ino,
                         copied_inode)
        self.assertEqual((self.mirror.source / "c.py").read_text(),
                         "c original\n")
        self.assertEqual(self.inventory(self.original), original_bytes)

    def test_partial_deletion_records_only_successfully_removed_files(self):
        (self.original / "a.py").unlink()
        (self.original / "old.py").unlink()
        actual = Path.unlink

        def fail_old(path, *args, **kwargs):
            if path == self.mirror.source / "old.py":
                raise OSError("deletion failed")
            return actual(path, *args, **kwargs)

        with patch.object(Path, "unlink", fail_old):
            with self.assertRaisesRegex(OSError, "deletion failed"):
                self.synchronize()
        self.assertEqual(set(read_mirror_manifest(self.mirror.root)["files"]),
                         {"old.py"})
        self.assertFalse((self.mirror.source / "a.py").exists())
        self.assertEqual((self.mirror.source / "old.py").read_text(),
                         "old original\n")
        self.synchronize()
        self.assertEqual(read_mirror_manifest(self.mirror.root)["files"], {})

    def test_changed_original_during_copy_does_not_replace_local_bytes(self):
        self.write(self.original, "a.py", "updated original\n")
        before = self.inventory(self.mirror.root)
        copy = shutil.copy2

        def changed_copy(source, destination, **options):
            result = copy(source, destination, **options)
            destination.write_bytes(b"different content")
            return result

        with patch.object(project.shutil, "copy2", side_effect=changed_copy):
            with self.assertRaisesRegex(OSError, "changed during copy"):
                self.synchronize()
        after = self.inventory(self.mirror.root)
        # Semantic reconciliation may create its normal writer lock after
        # a physical attempt; sources and provenance must remain identical.
        after.pop(".source_manifest.json.lock", None)
        before.pop(".source_manifest.json.lock", None)
        self.assertEqual(after, before)

    def test_concurrent_new_destination_is_not_overwritten(self):
        self.write(self.original, "new.py", "new original\n")
        target = self.mirror.source / "new.py"
        copy = shutil.copy2

        def appear_during_copy(source, destination, **options):
            result = copy(source, destination, **options)
            target.write_text("concurrent manual\n")
            return result

        with patch.object(project.shutil, "copy2",
                          side_effect=appear_during_copy):
            with self.assertRaises(FileExistsError):
                self.synchronize()
        self.assertEqual(target.read_text(), "concurrent manual\n")
        self.assertNotIn("new.py",
                         read_mirror_manifest(self.mirror.root)["files"])

    def test_original_failure_is_preserved_if_provenance_write_also_fails(
        self,
    ):
        self.write(self.original, "b.py", "b original\n")
        self.write(self.original, "c.py", "c original\n")
        copy = shutil.copy2

        def fail_c(source, destination, **options):
            if source.name == "c.py":
                raise OSError("primary copy failure")
            return copy(source, destination, **options)

        with patch.object(project.shutil, "copy2", side_effect=fail_c), \
                patch.object(project, "_write_json",
                             side_effect=OSError("metadata failure")):
            with self.assertRaisesRegex(OSError, "primary copy failure") as cm:
                self.synchronize()
        self.assertTrue(any("metadata failure" in note
                            for note in cm.exception.__notes__))
        self.assertEqual((self.mirror.source / "b.py").read_text(),
                         "b original\n")
        self.assertFalse((self.mirror.source / "c.py").exists())

    def test_missing_original_and_local_copies_preserve_readable_ownership(
        self,
    ):
        valid = read_mirror_manifest(self.mirror.root)
        shutil.rmtree(self.original)
        (self.mirror.source / "a.py").unlink()
        self.assertEqual(read_mirror_manifest(self.mirror.root), valid)
        self.assertEqual(source_ownership(self.mirror.root), "mirror")

    def test_workspace_relocation_keeps_the_same_explicit_mirror_owner(self):
        before = read_mirror_manifest(self.mirror.root)
        moved = self.root / "moved"
        self.mirror.root.rename(moved)
        self.mirror = project.open_project(moved)
        self.manifest = moved / "source_snapshot.json"
        self.assertEqual(read_mirror_manifest(moved), before)
        self.write(self.original, "new.py", "new original\n")
        self.synchronize()
        self.assertEqual((self.mirror.source / "new.py").read_text(),
                         "new original\n")

    def test_workspace_moved_inside_original_excludes_only_its_own_tree(self):
        moved = self.original / "moved-workspace"
        self.mirror.root.rename(moved)
        self.mirror = project.open_project(moved)
        self.synchronize()
        self.assertEqual(set(read_mirror_manifest(moved)["files"]),
                         {"a.py", "old.py"})
        self.assertFalse((self.mirror.source / "moved-workspace").exists())
        self.assertEqual((self.mirror.source / "a.py").read_text(),
                         "a original\n")

    def test_failed_fresh_creation_rolls_back_copies_and_partial_provenance(
        self,
    ):
        destination = self.root / "failed-creation"
        copy = shutil.copy2
        original_bytes = self.inventory(self.original)

        def fail_second(source, target, **options):
            if source.name == "old.py":
                raise OSError("initial copy failed")
            return copy(source, target, **options)

        with patch.object(project.shutil, "copy2", side_effect=fail_second):
            with self.assertRaisesRegex(OSError, "initial copy failed"):
                project.prepare_project_workspace(
                    self.original, "code", destination,
                )
        self.assertEqual(list(destination.iterdir()), [])
        self.assertEqual(self.inventory(self.original), original_bytes)

    def test_invalid_content_record_is_rejected_without_disk_inference(self):
        value = read_mirror_manifest(self.mirror.root)
        for record in (
            {"size_bytes": True, "sha256": "0" * 64},
            {"size_bytes": -1, "sha256": "0" * 64},
            {"size_bytes": 1, "sha256": "not a digest"},
            {"size_bytes": 1, "sha256": "0" * 64, "mtime": 0},
        ):
            with self.subTest(record=record):
                invalid = deepcopy(value)
                invalid["files"]["a.py"] = record
                with self.assertRaises(ValueError):
                    validate_mirror_manifest(invalid)

    def test_original_must_be_a_folder_outside_the_mirror(self):
        for source, error, message in (
            (self.original / "a.py", NotADirectoryError, "source folder"),
            (self.mirror.root, ValueError, "outside"),
            (self.mirror.source, ValueError, "outside"),
        ):
            before = self.inventory(self.root)
            with self.subTest(source=source.name):
                with self.assertRaisesRegex(error, message):
                    project.synchronize_project_workspace(
                        source, self.mirror.root,
                    )
                self.assertEqual(self.inventory(self.root), before)

    def test_changes_between_the_plan_and_the_copy_are_noticed(self):
        """Nothing is copied over what the plan has not seen."""

        apply = project._synchronize_snapshot
        value = read_mirror_manifest(self.mirror.root)
        other = {**value, "files": {
            name: value["files"][name] for name in ("a.py",)
        }}
        new = self.original / "new.py"
        outside = self.write(self.root, "outside.py", "outside\n")

        def link():
            new.unlink()
            try:
                new.symlink_to(outside)
            except OSError as error:
                self.skipTest(f"No links on this system: {error}")

        for change, message in (
            (lambda: self.manifest.write_text(json.dumps(other)),
             "provenance changed; synchronize again"),
            (lambda: self.write(self.mirror.source, "new.py", "mine\n"),
             "conflicts with untracked file"),
            (link, "became a link"),
        ):
            with self.subTest(message=message):
                self.manifest.write_text(json.dumps(value))
                new.unlink(missing_ok=True)
                self.write(self.original, "new.py", "new original\n")
                (self.mirror.source / "new.py").unlink(missing_ok=True)

                def change_first(*args):
                    change()
                    apply(*args)

                with (
                    patch.object(project, "_synchronize_snapshot",
                                 change_first),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    self.synchronize()
                copy = self.mirror.source / "new.py"
                self.assertIn(copy.read_text() if copy.exists() else "",
                              ("", "mine\n"))
        self.assertEqual(outside.read_text(), "outside\n")

    def test_a_record_that_changes_while_copying_is_not_replaced(self):
        copy = shutil.copy2
        self.write(self.original, "a.py", "a changed\n")
        value = read_mirror_manifest(self.mirror.root)
        other = {**value, "source_directory": str(self.root / "different")}

        def copy_and_change(source, target, **options):
            self.manifest.write_text(json.dumps(other))
            return copy(source, target, **options)

        with patch.object(project.shutil, "copy2", copy_and_change):
            with self.assertRaisesRegex(ValueError, "changed during sync"):
                self.synchronize()
        self.assertEqual(read_mirror_manifest(self.mirror.root), other)

    def test_a_new_mirror_must_be_the_only_owner(self):
        """Neither plan, copy nor record over sources of somebody else."""

        with self.assertRaisesRegex(ValueError, "already has source"):
            project._plan_snapshot(
                self.mirror, self.original, self.mirror.root.parent, None,
            )
        plan = project._MirrorPlan(
            None, read_mirror_manifest(self.mirror.root), (), (),
        )
        with self.assertRaisesRegex(ValueError, "creation ownership"):
            project._synchronize_snapshot(
                self.mirror, self.original, plan, None,
            )
        copy = shutil.copy2
        parent = self.root / "others"

        def copy_and_claim(source, target, **options):
            root = target.parents[1]
            (root / "sources.json").write_text(
                '{"version": 1, "sources": []}', encoding="utf-8",
            )
            return copy(source, target, **options)

        with patch.object(project.shutil, "copy2", copy_and_claim):
            with self.assertRaisesRegex(ValueError, "during creation"):
                project.prepare_project_workspace(
                    self.original, "code", parent,
                )
        [left] = parent.iterdir()
        self.assertEqual([path.name for path in left.iterdir()],
                         ["sources.json"])

    def test_links_and_junctions_are_neither_followed_nor_removed(self):
        with self.assertRaisesRegex(ValueError, "ordinary directory"):
            project._mirror_target(self.root / "missing", "a.py")
        folder = self.mirror.source / "folder"
        junction = folder / "junction"
        junction.mkdir(parents=True)
        self.write(folder, "a.py", "tracked\n")
        with patch.object(Path, "is_junction", autospec=True,
                          side_effect=lambda path: path == junction):
            self.assertFalse(project._removable_mirror_directory(
                self.mirror.source, folder, {"folder/a.py"},
            ))
        target = self.root / "target"
        target.mkdir()
        link = self.mirror.source / "linked"
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"No links on this system: {error}")
        project._remove_empty_directories(
            self.mirror.source, ("linked/a.py",),
        )
        self.assertTrue(link.is_symlink())
        self.assertTrue(target.is_dir())


if __name__ == "__main__":
    unittest.main()
