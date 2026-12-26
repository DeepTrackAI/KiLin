"""Test projects that mirror one original source folder.

Exercise the first copy, later changes of the original, damaged or edited
copies, and links, with real files in temporary folders. Ownership of the
copies and interrupted updates have their own module.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from kilin import project
from kilin._source_ownership import read_mirror_manifest
from kilin.project_type import project_type

from tests.kilin._project_support import ProjectFixture


class TestProjectWorkspace(ProjectFixture):
    """Test managed copies, change detection, ownership, and conflicts."""

    def setUp(self) -> None:
        """Prepare a disposable source repository and workspace folder."""

        super().setUp()
        self.source = self._folder("original")
        self.sandbox = self._folder("sandbox")
        self.suffix = project_type("code").extensions[0]
        self.file = f"pkg/module{self.suffix}"
        self._write(self.source, self.file, "first version\n")
        self._write(self.source, "ignore.unselected_ext", "ignore\n")

    def _prepare(self, type_id: str = "code") -> project.QAProject:
        """Synchronize the test source into its disposable workspace.

        Parameters
        ----------
        type_id: str, optional
            Existing project type, defaulting to code.

        Returns
        -------
        QAProject
            Project opened after synchronizing the source snapshot.

        """

        if hasattr(self, "mirror"):
            return project.synchronize_project_workspace(
                self.source, self.mirror.root
            )
        self.mirror = project.prepare_project_workspace(
            self.source, type_id, self.sandbox
        )
        return self.mirror

    def test_initial_workspace_copies_only_selected_sources(self) -> None:
        """Do not edit originals or mirror files excluded by source rules."""

        result = self._prepare()
        self.assertTrue(result.root.is_relative_to(self.sandbox))
        self.assertEqual(result.profile.type_id, "code")
        self.assertEqual(result.profile.source, "sources")
        self.assertEqual(result.source, result.root / "sources")
        self.assertEqual(
            (result.source / self.file).read_text(encoding="utf-8"),
            "first version\n",
        )
        self.assertFalse(
            (result.source / "ignore.unselected_ext").exists()
        )
        self.assertTrue(result.indexes.is_dir())
        self.assertTrue(result.logs.is_dir())
        self.assertTrue((result.root / "source_snapshot.json").is_file())
        manifest = json.loads(
            (result.root / "source_snapshot.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["source_directory"], str(self.source))
        self.assertEqual((self.source / self.file).read_text(encoding="utf-8"),
                         "first version\n")

    def test_reopen_unchanged_workspace_preserves_identical_copy(self) -> None:
        """Do not replace the snapshot file when no source changed."""

        first = self._prepare()
        snapshot = first.source / self.file
        before = snapshot.stat()
        second = self._prepare()
        self.assertEqual(first.root, second.root)
        self.assertEqual(snapshot.stat().st_ino, before.st_ino)
        self.assertEqual(
            snapshot.read_text(encoding="utf-8"), "first version\n"
        )

    def test_added_modified_and_removed_files_are_synchronized(self) -> None:
        """Reflect all source changes while leaving originals intact."""

        first = self._prepare()
        extra = f"pkg/extra{self.suffix}"
        self._write(self.source, self.file, "modified first version\n")
        self._write(self.source, extra, "added version\n")
        second = self._prepare()
        self.assertEqual(second.root, first.root)
        self.assertEqual(
            (second.source / self.file).read_text(encoding="utf-8"),
            "modified first version\n",
        )
        self.assertEqual(
            (second.source / extra).read_text(encoding="utf-8"),
            "added version\n",
        )
        (self.source / self.file).unlink()
        third = self._prepare()
        self.assertFalse((third.source / self.file).exists())
        self.assertTrue((third.source / extra).is_file())

    def test_deletion_prunes_empty_snapshot_directories(self) -> None:
        """Remove nested directories once their last selected file goes."""

        file = f"unneeded/deep/nested{self.suffix}"
        self._write(self.source, file, "temporary\n")
        first = self._prepare()
        self.assertTrue((first.source / "unneeded/deep").is_dir())
        (self.source / file).unlink()
        refreshed = self._prepare()
        self.assertFalse((refreshed.source / "unneeded").exists())
        self.assertTrue((refreshed.source / "pkg").exists())

    def test_corrupt_manifest_rejects_without_rebuilding(self) -> None:
        """Invalid ownership cannot authorize replacing any local copy."""

        first = self._prepare()
        extra = self._write(first.source, "stale.txt", "stale\n")
        manifest = first.root / "source_snapshot.json"
        manifest.write_text("{broken", encoding="utf-8")
        before = {path.relative_to(first.root): path.read_bytes()
                  for path in first.root.rglob("*") if path.is_file()}
        with self.assertRaisesRegex(ValueError, "mirror provenance"):
            self._prepare()
        self.assertEqual(
            {path.relative_to(first.root): path.read_bytes()
             for path in first.root.rglob("*") if path.is_file()}, before,
        )
        self.assertEqual(extra.read_text(encoding="utf-8"), "stale\n")
        self.assertEqual((first.source / self.file).read_text(),
                         "first version\n")

    def test_stale_manifest_structure_rejects_without_rebuilding(self):
        """Readable but invalid ownership leaves every saved file intact."""

        initial = self._prepare()
        snapshot_path = initial.root / "source_snapshot.json"
        snapshot_path.write_text(
            json.dumps({"source_directory": str(self.source)}),
            encoding="utf-8",
        )
        before = snapshot_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "mirror provenance"):
            self._prepare()
        self.assertEqual(snapshot_path.read_bytes(), before)
        self.assertEqual(
            (initial.source / self.file).read_text(encoding="utf-8"),
            "first version\n",
        )

    def test_collision_of_identical_source_basenames(self) -> None:
        """Give independently owned source paths distinct workspace roots."""

        root_a = self._folder("origin-a")
        root_b = self._folder("origin-b")
        source_a = root_a / "same"
        source_b = root_b / "same"
        source_a.mkdir()
        source_b.mkdir()
        self._write(source_a, f"one{self.suffix}", "first\n")
        self._write(source_b, f"two{self.suffix}", "second\n")
        first = project.prepare_project_workspace(
            source_a, "code", self.sandbox
        )
        second = project.prepare_project_workspace(
            source_b, "code", self.sandbox
        )
        self.assertNotEqual(first.root, second.root)
        self.assertTrue((first.source / f"one{self.suffix}").is_file())
        self.assertTrue((second.source / f"two{self.suffix}").is_file())
        self.assertEqual(
            project.synchronize_project_workspace(
                source_b, second.root
            ).root,
            second.root,
        )

    def test_workspace_rejects_wrong_kind_without_rewriting_profile(
        self,
    ) -> None:
        """Do not replace a managed workspace's registered project type."""

        original = self._prepare()
        before = (original.root / "profile.ini").read_bytes()
        independent = project.prepare_project_workspace(
            self.source, "literature", self.sandbox
        )
        self.assertNotEqual(independent.root, original.root)
        self.assertEqual(independent.profile.type_id, "literature")
        self.assertEqual((original.root / "profile.ini").read_bytes(),
                         before)

    def test_older_mirror_source_folder_is_rejected(self) -> None:
        """Retired named mirrors are neither moved nor synchronized."""

        first = self._prepare()
        older = first.root / self.source.name
        first.source.rename(older)
        self._edit(first.root, "project", "source", self.source.name)
        self._write(self.source, "pkg/extra" + self.suffix, "new\n")
        before = {
            p.relative_to(first.root): p.read_bytes()
            for p in first.root.rglob("*") if p.is_file()
        }
        with self.assertRaisesRegex(ValueError, "project.source"):
            self._prepare()
        self.assertFalse((first.root / "sources").exists())
        self.assertEqual(before, {
            p.relative_to(first.root): p.read_bytes()
            for p in first.root.rglob("*") if p.is_file()
        })
        self.assertFalse((older / "pkg" / f"extra{self.suffix}").exists())


    def test_workspace_rejects_tampered_profile_source(self) -> None:
        """Reject profile sources that no longer point to the owned copy."""

        first = self._prepare()
        (first.root / "other").mkdir()
        self._edit(first.root, "project", "source", "other")
        with self.assertRaisesRegex(ValueError, "project.source"):
            self._prepare()

    def test_workspace_rejects_bad_kind_paths_and_same_source_root(
        self,
    ) -> None:
        """Prevent unsupported kinds and an equal source/workspace root."""

        with self.assertRaisesRegex(ValueError, "type_id: Unknown project"):
            self._prepare("missing")
        with self.assertRaises(ValueError):
            project.prepare_project_workspace(
                self.source, "code", self.source
            )
        with self.assertRaises(FileNotFoundError):
            project.prepare_project_workspace(
                self.root / "missing", "code", self.sandbox
            )
        regular = self._write(self.root, "not-a-directory", "data")
        with self.assertRaises(NotADirectoryError):
            project.prepare_project_workspace(
                regular, "code", self.sandbox
            )

    def test_workspace_folder_name_is_sanitized(self) -> None:
        """Build a safe root name from a source basename with spaces."""

        source = self._folder("a special name")
        self._write(source, f"note{self.suffix}", "content\n")
        result = project.prepare_project_workspace(
            source, "code", self.sandbox
        )
        self.assertEqual(result.root.name, "project_a-special-name")

    def test_workspace_inside_source_does_not_recursively_copy_itself(
        self,
    ) -> None:
        """Exclude workspace files when its root is within the sources."""

        root = self.source / "workspaces"
        result = project.prepare_project_workspace(
            self.source, "code", root
        )
        self.assertTrue((result.source / self.file).is_file())
        self.assertFalse((result.source / "workspaces").exists())

    def test_unchanged_manifest_verifies_snapshot_content(
        self,
    ) -> None:
        """Detect modifications to a workspace copy of unchanged sources."""

        first = self._prepare()
        (first.source / self.file).write_text(
            "modified inside workspace\n", encoding="utf-8"
        )
        refreshed = self._prepare()
        self.assertEqual(
            (refreshed.source / self.file).read_text(encoding="utf-8"),
            "first version\n",
        )

    def test_workspace_rejects_symlinked_managed_source(self) -> None:
        """Never scan or synchronize a substituted external source copy."""

        first = self._prepare()
        outside = self._folder("symlink-target")
        shutil.rmtree(first.source)
        try:
            first.source.symlink_to(outside, target_is_directory=True)
        except (NotImplementedError, OSError):
            self.skipTest("Creating directory symlinks is unavailable")
        with self.assertRaisesRegex(ValueError, "must not be a link"):
            self._prepare()
        self.assertEqual(list(outside.iterdir()), [])

    def test_workspace_rejects_symlinked_managed_root(self) -> None:
        """Keep workspace ownership rooted within the chosen sandbox."""

        first = self._prepare()
        target = self.root / "displaced-managed-project"
        first.root.rename(target)
        try:
            first.root.symlink_to(target, target_is_directory=True)
        except (NotImplementedError, OSError):
            self.skipTest("Creating directory symlinks is unavailable")
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            project.synchronize_project_workspace(self.source, first.root)
        self.assertTrue((target / "source_snapshot.json").is_file())

    def test_snapshot_heals_missing_selected_file(self) -> None:
        """Recover a deleted copy even when its original is unchanged."""

        first = self._prepare()
        (first.source / self.file).unlink()
        refreshed = self._prepare()
        self.assertEqual(
            (refreshed.source / self.file).read_text(encoding="utf-8"),
            "first version\n",
        )

    def test_snapshot_heals_same_size_content_change(self) -> None:
        """Verify SHA-256, not only file existence or file size."""

        first = self._prepare()
        (first.source / self.file).write_text(
            "other version\n", encoding="utf-8"
        )
        refreshed = self._prepare()
        self.assertEqual(
            (refreshed.source / self.file).read_text(encoding="utf-8"),
            "first version\n",
        )

    def test_snapshot_preserves_extra_selected_file(self) -> None:
        """Untracked selected content is outside mirror ownership."""

        first = self._prepare()
        unexpected = self._write(
            first.source, f"pkg/unexpected{self.suffix}", "new file\n"
        )
        self._prepare()
        self.assertEqual(unexpected.read_text(), "new file\n")
        self.assertNotIn(
            unexpected.relative_to(first.source).as_posix(),
            read_mirror_manifest(first.root)["files"],
        )

    def test_snapshot_integrity_checks_previous_state_before_sync(
        self,
    ) -> None:
        """Repair tampered content even when the original also changed."""

        first = self._prepare()
        (first.source / self.file).write_text(
            "tampered version\n", encoding="utf-8"
        )
        new = f"pkg/new{self.suffix}"
        self._write(self.source, new, "new original\n")
        refreshed = self._prepare()
        self.assertEqual(
            (refreshed.source / self.file).read_text(encoding="utf-8"),
            "first version\n",
        )
        self.assertEqual(
            (refreshed.source / new).read_text(encoding="utf-8"),
            "new original\n",
        )

    def test_snapshot_repair_does_not_follow_symlink(self) -> None:
        """Treat a selected symlink in the copy as changed content."""

        first = self._prepare()
        untouched = self._write(self.root, "outside.txt", "outside\n")
        target = first.source / self.file
        target.unlink()
        try:
            target.symlink_to(untouched)
        except (NotImplementedError, OSError):
            self.skipTest("Creating file symlinks is unavailable")
        refreshed = self._prepare()
        self.assertFalse((refreshed.source / self.file).is_symlink())
        self.assertEqual(
            (refreshed.source / self.file).read_text(encoding="utf-8"),
            "first version\n",
        )
        self.assertEqual(untouched.read_text(encoding="utf-8"), "outside\n")

    def test_snapshot_incomplete_integrity_scan_is_not_accepted(
        self,
    ) -> None:
        """Never accept an incomplete snapshot verification as valid."""

        first = self._prepare()
        actual_scan = project.scan_repository

        def scan_with_failed_snapshot(directory, **options):
            report = actual_scan(directory, **options)
            if Path(directory) == first.source:
                report["complete"] = False
            return report

        with patch.object(
            project, "scan_repository", side_effect=scan_with_failed_snapshot
        ):
            with self.assertRaisesRegex(ValueError, "incomplete scan"):
                self._prepare()

    def test_snapshot_copy_is_stable_when_selected_files_unchanged(
        self,
    ) -> None:
        """Avoid unnecessary copies after successful content verification."""

        first = self._prepare()
        with patch.object(
            project.shutil, "copy2", wraps=project.shutil.copy2
        ) as copied:
            second = self._prepare()
        self.assertEqual(first.root, second.root)
        copied.assert_not_called()

    def test_removed_copy_can_disappear_after_integrity_check(
        self,
    ) -> None:
        """Tolerate a concurrently removed copied file during cleanup."""

        first = self._prepare()
        target = first.source / self.file
        (self.source / self.file).unlink()
        actual_verify = project._snapshot_content

        def delete_after_verification(*args):
            verified = actual_verify(*args)
            target.unlink()
            return verified

        with patch.object(
            project,
            "_snapshot_content",
            side_effect=delete_after_verification,
        ):
            refreshed = self._prepare()
        self.assertEqual(refreshed.root, first.root)
        self.assertFalse(target.exists())

    def test_workspace_uses_safe_fallback_for_punctuation_only_name(
        self,
    ) -> None:
        """Generate a nonempty workspace name for punctuation source IDs."""

        # Not "...": Windows drops trailing dots from folder names.
        source = self._folder("!!!")
        self._write(source, f"example{self.suffix}", "source")
        result = project.prepare_project_workspace(
            source, "code", self.sandbox
        )
        self.assertEqual(result.root.name, "project_project")
        self.assertTrue((result.source / f"example{self.suffix}").exists())

    def test_source_deleted_when_copy_was_already_removed(self) -> None:
        """Allow a deleted file to be absent from the mirrored snapshot."""

        result = self._prepare()
        (self.source / self.file).unlink()
        (result.source / self.file).unlink()
        reopened = self._prepare()
        self.assertFalse((reopened.source / self.file).exists())

    def test_workspace_handles_empty_selected_source(self) -> None:
        """Record ownership even when no source files are selected."""

        (self.source / self.file).unlink()
        result = self._prepare()
        self.assertTrue((result.root / "source_snapshot.json").is_file())
        self.assertFalse((result.source / self.file).exists())
        self.assertEqual(result.root, self._prepare().root)


class TestWorkspaceHelpers(ProjectFixture):
    """Cover manifest helpers and collision decisions independently."""

    def test_read_mirror_rejects_missing_corrupt_and_nonobject(self):
        """Missing, invalid, and unreadable ownership never grants access."""

        path = self.root / "source_snapshot.json"
        with self.assertRaisesRegex(ValueError, "requires saved"):
            read_mirror_manifest(self.root)
        for text in ("{", "[]", '"a"'):
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_mirror_manifest(self.root)
        value = {"format_version": 1, "files": {},
                 "source_directory": str(self.root / "original")}
        path.write_text(json.dumps(value), encoding="utf-8")
        self.assertEqual(read_mirror_manifest(self.root), value)
        with patch.object(Path, "read_text", side_effect=OSError("bad")):
            with self.assertRaisesRegex(OSError, "bad"):
                read_mirror_manifest(self.root)

    def test_write_json_is_sorted_atomic_and_creates_parents(self) -> None:
        """Write deterministic JSON without leaving the temporary file."""

        path = self.root / "nested" / "manifest.json"
        project._write_json(path, {"b": 2, "a": 1})
        self.assertEqual(
            path.read_text(encoding="utf-8"), '{\n  "a": 1,\n  "b": 2\n}\n'
        )
        self.assertFalse(path.with_suffix(".json.tmp").exists())
        project._write_json(path, {"different": True})
        self.assertEqual(json.loads(path.read_text()), {"different": True})

    def test_remove_empty_directories_preserves_nonempty_ones(self) -> None:
        """Prune only empty nested folders, ignoring expected OS errors."""

        root = self._folder("cleanup")
        (root / "empty" / "deep").mkdir(parents=True)
        self._write(root, "keep/file.txt", "content")
        (root / "untracked-empty").mkdir()
        project._remove_empty_directories(root, ("empty/deep/removed.txt",))
        self.assertFalse((root / "empty").exists())
        self.assertTrue((root / "keep").exists())
        self.assertTrue((root / "untracked-empty").is_dir())
        with patch.object(Path, "rmdir", side_effect=OSError("busy")):
            project._remove_empty_directories(
                root, ("empty/deep/removed.txt",),
            )
        self.assertTrue((root / "keep").exists())

    def test_select_workspace_root_for_new_and_known_owners(self) -> None:
        """A saved owner never turns repeated creation into a reopen."""

        source = self._folder("owner")
        parent = self._folder("projects")
        first = project.prepare_project_workspace(source, "code", parent)
        second = project.prepare_project_workspace(source, "code", parent)
        self.assertEqual(first.root.name, "project_owner")
        self.assertEqual(second.root.name, "project_owner-2")
        self.assertNotEqual(first.root, second.root)

    def test_select_workspace_root_avoids_unowned_preferred_root(
        self,
    ) -> None:
        """Even an empty or unknown default destination is skipped."""

        source = self._folder("owner")
        parent = self._folder("projects")
        occupied = parent / "project_owner"
        occupied.mkdir()
        marker = occupied / "keep.txt"
        marker.write_text("owned", encoding="utf-8")
        created = project.prepare_project_workspace(source, "code", parent)
        self.assertNotEqual(created.root, occupied)
        self.assertEqual(created.root.name, "project_owner-2")
        self.assertEqual(marker.read_text(encoding="utf-8"), "owned")

    def test_select_workspace_root_reuses_matching_collision_owner(
        self,
    ) -> None:
        """A matching collision owner also receives an independent sibling."""

        source = self._folder("owner")
        parent = self._folder("projects")
        first = project.prepare_project_workspace(source, "code", parent)
        second = project.prepare_project_workspace(source, "code", parent)
        third = project.prepare_project_workspace(source, "code", parent)
        self.assertEqual(second.root.name, first.root.name + "-2")
        self.assertEqual(third.root.name, first.root.name + "-3")
        self.assertNotEqual(third.root, second.root)


if __name__ == "__main__":
    unittest.main()
