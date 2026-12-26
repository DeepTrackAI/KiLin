"""Test the records in ``sources.json`` and the names of the copies.

Cover missing and damaged records, equal names, links, and writes that fail.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from kilin import workspace

from tests.kilin._workspace_support import WorkspaceFixture


class TestWorkspaceProvenance(WorkspaceFixture):
    """Validate source-origin metadata and deterministic naming.

    """

    def test_missing_manifest_is_treated_as_no_previous_records(self) -> None:
        """An absent provenance file does not crash subsequent imports."""

        original = self._file("one.py")
        self._prepare([original])
        (self.destination / "sources.json").unlink()
        second = self._file("two.py")
        self._prepare([second])
        self.assertEqual(len(self._records()), 1)
        self.assertEqual(self._records()[0]["original"], str(second))

    def test_invalid_manifest_structure_is_rejected(self) -> None:
        """Reject invalid JSON, versions, and source-list representations."""

        self._prepare([self._file("code.py")])
        invalid = (
            "{broken",
            "[]",
            "{}",
            '{"version": 1, "sources": []}',
            '{"version": 3, "sources": []}',
            '{"version": 2, "sources": null}',
            '{"version": 2, "sources": {}}',
        )
        for raw in invalid:
            with self.subTest(payload=raw):
                (self.destination / "sources.json").write_text(
                    raw, encoding="utf-8"
                )
                with self.assertRaises((ValueError, json.JSONDecodeError)):
                    self._prepare([])

    def test_invalid_source_record_entries_are_rejected(self) -> None:
        """Disallow records without string source or name attributes."""

        self._prepare([self._file("code.py")])
        invalid = (
            [None],
            [4],
            [{}],
            [{"original": 5, "name": "item.py"}],
            [{"original": "/tmp/item.py", "name": None}],
        )
        for record in invalid:
            with self.subTest(record=record):
                self._write_records(record)
                with self.assertRaisesRegex(ValueError, "source entry"):
                    self._prepare([])

    def test_invalid_destination_names_are_rejected(self) -> None:
        """An origin record cannot redirect imports by path traversal."""

        original = self._file("code.py")
        self._prepare([original])
        valid = self._records()[0]
        for name in (
            "", ".", "..", "../outside", "sub/file.py", "a\0b",
            ".kilin_versions",
        ):
            with self.subTest(name=name):
                self._write_records(
                    [{**valid, "name": name}]
                )
                with self.assertRaisesRegex(ValueError, "source name"):
                    self._prepare([])

    def test_existing_untracked_filename_is_disambiguated(self) -> None:
        """Do not overwrite an unrelated file already inside sources."""

        self._prepare([self._file("initial.py")])
        original = self._file("external/existing.py")
        untracked = self.destination / "sources/existing.py"
        untracked.write_text("keep = True\n", encoding="utf-8")
        self._prepare([original])
        digest = sha256(str(original).encode()).hexdigest()[:8]
        name = f"existing-{digest}.py"
        self.assertEqual(
            untracked.read_text(encoding="utf-8"), "keep = True\n"
        )
        self.assertTrue((untracked.parent / name).exists())

    def test_hashed_collision_is_rejected(self) -> None:
        """Do not allocate names already occupied or reserved."""

        original = self._file("external/existing.py")
        digest = sha256(str(original).encode()).hexdigest()[:8]
        records = {"existing.py", f"existing-{digest}.py"}
        with self.assertRaisesRegex(ValueError, "distinct source name"):
            workspace._unique_name(original, records, self.root)

    def test_records_are_written_atomically_with_temporary_sibling(
        self,
    ) -> None:
        """A successful import leaves a complete JSON file and no temp."""

        self._prepare([self._file("code.py")])
        self.assertFalse((self.destination / "sources.json.tmp").exists())
        raw = (self.destination / "sources.json").read_text(encoding="utf-8")
        self.assertTrue(raw.endswith("\n"))
        self.assertEqual(json.loads(raw)["version"],
                         workspace.SOURCE_MANIFEST_VERSION)

    def test_failed_manifest_replacement_cleans_temporary_file(
        self,
    ) -> None:
        """A failed metadata replacement retains the previous manifest."""

        original = self._file("code.py")
        self._prepare([original])
        manifest = self.destination / "sources.json"
        before = manifest.read_bytes()
        with patch.object(
            workspace.Path,
            "replace",
            side_effect=OSError("replace failed"),
        ):
            with self.assertRaisesRegex(OSError, "replace failed"):
                self._prepare([original])
        self.assertEqual(manifest.read_bytes(), before)
        self.assertFalse(list(self.destination.glob(".sources.json.*.tmp")))

    def test_manifest_temporary_creation_error_preserves_old_data(
        self,
    ) -> None:
        """A failed temporary creation must not remove metadata."""

        original = self._file("code.py")
        self._prepare([original])
        manifest = self.destination / "sources.json"
        before = manifest.read_bytes()
        with patch(
            "kilin.atomic_writes.NamedTemporaryFile",
            side_effect=OSError("no temporary file"),
        ):
            with self.assertRaisesRegex(OSError, "no temporary file"):
                self._prepare([original])
        self.assertEqual(manifest.read_bytes(), before)

    def test_temporary_manifest_symlink_must_not_modify_external_file(
        self,
    ) -> None:
        """A predictable metadata temp file must not redirect writes."""

        first = self._file("one.py")
        second = self._file("two.py")
        self._prepare([first])
        protected = self._file("outside/marker.txt", "PROTECTED\n")
        (self.destination / "sources.json.tmp").symlink_to(protected)
        self._prepare([second])
        self.assertEqual(protected.read_text(encoding="utf-8"), "PROTECTED\n")

    def test_duplicate_stored_names_must_be_rejected(self) -> None:
        """Two originals cannot legitimately own the same copied filename."""

        first = self._file("one/code.py", "first = 1\n")
        second = self._file("two/code.py", "second = 2\n")
        self._prepare([first])
        valid = self._records()[0]
        self._write_records([
            valid,
            {**valid, "original": str(second)},
        ])
        with self.assertRaisesRegex(ValueError, "duplicate|conflict"):
            self._prepare([second])

    def test_duplicate_stored_originals_must_be_rejected(self) -> None:
        """One source cannot acquire two different destination names."""

        original = self._file("code.py")
        self._prepare([original])
        valid = self._records()[0]
        self._write_records([
            valid,
            {**valid, "name": "duplicate.py"},
        ])
        with self.assertRaisesRegex(ValueError, "Duplicate|conflict"):
            self._prepare([])

    def test_invalid_stored_file_inventories_are_rejected(self) -> None:
        """Persisted file names must be safe, unique relative paths."""

        original = self._file("code.py")
        self._prepare([original])
        valid = self._records()[0]
        invalid = (
            "code.py",
            None,
            [4],
            [""],
            ["."],
            ["C:/outside.py"],
            ["C:outside.py"],
            ["../outside.py"],
            ["directory/../../outside.py"],
            ["/outside.py"],
            ["directory//code.py"],
            ["./code.py"],
            ["folder\\code.py"],
            ["code.py", "code.py"],
            ["code.py\0"],
            ["other.py"],
        )
        for inventory in invalid:
            with self.subTest(inventory=inventory):
                self._write_records([
                    {**valid, "files": inventory}
                ])
                with self.assertRaisesRegex(ValueError, "inventory"):
                    self._prepare([])

    def test_legacy_record_without_inventory_is_rejected(self) -> None:
        """Incomplete ownership records never acquire inferred fields."""

        original = self._file("code.py")
        self._prepare([original])
        self._write_records([
            {"original": str(original), "name": "code.py"}
        ])
        before = self._tree_bytes()
        with self.assertRaises(ValueError):
            self._prepare([])
        self.assertEqual(self._tree_bytes(), before)

    def test_inventory_removes_locally_deleted_retained_files(
        self,
    ) -> None:
        """A missing prior snapshot is not reported as still present."""

        folder = self._folder("research")
        self._file("research/old.py")
        self._file("research/current.py")
        self._prepare([folder])
        (self.destination / "sources/research/old.py").unlink()
        self._prepare(
            [folder],
            selected_files={str(folder): ["current.py"]},
        )
        self.assertEqual(self._records()[0]["files"], ["current.py"])

    def test_inventory_excludes_old_symlink_substitutions(self) -> None:
        """Do not claim that a substituted symlink is an imported file."""

        folder = self._folder("research")
        self._file("research/old.py")
        self._file("research/current.py")
        self._prepare([folder])
        old = self.destination / "sources/research/old.py"
        old.unlink()
        old.symlink_to(self._file("outside/file.py"))
        self._prepare(
            [folder],
            selected_files={str(folder): ["current.py"]},
        )
        self.assertEqual(self._records()[0]["files"], ["current.py"])

    def test_inventory_excludes_nested_symlink_parent(self) -> None:
        """Do not traverse a substituted directory link for old files."""

        folder = self._folder("research")
        self._file("research/subdir/old.py")
        self._file("research/current.py")
        self._prepare([folder])
        nested = self.destination / "sources/research/subdir"
        outside = self._folder("outside")
        self._file("outside/old.py")
        (nested / "old.py").unlink()
        nested.rmdir()
        nested.symlink_to(outside, target_is_directory=True)
        self._prepare(
            [folder],
            selected_files={str(folder): ["current.py"]},
        )
        self.assertEqual(self._records()[0]["files"], ["current.py"])

    def test_cross_platform_drive_qualified_owner_is_rejected(
        self,
    ) -> None:
        """An ownership name cannot escape through a Windows drive."""

        original = self._file("code.py")
        self._prepare([original])
        self._write_records([
            {**self._records()[0], "name": "C:code.py"}
        ])
        with self.assertRaisesRegex(ValueError, "source name"):
            self._prepare([])

    def test_empty_original_provenance_is_rejected(self) -> None:
        """A blank original cannot legitimately own a snapshot."""

        original = self._file("code.py")
        self._prepare([original])
        self._write_records([
            {**self._records()[0], "original": " "}
        ])
        with self.assertRaisesRegex(ValueError, "source entry"):
            self._prepare([])

    def test_invalid_cross_platform_source_names_are_rejected(
        self,
    ) -> None:
        """Reject Windows separators regardless of the host platform."""

        original = self._file("code.py")
        self._prepare([original])
        self._write_records([
            {**self._records()[0], "name": "folder\\code.py"}
        ])
        with self.assertRaisesRegex(ValueError, "source name"):
            self._prepare([])

    def test_first_error_is_kept_if_the_records_fail_too(self) -> None:
        """Name what failed first; add that the records are not saved."""

        folder = self._folder("research")
        for name in ("a.py", "b.py"):
            self._file(f"research/{name}")
        self._prepare([self._file("first.py")])
        before = self._records()
        copy = workspace._copy_file

        def busy(source: Path, *args: object, **kwargs: object) -> bool:
            if source.name == "b.py":
                raise OSError("file is busy")
            return copy(source, *args, **kwargs)

        for name, broken in (
            ("copy", patch.object(workspace, "_copy_file", busy)),
            ("time of a copy", patch.object(
                workspace, "_copy_stamp", side_effect=OSError("file is busy"),
            )),
        ):
            with self.subTest(name), broken, patch.object(
                workspace, "_write_records",
                side_effect=OSError("disk is full"),
            ):
                with self.assertRaisesRegex(OSError, "file is busy") as error:
                    self._prepare([folder])
                self.assertTrue(any("disk is full" in note for note in
                                    error.exception.__notes__))
                self.assertEqual(self._records(), before)


if __name__ == "__main__":
    unittest.main()
