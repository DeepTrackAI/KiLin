"""Test imported files as copies that belong to the project.

Importing again keeps the copies unless a caller asks for replacement.
Both cases are tested, for whole folders, single files, and equal names.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import os
import unittest
from unittest.mock import MagicMock, patch

from kilin import workspace

from tests.kilin._workspace_support import WorkspaceFixture


class TestSnapshotBehavior(WorkspaceFixture):
    """Characterize imported files as project-owned local snapshots.

    """

    def test_original_changes_do_not_affect_snapshot_without_import(
        self,
    ) -> None:
        """External modifications have no implicit workspace effect."""

        original = self._file("code.py", "old = 1\n")
        project = self._prepare([original])
        original.write_text("new = 2\n", encoding="utf-8")
        self.assertEqual(
            (project.source / "code.py").read_text(encoding="utf-8"),
            "old = 1\n",
        )
        self._prepare([])
        self.assertEqual(
            (project.source / "code.py").read_text(encoding="utf-8"),
            "old = 1\n",
        )

    def test_deleted_original_does_not_delete_snapshot(self) -> None:
        """Losing the original does not remove its imported contents."""

        original = self._file("code.py")
        project = self._prepare([original])
        original.unlink()
        self._prepare([])
        self.assertTrue((project.source / "code.py").is_file())
        self.assertEqual(self._records()[0]["original"], str(original))

    def test_existing_snapshot_can_be_edited_independently(self) -> None:
        """Editing a workspace copy never writes to the external source."""

        original = self._file("code.py", "original = True\n")
        project = self._prepare([original])
        (project.source / "code.py").write_text(
            "local = True\n", encoding="utf-8"
        )
        self.assertEqual(
            original.read_text(encoding="utf-8"), "original = True\n"
        )
        self.assertEqual(
            (project.source / "code.py").read_text(encoding="utf-8"),
            "local = True\n",
        )

    def test_reimport_preserves_existing_snapshot_by_default(self) -> None:
        """An updated original does not implicitly replace its snapshot."""

        original = self._file("code.py", "old = 1\n")
        project = self._prepare([original])
        original.write_text("new = 2\n", encoding="utf-8")
        self._prepare([original])
        self.assertEqual(
            (project.source / "code.py").read_text(encoding="utf-8"),
            "old = 1\n",
        )
        self.assertEqual(self._records()[0]["files"], ["code.py"])

    def test_reimport_does_not_remove_deselected_directory_files(
        self,
    ) -> None:
        """Removing a selection retains previously imported files."""

        folder = self._folder("research")
        self._file("research/a.py")
        self._file("research/b.py")
        self._prepare([folder])
        (folder / "a.py").unlink()
        self._prepare([folder])
        self.assertTrue(
            (self.destination / "sources/research/a.py").is_file()
        )
        self.assertTrue(
            (self.destination / "sources/research/b.py").is_file()
        )

    def test_new_source_is_added_without_removing_existing_snapshot(
        self,
    ) -> None:
        """Independent imports add entries rather than replacing sources."""

        first = self._file("one.py", "first = 1\n")
        second = self._file("two.py", "second = 2\n")
        self._prepare([first])
        self._prepare([second])
        self.assertTrue((self.destination / "sources/one.py").is_file())
        self.assertTrue((self.destination / "sources/two.py").is_file())
        self.assertEqual(len(self._records()), 2)

    def test_folder_and_file_share_one_workspace(self) -> None:
        """Mix directory and single-file imports with name collisions."""

        first = self._folder("one/methods")
        second = self._folder("two/methods")
        self._file("one/methods/scan.py", "def scan(): pass\n")
        self._file("two/methods/scan.m", "function scan\nend\n")
        note = self._file("notes.md", "# Notes\n")
        project = self._prepare([first, second, note])
        self.assertTrue((project.source / "methods/scan.py").is_file())
        self.assertTrue((project.source / "notes.md").is_file())
        matches = list((project.source).glob("methods-*/scan.m"))
        self.assertEqual(len(matches), 1)
        self.assertEqual(len(list(project.source.iterdir())), 3)
        self.assertEqual(note.read_text(encoding="utf-8"), "# Notes\n")
        self.assertEqual(len(self._records()), 3)
        self._prepare([])
        self.assertEqual(len(self._records()), 3)

    def test_identical_file_basenames_have_distinct_sources(self) -> None:
        """Different originals are not conflated by a shared filename."""

        first = self._file("one/model.py", "origin = 1\n")
        second = self._file("two/model.py", "origin = 2\n")
        project = self._prepare([first, second])
        digest = sha256(str(second).encode()).hexdigest()[:8]
        renamed = f"model-{digest}.py"
        self.assertEqual(
            (project.source / "model.py").read_text(encoding="utf-8"),
            "origin = 1\n",
        )
        self.assertEqual(
            (project.source / renamed).read_text(encoding="utf-8"),
            "origin = 2\n",
        )
        self.assertEqual(
            [record["name"] for record in self._records()],
            ["model.py", renamed],
        )

    def test_collision_named_file_records_original_filename(self) -> None:
        """Renamed single-file snapshots retain their original provenance."""

        first = self._file("one/code.py")
        second = self._file("two/code.py", "second = 2\n")
        self._prepare([first, second])
        records = self._records()
        self.assertNotEqual(records[0]["name"], records[1]["name"])
        self.assertEqual(records[0]["files"], ["code.py"])
        self.assertEqual(records[1]["files"], ["code.py"])

    def test_reimport_reuses_persisted_collision_name(self) -> None:
        """An existing original retains its name after other imports."""

        first = self._file("one/model.py")
        second = self._file("two/model.py", "two = 2\n")
        self._prepare([first, second])
        existing = self._records()[1]["name"]
        second.write_text("updated = 3\n", encoding="utf-8")
        self._prepare([second], replace_existing=True)
        self.assertEqual(self._records()[1]["name"], existing)
        self.assertEqual(
            (self.destination / "sources" / str(existing)).read_text(
                encoding="utf-8"
            ),
            "updated = 3\n",
        )

    def test_duplicate_inputs_in_one_call_are_imported_once(self) -> None:
        """Repeated canonical source paths produce one record and copy."""

        source = self._file("code.py")
        project = self._prepare([source, source, Path(str(source))])
        self.assertEqual(len(self._records()), 1)
        self.assertEqual(len(list(project.source.iterdir())), 1)

    def test_tuple_of_sources_is_supported(self) -> None:
        """The documented list and tuple input forms are accepted."""

        source = self._file("code.py")
        self._prepare((source,))
        self.assertEqual(len(self._records()), 1)

    def test_imports_are_cumulative_across_multiple_sessions(self) -> None:
        """Reopening preserves existing records and adds new originals."""

        first = self._file("first.py")
        second = self._file("second.py")
        self._prepare([first])
        original = self._records()[0]
        self._prepare([])
        self._prepare([second])
        records = self._records()
        self.assertEqual(records[0], original)
        self.assertEqual(records[1]["original"], str(second))

    def test_reimport_cannot_silently_overwrite_local_changes(self) -> None:
        """A local edit is authoritative until explicitly replaced."""

        original = self._file("code.py", "original = 1\n")
        project = self._prepare([original])
        snapshot = project.source / "code.py"
        snapshot.write_text("local = 10\n", encoding="utf-8")
        original.write_text("original = 2\n", encoding="utf-8")
        self._prepare([original])
        self.assertEqual(snapshot.read_text(encoding="utf-8"), "local = 10\n")

    def test_explicit_replacement_overwrites_locally_edited_file(
        self,
    ) -> None:
        """A caller can deliberately replace a snapshot from the original."""

        original = self._file("code.py", "external = 1\n")
        project = self._prepare([original])
        snapshot = project.source / "code.py"
        snapshot.write_text("local = 10\n", encoding="utf-8")
        original.write_text("external = 2\n", encoding="utf-8")
        self._prepare([original], replace_existing=True)
        self.assertEqual(
            snapshot.read_text(encoding="utf-8"), "external = 2\n"
        )
        self.assertEqual(self._records()[0]["files"], ["code.py"])
        self.assertEqual(
            original.read_text(encoding="utf-8"), "external = 2\n"
        )

    def test_reimport_preserves_existing_file_modification_time(
        self,
    ) -> None:
        """Skipping an existing copy does not update its metadata."""

        original = self._file("code.py", "original = 1\n")
        project = self._prepare([original])
        snapshot = project.source / "code.py"
        snapshot.write_text("local = 2\n", encoding="utf-8")
        os.utime(snapshot, ns=(1_000_000_000, 2_000_000_000))
        original.write_text("original = 3\n", encoding="utf-8")
        self._prepare([original])
        self.assertEqual(snapshot.read_text(encoding="utf-8"), "local = 2\n")
        self.assertEqual(snapshot.stat().st_mtime_ns, 2_000_000_000)

    def test_reimport_repairs_missing_snapshot_without_replacing_other(
        self,
    ) -> None:
        """Previously deleted copies are restored without touching others."""

        folder = self._folder("research")
        first = self._file("research/first.py", "first = 1\n")
        second = self._file("research/second.py", "second = 1\n")
        project = self._prepare([folder])
        snapshot = project.source / "research"
        (snapshot / "first.py").unlink()
        (snapshot / "second.py").write_text(
            "second_local = 2\n", encoding="utf-8"
        )
        first.write_text("first = 3\n", encoding="utf-8")
        second.write_text("second = 3\n", encoding="utf-8")
        self._prepare([folder])
        self.assertEqual(
            (snapshot / "first.py").read_text(encoding="utf-8"), "first = 3\n"
        )
        self.assertEqual(
            (snapshot / "second.py").read_text(encoding="utf-8"),
            "second_local = 2\n",
        )
        self.assertEqual(
            sorted(self._records()[0]["files"]),
            ["first.py", "second.py"],
        )

    def test_new_files_from_existing_directory_are_added_by_default(
        self,
    ) -> None:
        """Re-import is additive when a folder gains a new source file."""

        folder = self._folder("research")
        existing = self._file("research/existing.py", "value = 1\n")
        project = self._prepare([folder])
        snapshot = project.source / "research"
        existing.write_text("value = 2\n", encoding="utf-8")
        self._file("research/new.py", "new = 3\n")
        self._prepare([folder])
        self.assertEqual(
            (snapshot / "existing.py").read_text(encoding="utf-8"),
            "value = 1\n",
        )
        self.assertEqual(
            (snapshot / "new.py").read_text(encoding="utf-8"), "new = 3\n"
        )
        self.assertEqual(
            self._records()[0]["files"], ["existing.py", "new.py"]
        )

    def test_explicit_replacement_only_changes_selected_directory_files(
        self,
    ) -> None:
        """Replacement respects an explicit subset of eligible files."""

        folder = self._folder("research")
        first = self._file("research/first.py", "first = 1\n")
        second = self._file("research/second.py", "second = 1\n")
        project = self._prepare([folder])
        first.write_text("first = 2\n", encoding="utf-8")
        second.write_text("second = 2\n", encoding="utf-8")
        self._prepare(
            [folder],
            selected_files={str(folder): ["first.py"]},
            replace_existing=True,
        )
        snapshot = project.source / "research"
        self.assertEqual(
            (snapshot / "first.py").read_text(encoding="utf-8"), "first = 2\n"
        )
        self.assertEqual(
            (snapshot / "second.py").read_text(encoding="utf-8"),
            "second = 1\n",
        )
        self.assertEqual(
            self._records()[0]["files"], ["first.py", "second.py"]
        )

    def test_reimport_preserves_nested_local_changes(self) -> None:
        """Nested directory snapshots follow the same default policy."""

        folder = self._folder("research")
        original = self._file("research/module/code.py", "value = 1\n")
        project = self._prepare([folder])
        snapshot = project.source / "research/module/code.py"
        snapshot.write_text("local = True\n", encoding="utf-8")
        original.write_text("value = 2\n", encoding="utf-8")
        self._prepare([folder])
        self.assertEqual(
            snapshot.read_text(encoding="utf-8"), "local = True\n"
        )

    def test_invalid_replacement_flag_rejected_without_changes(self) -> None:
        """Only explicit Boolean replacement decisions are accepted."""

        original = self._file("code.py")
        created = self._prepare([original])
        before = (created.root / "profile.ini").read_bytes()
        for value in (1, 0, "true", None, [], 2.5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "replace_existing"):
                    self._prepare([original], replace_existing=value)
        self.assertEqual((created.root / "profile.ini").read_bytes(), before)
        self.assertEqual(
            (created.source / "code.py").read_bytes(), original.read_bytes()
        )

    def test_untracked_file_inside_imported_directory_is_preserved(
        self,
    ) -> None:
        """Do not overwrite or falsely claim a preexisting local file."""

        folder = self._folder("research")
        self._file("research/first.py")
        project = self._prepare([folder])
        local = project.source / "research/new.py"
        local.write_text("local = True\n", encoding="utf-8")
        self._file("research/new.py", "external = True\n")
        self._prepare([folder])
        self.assertEqual(local.read_text(encoding="utf-8"), "local = True\n")
        self.assertEqual(self._records()[0]["files"], ["first.py"])
        self._prepare([folder], replace_existing=True)
        self.assertEqual(
            local.read_text(encoding="utf-8"), "external = True\n"
        )
        self.assertEqual(self._records()[0]["files"], ["first.py", "new.py"])

    def test_preserved_file_does_not_invoke_copy(self) -> None:
        """Avoid temporary writes for unchanged snapshot ownership."""

        original = self._file("code.py")
        self._prepare([original])
        with patch.object(
            workspace.shutil, "copyfileobj", side_effect=OSError("copied")
        ):
            self._prepare([original])
        self.assertEqual(self._records()[0]["files"], ["code.py"])

    def test_existing_snapshot_directory_cannot_be_treated_as_file(
        self,
    ) -> None:
        """Reject inconsistent file-vs-directory substitutions."""

        original = self._file("code.py")
        project = self._prepare([original])
        snapshot = project.source / "code.py"
        snapshot.unlink()
        snapshot.mkdir()
        for replacement in (False, True):
            with self.subTest(replacement=replacement):
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    self._prepare(
                        [original], replace_existing=replacement
                    )
        self.assertTrue(snapshot.is_dir())

    def test_trace_distinguishes_preserved_from_copied_files(self) -> None:
        """Trace records copied and retained filenames separately."""

        folder = self._folder("research")
        self._file("research/old.py")
        self._prepare([folder])
        self._file("research/new.py")
        trace = MagicMock()
        self._prepare([folder], trace=trace)
        start_data = trace.emit.call_args_list[0].kwargs["data"]
        copy_data = trace.emit.call_args_list[1].kwargs["data"]
        self.assertFalse(start_data["replace_existing"])
        self.assertEqual(copy_data["copied_files"], ["new.py"])
        self.assertEqual(copy_data["preserved_files"], ["old.py"])
        trace.reset_mock()
        self._prepare([folder], trace=trace, replace_existing=True)
        start_data = trace.emit.call_args_list[0].kwargs["data"]
        copy_data = trace.emit.call_args_list[1].kwargs["data"]
        self.assertTrue(start_data["replace_existing"])
        self.assertEqual(
            copy_data["copied_files"], ["new.py", "old.py"]
        )
        self.assertEqual(copy_data["preserved_files"], [])

    def test_reselection_manifest_lists_all_retained_snapshots(self) -> None:
        """Provenance must not forget earlier snapshots still on disk."""

        folder = self._folder("research")
        self._file("research/a.py")
        self._file("research/b.py")
        self._prepare(
            [folder], selected_files={str(folder): ["a.py"]}
        )
        self._prepare(
            [folder], selected_files={str(folder): ["b.py"]}
        )
        self.assertTrue(
            (self.destination / "sources/research/a.py").exists()
        )
        self.assertEqual(
            sorted(self._records()[0]["files"]), ["a.py", "b.py"]
        )

    def test_unmatched_selection_mapping_must_not_import_all_files(
        self,
    ) -> None:
        """A mistyped selection key must not silently broaden an import."""

        folder = self._folder("research")
        self._file("research/selected.py")
        self._file("research/private.py")
        wrong_key = str(folder) + "-mistyped"
        with self.assertRaisesRegex(ValueError, "selection"):
            self._prepare(
                [folder],
                selected_files={wrong_key: ["selected.py"]},
            )

    def test_partial_selection_mapping_does_not_copy_anything(
        self,
    ) -> None:
        """An omitted key must not widen that source's selection."""

        first = self._folder("first")
        second = self._folder("second")
        self._file("first/keep.py")
        self._file("second/private.py")
        with self.assertRaisesRegex(ValueError, "selection"):
            self._prepare(
                [first, second],
                selected_files={str(first): ["keep.py"]},
            )
        self.assertFalse(self.destination.exists())

    def test_selection_paths_can_be_normalized(self) -> None:
        """A relative-looking source key resolves to the chosen source."""

        folder = self._folder("research")
        self._file("research/keep.py")
        self._file("research/private.py")
        alias = str(folder / ".." / "research")
        self._prepare(
            [folder],
            selected_files={alias: ["keep.py"]},
        )
        self.assertTrue(
            (self.destination / "sources/research/keep.py").is_file()
        )
        self.assertFalse(
            (self.destination / "sources/research/private.py").exists()
        )

    def test_duplicate_normalized_selection_keys_are_rejected(self) -> None:
        """Equivalent selection paths must not silently override a subset."""

        folder = self._folder("research")
        self._file("research/keep.py")
        with self.assertRaisesRegex(ValueError, "Duplicate source selection"):
            self._prepare(
                [folder],
                selected_files={
                    str(folder): ["keep.py"],
                    str(folder / ".." / "research"): ["keep.py"],
                },
            )
        self.assertFalse(self.destination.exists())

    def test_invalid_selection_mapping_values_are_rejected(self) -> None:
        """File selections must be sequences, not raw strings or scalars."""

        folder = self._folder("research")
        self._file("research/keep.py")
        candidates = (
            {str(folder): "keep.py"},
            {str(folder): None},
            {str(folder): [42]},
            {str(folder): ("keep.py", None)},
        )
        for selections in candidates:
            with self.subTest(selections=selections):
                with self.assertRaisesRegex(ValueError, "file selection"):
                    self._prepare([folder], selected_files=selections)
                self.assertFalse(self.destination.exists())

    def test_selection_argument_must_be_a_mapping(self) -> None:
        """A malformed mapping must produce a descriptive error."""

        folder = self._folder("research")
        self._file("research/keep.py")
        with self.assertRaisesRegex(ValueError, "selection"):
            self._prepare([folder], selected_files=["keep.py"])
        self.assertFalse(self.destination.exists())

    def test_empty_or_nonpath_selection_keys_are_rejected(self) -> None:
        """Malformed keys cannot describe a selected original."""

        folder = self._folder("research")
        self._file("research/keep.py")
        for key in ("", None, 5):
            with self.subTest(key=key):
                with self.assertRaisesRegex(
                    ValueError, "source selection"
                ):
                    self._prepare(
                        [folder], selected_files={key: ["keep.py"]}
                    )
                self.assertFalse(self.destination.exists())

    def test_extra_selection_key_is_rejected(self) -> None:
        """An extraneous path must not be ignored during source import."""

        folder = self._folder("research")
        self._file("research/keep.py")
        unexpected = self._folder("unrequested")
        with self.assertRaisesRegex(ValueError, "selection"):
            self._prepare(
                [folder],
                selected_files={
                    str(folder): ["keep.py"],
                    str(unexpected): ["something.py"],
                },
            )
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
