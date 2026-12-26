"""Test explicit imports and safe removal of managed source snapshots.

These tests exercise direct-file selection, project-owned source manifests
and their copy stamps, folder deletion, safety boundaries, and effective RAG
scan selection.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import workspace
from kilin.project import initialize_project, open_project
from kilin.repository import scan_repository
from kilin.workspace import (
    add_project_sources,
    include_explicit_imports,
    prepare_sources_workspace,
    remove_workspace_sources,
)


class TestWorkspaceSourceManagement(unittest.TestCase):
    """Exercise source management using disposable project paths."""

    def setUp(self) -> None:
        """Initialize an isolated source directory and workspace path."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.destination = self.root / "workspace"

    def _file(self, name: str, content: str = "sample\n") -> Path:
        """Create a temporary original source.

        Parameters
        ----------
        name: str
            Filename inside the fixture root.
        content: str, optional
            Contents of the original file. Defaults to sample text.

        Returns
        -------
        pathlib.Path
            New original source path.

        """

        source = self.root / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(content, encoding="utf-8")
        return source

    def _records(self) -> list[dict[str, object]]:
        """Return the saved managed-source provenance entries.

        Returns
        -------
        list[dict[str, object]]
            Persisted sources.json records.

        """

        return json.loads(
            (self.destination / "sources.json").read_text(encoding="utf-8")
        )["sources"]

    def test_explicit_suffix_and_protected_file_are_imported(self) -> None:
        """Explicit file imports do not change automatic scan policy."""

        png = self._file("image.xyz", "data")
        secret = self._file(".env.local", "KEY=sample\n")
        project = prepare_sources_workspace(
            [png, secret], "code", self.destination
        )
        self.assertNotIn(".xyz", project.profile.extensions)
        self.assertTrue((project.source / "image.xyz").is_file())
        self.assertTrue((project.source / ".env.local").is_file())
        scanned = scan_repository(
            project.source, extensions=project.profile.extensions
        )
        self.assertNotIn("image.xyz", scanned["selected_files"])
        self.assertNotIn(".env.local", scanned["selected_files"])
        expanded = include_explicit_imports(project, scanned)
        self.assertIn("image.xyz", expanded["selected_files"])
        self.assertIn(".env.local", expanded["selected_files"])
        for row in expanded["entries"]:
            with self.subTest(path=row["path"]):
                self.assertEqual(row["kind"], "file")
                self.assertNotIn("type_id", row)
        self.assertEqual(project.profile.type_id, "code")

    def test_remove_direct_file_updates_manifest_not_original(self) -> None:
        """Removing a source copy does not delete its external original."""

        original = self._file("note.md")
        project = prepare_sources_workspace(
            [original], "code", self.destination
        )
        removed = remove_workspace_sources(project, ["sources/note.md"])
        self.assertEqual(removed, ["sources/note.md"])
        self.assertFalse((project.source / "note.md").exists())
        self.assertTrue(original.is_file())
        self.assertEqual(self._records(), [])

    def test_import_stamps_each_copy_and_removal_drops_it(self) -> None:
        """Every tracked copy has a stamp; removed copies lose theirs."""

        source = self.root / "repository"
        (source / "sub").mkdir(parents=True)
        (source / "sub/a.py").write_text("a = 1\n", encoding="utf-8")
        (source / "sub/b.py").write_text("bb = 22\n", encoding="utf-8")
        project = prepare_sources_workspace(
            [source], "code", self.destination
        )
        stamps = self._records()[0]["stamps"]
        self.assertEqual(set(stamps), {"sub/a.py", "sub/b.py"})
        copy = project.source / "repository/sub/b.py"
        self.assertEqual(stamps["sub/b.py"], {
            "size": copy.stat().st_size,
            "mtime_ns": copy.stat().st_mtime_ns,
        })
        remove_workspace_sources(
            project, ["sources/repository/sub/a.py"]
        )
        self.assertEqual(set(self._records()[0]["stamps"]), {"sub/b.py"})

    def test_reimport_renews_only_replaced_stamps(self) -> None:
        """Replaced copies get new stamps; preserved copies keep theirs."""

        source = self.root / "repository"
        source.mkdir()
        changed = source / "changed.py"
        kept = source / "kept.py"
        changed.write_bytes(b"x = 1\n")
        kept.write_bytes(b"y = 1\n")
        for path in (changed, kept):
            os.utime(path, ns=(1_000_000_000, 1_000_000_000))
        prepare_sources_workspace([source], "code", self.destination)
        before = self._records()[0]["stamps"]

        changed.write_bytes(b"x = 22\n")
        os.utime(changed, ns=(2_000_000_000, 2_000_000_000))
        add_project_sources(
            self.destination, [source],
            selected_files={str(source): ["changed.py"]},
            replace_existing=True,
        )
        after = self._records()[0]["stamps"]
        self.assertEqual(
            after["changed.py"], {"size": 7, "mtime_ns": 2_000_000_000}
        )
        self.assertEqual(after["kept.py"], before["kept.py"])

    def test_manifest_without_stamps_is_rejected(self) -> None:
        """A required stamp mapping is never inferred on subsequent import."""

        original = self._file("note.md")
        prepare_sources_workspace([original], "code", self.destination)
        manifest = self.destination / "sources.json"
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        del payload["sources"][0]["stamps"]
        manifest.write_text(json.dumps(payload), encoding="utf-8")

        open_project(self.destination)
        before = manifest.read_bytes()
        snapshot = self.destination / "sources/note.md"
        copied = snapshot.read_bytes()
        for inputs in ([], [original]):
            with self.subTest(inputs=inputs):
                with self.assertRaisesRegex(ValueError, "stamps"):
                    add_project_sources(self.destination, inputs)
                self.assertEqual(manifest.read_bytes(), before)
                self.assertEqual(snapshot.read_bytes(), copied)
        self.assertNotIn("stamps", self._records()[0])

    def test_invalid_stamps_are_rejected(self) -> None:
        """Stamps must be non-negative integers for tracked files only."""

        original = self._file("note.md")
        prepare_sources_workspace([original], "code", self.destination)
        manifest = self.destination / "sources.json"
        valid = json.loads(manifest.read_text(encoding="utf-8"))
        for stamps in (
            [],
            {"other.md": {"size": 1, "mtime_ns": 1}},
            {"note.md": {"size": -1, "mtime_ns": 1}},
            {"note.md": {"size": 1}},
            {"note.md": {"size": 1.5, "mtime_ns": 1}},
            {"note.md": {"size": True, "mtime_ns": 1}},
        ):
            with self.subTest(stamps=stamps):
                payload = json.loads(json.dumps(valid))
                payload["sources"][0]["stamps"] = stamps
                manifest.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "stamps"):
                    add_project_sources(self.destination, [original])

    def test_nested_deletion_updates_directory_inventory(self) -> None:
        """Removing one imported file preserves other tracked files."""

        source = self.root / "repository"
        (source / "sub").mkdir(parents=True)
        (source / "sub/a.py").write_text("a = 1\n", encoding="utf-8")
        (source / "sub/b.py").write_text("b = 2\n", encoding="utf-8")
        project = prepare_sources_workspace(
            [source], "code", self.destination
        )
        remove_workspace_sources(
            project, ["sources/repository/sub/a.py"]
        )
        self.assertEqual(self._records()[0]["files"], ["sub/b.py"])
        self.assertTrue((source / "sub/a.py").is_file())
        remove_workspace_sources(project, ["sources/repository"])
        self.assertEqual(self._records(), [])

    def test_invalid_paths_rejected_before_mutation(self) -> None:
        """Traversal, the managed root, and external paths are rejected."""

        original = self._file("note.md")
        project = prepare_sources_workspace(
            [original], "code", self.destination
        )
        for path in (
            "sources", "../note.md", "sources/../profile.ini",
            "outputs/file.md", "sources\\note.md", "/sources/note.md",
        ):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    remove_workspace_sources(project, [path])
        self.assertTrue((project.source / "note.md").is_file())

    def test_symlink_target_is_rejected(self) -> None:
        """A source symlink never deletes the external target."""

        original = self._file("note.md")
        project = prepare_sources_workspace(
            [original], "code", self.destination
        )
        link = project.source / "linked.md"
        link.symlink_to(original)
        with self.assertRaisesRegex(ValueError, "symbolic"):
            remove_workspace_sources(project, ["sources/linked.md"])
        self.assertTrue(original.is_file())

    @unittest.skipIf(os.name == "nt", "POSIX-only filename fixture")
    def test_nonportable_name_rejects_entire_removal_batch(self) -> None:
        original = self._file("note.md")
        project = prepare_sources_workspace(
            [original], "code", self.destination
        )
        invalid = project.source / "nested" / "C:note.md"
        invalid.parent.mkdir()
        invalid.write_text("protected", encoding="utf-8")
        before = (project.root / "sources.json").read_bytes()
        with self.assertRaises(ValueError):
            remove_workspace_sources(
                project, ["sources/note.md", "sources/nested/C:note.md"]
            )
        self.assertTrue((project.source / "note.md").is_file())
        self.assertTrue(invalid.is_file())
        self.assertEqual((project.root / "sources.json").read_bytes(), before)
        self.assertTrue(original.is_file())

    def test_junction_parent_rejects_entire_removal_batch(self) -> None:
        original = self._file("note.md")
        project = prepare_sources_workspace(
            [original], "code", self.destination
        )
        linked = project.source / "linked"
        linked.mkdir()
        protected = linked / "protected.md"
        protected.write_text("protected", encoding="utf-8")
        with patch.object(Path, "is_junction", autospec=True,
                          side_effect=lambda path: path == linked):
            with self.assertRaisesRegex(ValueError, "link|junction"):
                remove_workspace_sources(
                    project, ["sources/note.md", "sources/linked/protected.md"]
                )
        self.assertTrue((project.source / "note.md").is_file())
        self.assertTrue(protected.is_file())
        self.assertTrue(original.is_file())

    def test_reserved_version_folder_alias_is_not_removable(self) -> None:
        original = self._file("note.md")
        project = prepare_sources_workspace(
            [original], "code", self.destination
        )
        reserved = project.source / ".KILIN_VERSIONS"
        reserved.mkdir()
        (reserved / "history.md").write_text("history", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "retained versions"):
            remove_workspace_sources(
                project, ["sources/note.md", "sources/.KILIN_VERSIONS"]
            )
        self.assertTrue((project.source / "note.md").is_file())
        self.assertTrue((reserved / "history.md").is_file())

    @unittest.skipUnless(os.name == "nt", "Windows junction fixture")
    def test_real_junction_cannot_redirect_source_deletion(self) -> None:
        original = self._file("note.md")
        outside = self._file("outside/protected.md", "protected")
        project = prepare_sources_workspace(
            [original], "code", self.destination
        )
        linked = project.source / "linked"
        subprocess.run(["cmd", "/c", "mklink", "/J", str(linked),
                        str(outside.parent)], check=True, capture_output=True)
        self.addCleanup(linked.rmdir)
        self.assertTrue(linked.is_junction())
        with self.assertRaisesRegex(ValueError, "junction"):
            remove_workspace_sources(
                project, ["sources/note.md", "sources/linked/protected.md"]
            )
        self.assertTrue((project.source / "note.md").is_file())
        self.assertEqual(outside.read_text(encoding="utf-8"), "protected")

    def test_external_source_projects_cannot_delete_original_files(
        self,
    ) -> None:
        """Deleting managed copies cannot target a root-as-source project."""

        external = self.root / "external"
        project = initialize_project(external, "code")
        profile = external / "profile.ini"
        profile.write_text(
            profile.read_text(encoding="utf-8").replace(
                "source = sources", "source = ."
            ),
            encoding="utf-8",
        )
        original = external / "analysis.py"
        original.write_text("number = 1\n", encoding="utf-8")
        before = profile.read_bytes()
        with self.assertRaisesRegex(ValueError, "project.source"):
            open_project(external)
        with self.assertRaisesRegex(ValueError, "project.source"):
            remove_workspace_sources(project, ["sources/analysis.py"])
        self.assertEqual(profile.read_bytes(), before)
        self.assertEqual(original.read_text(), "number = 1\n")

    def test_removed_explicit_file_is_no_longer_scanned(self) -> None:
        """RAG selection tracks only remaining direct import snapshots."""

        original = self._file("special.xyz")
        project = prepare_sources_workspace(
            [original], "code", self.destination
        )
        remove_workspace_sources(project, ["sources/special.xyz"])
        report = scan_repository(
            project.source, extensions=project.profile.extensions
        )
        self.assertNotIn(
            "special.xyz",
            include_explicit_imports(project, report)["selected_files"],
        )

    def test_malformed_scan_selection_is_rejected(self) -> None:
        """Only a list of path strings is a scan selection (issue 139)."""

        project = prepare_sources_workspace(
            [self._file("sample.py", "x = 1\n")], "code", self.destination
        )
        report = scan_repository(
            project.source, extensions=project.profile.extensions
        )
        self.assertEqual(
            include_explicit_imports(project, report)["selected_files"],
            ["sample.py"],
        )
        missing = {
            key: value for key, value in report.items()
            if key != "selected_files"
        }
        files = sorted(
            (path.relative_to(self.destination).as_posix(),
             path.read_bytes() if path.is_file() else b"")
            for path in self.destination.rglob("*")
        )
        for malformed in (
            missing,
            {**report, "selected_files": [None]},
            {**report, "selected_files": [123]},
            {**report, "selected_files": "sample.py"},
            {**report, "selected_files": {"sample.py": True}},
            {**report, "selected_files": ("sample.py",)},
        ):
            with self.subTest(selected=malformed.get("selected_files")):
                before = json.dumps(malformed, sort_keys=True)
                with self.assertRaisesRegex(ValueError, "selection"):
                    include_explicit_imports(project, malformed)
                self.assertEqual(
                    json.dumps(malformed, sort_keys=True), before
                )
        self.assertEqual(
            sorted(
                (path.relative_to(self.destination).as_posix(),
                 path.read_bytes() if path.is_file() else b"")
                for path in self.destination.rglob("*")
            ),
            files,
        )

    def test_invalid_selections_remove_nothing(self) -> None:
        """Check the whole selection before the first file is deleted."""

        self._file("papers/a.md")
        self._file("papers/b.md")
        project = prepare_sources_workspace(
            [self.root / "papers"], "literature", self.destination
        )
        for paths, message in (
            ([], "Choose source files or folders"),
            ("sources/papers/a.md", "Choose source files or folders"),
            ([None], "workspace-relative"),
            ([""], "workspace-relative"),
            (["sources/papers/c.md"], "not found"),
            (["sources/papers/a.md"] * 2, "Duplicate"),
            (["sources/papers", "sources/papers/a.md"], "its child"),
            (["sources/papers/a.md", "sources/papers"], "its child"),
        ):
            with self.subTest(paths=paths):
                with self.assertRaisesRegex(ValueError, message):
                    remove_workspace_sources(project, paths)
        with self.assertRaisesRegex(TypeError, "QAProject"):
            remove_workspace_sources(project.root, ["sources/papers"])
        with self.assertRaisesRegex(ValueError, "reopen"):
            remove_workspace_sources(
                replace(project, source=self.root / "papers"),
                ["sources/papers"],
            )
        self.assertEqual(self._records()[0]["files"], ["a.md", "b.md"])
        self.assertTrue((project.source / "papers/b.md").is_file())

    def test_first_error_is_kept_if_the_records_fail_too(self) -> None:
        """Name the failed deletion, and add that the records are old."""

        originals = [self._file("a.md"), self._file("b.md")]
        project = prepare_sources_workspace(
            originals, "literature", self.destination
        )
        delete = Path.unlink

        def busy(path: Path, *args: object, **kwargs: object) -> None:
            if path == project.source / "b.md":
                raise OSError("file is busy")
            delete(path, *args, **kwargs)

        with (
            patch.object(Path, "unlink", busy),
            patch.object(workspace, "_write_records",
                         side_effect=OSError("disk is full")),
            self.assertRaisesRegex(OSError, "file is busy") as caught,
        ):
            remove_workspace_sources(
                project, ["sources/a.md", "sources/b.md"]
            )
        self.assertTrue(any("disk is full" in note
                            for note in caught.exception.__notes__))
        self.assertFalse((project.source / "a.md").exists())
        self.assertTrue((project.source / "b.md").is_file())
        # The next successful removal corrects the records.
        remove_workspace_sources(project, ["sources/b.md"])
        self.assertEqual(self._records(), [])


if __name__ == "__main__":
    unittest.main()
