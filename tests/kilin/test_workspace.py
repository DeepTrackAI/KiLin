"""Test creating workspaces and importing sources into them.

Exercise the public workspace API using isolated local directories and real
project profiles, without loading models or accessing a user's files. Cover
new and existing destinations, wrong inputs, links, and failed copies.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import os
import unittest
from unittest.mock import patch

from kilin import workspace
from kilin.project import open_project
from kilin.trace_logging import TraceConfig

from tests.kilin._workspace_support import WorkspaceFixture


class TestWorkspaceInitialization(WorkspaceFixture):
    """Check project creation, managed ownership, and safe reopening.

    """

    def test_new_workspace_has_profile_and_managed_directories(self) -> None:
        """Create the expected project structure and provenance record."""

        original = self._file("inputs/code.py")
        project = self._prepare([original])
        self.assertEqual(project.root, self.destination.resolve())
        self.assertEqual(project.source, self.destination / "sources")
        self.assertEqual(project.profile.type_id, "code")
        self.assertEqual(project.profile.source, "sources")
        self.assertTrue(project.indexes.is_dir())
        self.assertTrue(project.logs.is_dir())
        self.assertTrue((self.destination / "profile.ini").is_file())
        self.assertEqual(
            (project.source / "code.py").read_bytes(),
            original.read_bytes(),
        )
        # The copy keeps the original's modification time.
        status = original.stat()
        self.assertEqual(
            self._records(),
            [{
                "original": str(original.resolve()),
                "name": "code.py",
                "kind": "file",
                "files": ["code.py"],
                "stamps": {"code.py": {
                    "size": status.st_size, "mtime_ns": status.st_mtime_ns,
                }},
            }],
        )

    def test_empty_list_reopens_existing_workspace_without_changes(
        self,
    ) -> None:
        """An empty import leaves an existing workspace unchanged."""

        original = self._file("file.py")
        project = self._prepare([original])
        copy = project.source / "file.py"
        copy.write_text("local = True\n", encoding="utf-8")
        original.write_text("external = True\n", encoding="utf-8")
        before = (self.destination / "sources.json").read_bytes()
        reopened = self._prepare([])
        self.assertEqual(reopened, open_project(self.destination))
        self.assertEqual(copy.read_text(encoding="utf-8"), "local = True\n")
        self.assertEqual(
            (self.destination / "sources.json").read_bytes(), before
        )

    def test_initial_empty_list_creates_a_managed_project(self) -> None:
        """Create real workspace resources without importing dummy data."""

        project = self._prepare([])
        self.assertEqual(project.source, self.destination / "sources")
        self.assertTrue(project.source.is_dir())
        self.assertEqual(list(project.source.iterdir()), [])
        self.assertEqual(list(project.indexes.iterdir()), [])
        self.assertTrue((project.root / "profile.ini").is_file())
        self.assertFalse((project.root / "sources.json").exists())
        self.assertEqual(self._prepare([]), project)
        original = self._file("later.py")
        updated = self._prepare([original])
        self.assertEqual(updated.root, project.root)
        self.assertEqual(
            (updated.source / "later.py").read_bytes(), original.read_bytes()
        )
        self.assertEqual(len(self._records()), 1)

    def test_empty_existing_directory_can_be_adopted(self) -> None:
        """An empty user-chosen folder may become a KíLín workspace."""

        self.destination.mkdir()
        original = self._file("code.py")
        project = self._prepare([original])
        self.assertEqual(project.root, self.destination)

    def test_trace_only_workspace_is_accepted(self) -> None:
        """A trace-only directory is protected as partial initialization."""

        (self.destination / "logs/traces").mkdir(parents=True)
        original = self._file("code.py")
        with self.assertRaisesRegex(ValueError, "empty workspace"):
            self._prepare([original])
        self.assertFalse((self.destination / "profile.ini").exists())
        self.assertTrue((self.destination / "logs/traces").is_dir())

    def test_trace_only_workspaces_reject_extra_content(self) -> None:
        """Do not adopt directories resembling but not matching trace setup."""

        cases = (
            ("logs/traces", "other.txt"),
            ("logs", "logs/extra.txt"),
            ("logs/traces", "logs/extra.txt"),
        )
        for index, (initial, extra) in enumerate(cases):
            with self.subTest(initial=initial, extra=extra):
                destination = self.root / f"case-{index}"
                (destination / initial).mkdir(parents=True)
                extra_path = destination / extra
                extra_path.parent.mkdir(parents=True, exist_ok=True)
                extra_path.write_text("keep", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "empty workspace"):
                    self._prepare(
                        [self._file("code.py")],
                        destination=destination,
                    )
                self.assertEqual(
                    extra_path.read_text(encoding="utf-8"), "keep"
                )

    def test_trace_preparation_rejects_symlinked_logs(self) -> None:
        """Do not adopt a workspace whose trace location redirects outside."""

        self.destination.mkdir()
        log_target = self._folder("external-logs")
        (self.destination / "logs").symlink_to(
            log_target, target_is_directory=True
        )
        with self.assertRaisesRegex(ValueError, "empty workspace"):
            self._prepare([self._file("code.py")])

    def test_trace_preparation_rejects_symlinked_traces(self) -> None:
        """A permitted trace setup must contain actual directories."""

        logs = self.destination / "logs"
        logs.mkdir(parents=True)
        (logs / "traces").symlink_to(
            self._folder("external-traces"), target_is_directory=True
        )
        with self.assertRaisesRegex(ValueError, "empty workspace"):
            self._prepare([self._file("code.py")])

    def test_existing_unmanaged_folder_is_not_overwritten(self) -> None:
        """Protect unrelated user content in a nonempty destination."""

        self.destination.mkdir()
        marker = self.destination / "keep.txt"
        marker.write_text("mine", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "empty workspace"):
            self._prepare([self._file("code.py")])
        self.assertEqual(marker.read_text(encoding="utf-8"), "mine")
        self.assertFalse((self.destination / "profile.ini").exists())

    def test_existing_workspace_path_must_be_directory(self) -> None:
        """Reject selecting a regular file as the project root."""

        self.destination.write_text("not a folder", encoding="utf-8")
        with self.assertRaises(NotADirectoryError):
            self._prepare([self._file("code.py")])

    def test_workspace_directory_must_not_be_home_or_drive_root(
        self,
    ) -> None:
        """Reject locations whose ownership cannot safely be assumed."""

        original = self._file("code.py")
        for directory in (Path.home(), Path(self.root.anchor)):
            with self.subTest(directory=directory):
                with self.assertRaisesRegex(ValueError, "home or drive"):
                    self._prepare([original], destination=directory)

    def test_blank_workspace_directory_is_rejected(self) -> None:
        """A blank destination is not interpreted as the current directory."""

        for sources in ([self._file("code.py")], []):
            for destination in ("", " "):
                with self.subTest(sources=sources, destination=destination):
                    with self.assertRaisesRegex(
                        ValueError, "workspace folder"
                    ):
                        workspace.prepare_sources_workspace(
                            sources, "code", destination
                        )

    def test_unknown_project_type_id_is_rejected(self) -> None:
        """Unknown project types cannot initialize a workspace."""

        with self.assertRaisesRegex(ValueError, "type_id: Unknown project"):
            self._prepare([self._file("code.py")], type_id="unknown")
        self.assertFalse(self.destination.exists())

    def test_existing_profile_must_retain_sources_ownership(self) -> None:
        """Do not import into a profile pointing at a different folder."""

        self._prepare([self._file("code.py")])
        profile = self.destination / "profile.ini"
        text = profile.read_text(encoding="utf-8")
        profile.write_text(
            text.replace("source = sources", "source = ."),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "project.source"):
            self._prepare([])

    def test_existing_project_type_id_conflict_is_rejected(self) -> None:
        """Creation cannot reinterpret or reuse an existing profile."""

        self._prepare([self._file("code.py")])
        path = self.destination / "profile.ini"
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "project already exists"):
            workspace.prepare_sources_workspace(
                [], "literature", self.destination
            )
        self.assertEqual(path.read_bytes(), before)

    def test_existing_profile_errors_are_not_suppressed(self) -> None:
        """A malformed existing profile is not silently regenerated."""

        self._prepare([self._file("code.py")])
        path = self.destination / "profile.ini"
        path.write_text("[project]\ntype_id = code\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing profile setting"):
            self._prepare([])

    def test_the_destination_is_named_once_and_completely(self) -> None:
        """Refuse a missing, blank or double choice of the place."""

        source = self._file("notes.py")
        for call, message in (
            (lambda: workspace.default_workspace_path(source, self.root),
             "list or tuple"),
            (lambda: workspace.default_workspace_path([source], "  "),
             "parent folder"),
            (lambda: workspace.prepare_sources_workspace([source], "code"),
             "workspace"),
            (lambda: workspace.prepare_sources_workspace(
                [source], "code", self.destination,
                workspace_root=self.root,
            ), "not both"),
            (lambda: self._prepare([source], trace=TraceConfig(
                enabled=True, output_path=self.root / "own.json",
            )), "its own trace path"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    call()
        self.assertEqual([path.name for path in self.root.iterdir()],
                         ["notes.py"])


class TestWorkspaceValidation(WorkspaceFixture):
    """Exercise input validation and profile changes.

    """

    def test_invalid_source_container_is_rejected(self) -> None:
        """A scalar path is not a list of input sources."""

        with self.assertRaisesRegex(ValueError, "source files"):
            workspace.prepare_sources_workspace(
                str(self._file("code.py")), "code", self.destination
            )

    def test_missing_source_is_not_imported(self) -> None:
        """A selected original must exist at import time."""

        with self.assertRaises(FileNotFoundError):
            self._prepare([self.root / "missing.py"])
        self.assertFalse(self.destination.exists())

    def test_non_file_non_directory_source_is_rejected(self) -> None:
        """Special filesystem nodes cannot be imported as regular files."""

        original = self._file("code.py")
        with patch.object(Path, "is_file", return_value=False), patch.object(
            Path, "is_dir", return_value=False
        ):
            with self.assertRaisesRegex(ValueError, "regular file"):
                self._prepare([original])

    def test_source_root_must_not_be_workspace_itself(self) -> None:
        """Reject adding the destination as one of its own sources."""

        self._prepare([self._file("code.py")])
        with self.assertRaisesRegex(ValueError, "own source"):
            self._prepare([self.destination])

    def test_project_managed_directories_are_not_importable(self) -> None:
        """Exclude sources, indexes, and logs as new source origins."""

        self._prepare([self._file("code.py")])
        for folder in ("sources", "indexes", "logs"):
            with self.subTest(folder=folder):
                path = self.destination / folder
                with self.assertRaisesRegex(ValueError, "own source"):
                    self._prepare([path])

    def test_workspace_outputs_can_be_imported_explicitly(self) -> None:
        """User-approved generated output files may become evidence."""

        self._prepare([self._file("code.py")])
        generated = self.destination / "outputs/result.py"
        self.assertTrue(generated.parent.is_dir())
        generated.write_text("result = 2\n", encoding="utf-8")
        project = self._prepare([generated])
        self.assertEqual(
            (project.source / "result.py").read_text(encoding="utf-8"),
            "result = 2\n",
        )

    def test_workspace_templates_can_be_imported_explicitly(self) -> None:
        """A template beneath the workspace can be an explicit source."""

        self._prepare([self._file("code.py")])
        template = self.destination / "templates/report.md"
        self.assertTrue(template.parent.is_dir())
        template.write_text("# Report\n", encoding="utf-8")
        project = self._prepare([template])
        self.assertTrue((project.source / "report.md").exists())

    def test_workspace_output_root_itself_is_not_allowed(self) -> None:
        """Only descendants of outputs/templates, not root folders, count."""

        self._prepare([self._file("code.py")])
        outputs = self.destination / "outputs"
        self.assertTrue(outputs.is_dir())
        with self.assertRaisesRegex(ValueError, "own source"):
            self._prepare([outputs])

    def test_workspace_source_subdirectory_is_not_allowed(self) -> None:
        """The copied tree cannot recursively import itself."""

        project = self._prepare([self._file("code.py")])
        with self.assertRaisesRegex(ValueError, "own source"):
            self._prepare([project.source / "code.py"])

    def test_invalid_settings_do_not_replace_existing_profile(self) -> None:
        """Validate a proposed profile change before writing it."""

        original = self._file("code.py")
        self._prepare([original])
        before = (self.destination / "profile.ini").read_bytes()
        with self.assertRaisesRegex(ValueError, "overlap_tokens"):
            self._prepare(
                [], settings={"target_tokens": 5, "overlap_tokens": 5}
            )
        self.assertEqual(
            (self.destination / "profile.ini").read_bytes(), before
        )

    def test_unknown_settings_do_not_change_profile(self) -> None:
        """Unknown advanced keys fail through project configuration."""

        self._prepare([self._file("code.py")])
        before = (self.destination / "profile.ini").read_bytes()
        with self.assertRaisesRegex(ValueError, "Unknown project setting"):
            self._prepare([], settings={"unknown_setting": True})
        self.assertEqual(
            (self.destination / "profile.ini").read_bytes(), before
        )

    def test_settings_can_be_applied_when_reopening(self) -> None:
        """An empty import can update project profile options."""

        self._prepare([self._file("code.py")])
        project = self._prepare(
            [], settings={"target_tokens": 125, "max_tokens": 155}
        )
        self.assertEqual(project.profile.target_tokens, 125)
        self.assertEqual(project.profile.max_tokens, 155)

    def test_existing_unsupported_source_root_symlink_is_rejected(
        self,
    ) -> None:
        """Sources may not redirect through a symbolic link."""

        self._prepare([self._file("code.py")])
        source_root = self.destination / "sources"
        original = self.root / "moved-sources"
        source_root.rename(original)
        source_root.symlink_to(original, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "must not be a link"):
            self._prepare([])

    def test_top_level_source_symlink_is_rejected(self) -> None:
        """Reject a user-supplied symlink rather than following it."""

        original = self._file("code.py")
        alias = self.root / "alias.py"
        alias.symlink_to(original)
        with self.assertRaisesRegex(ValueError, "Do not add a link"):
            self._prepare([alias])
        self.assertFalse(self.destination.exists())

    def test_folder_symlinks_are_not_followed(self) -> None:
        """The repository scanner must skip symlinked descendants."""

        source = self._folder("research")
        external = self._file("external/code.py")
        self._file("research/visible.py")
        (source / "alias.py").symlink_to(external)
        project = self._prepare([source])
        self.assertTrue(
            (project.source / "research/visible.py").is_file()
        )
        self.assertFalse(
            (project.source / "research/alias.py").exists()
        )

    def test_existing_destination_symlink_is_rejected(self) -> None:
        """Do not replace a direct snapshot that has become a symlink."""

        original = self._file("code.py")
        project = self._prepare([original])
        target = self._file("outside/marker.txt", "protected")
        copy = project.source / "code.py"
        copy.unlink()
        copy.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "Do not copy through a link"):
            self._prepare([original])
        self.assertEqual(target.read_text(encoding="utf-8"), "protected")

    def test_existing_destination_parent_symlink_is_rejected(
        self,
    ) -> None:
        """Prevent directory copies through a symlinked snapshot folder."""

        folder = self._folder("research")
        self._file("research/code.py")
        project = self._prepare([folder])
        snapshot = project.source / "research"
        outside = self._folder("outside")
        (snapshot / "code.py").unlink()
        snapshot.rmdir()
        snapshot.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "must not be a link"):
            self._prepare([folder])
        self.assertFalse((outside / "code.py").exists())

    def test_source_copy_error_is_propagated(self) -> None:
        """Copy failures must be reported instead of recording success."""

        original = self._file("code.py")
        with patch.object(
            workspace.shutil, "copyfileobj", side_effect=OSError("disk full")
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                self._prepare([original])
        self.assertFalse((self.destination / "sources.json").exists())

    def test_a_failed_later_source_rolls_back_new_project(self) -> None:
        """An unfinished initial copy leaves no committed profile."""

        first = self._file("one.py")
        second = self._file("other.png", "selected explicitly")
        original_copy = workspace._copy_file

        def interrupted(source, *args, **kwargs):
            if source.name == "other.png":
                raise OSError("copy interrupted")
            return original_copy(source, *args, **kwargs)

        with patch.object(workspace, "_copy_file", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "copy interrupted"):
                self._prepare([first, second])
        self.assertFalse((self.destination / "profile.ini").exists())
        self.assertFalse((self.destination / "sources/one.py").exists())
        self.assertFalse((self.destination / "sources.json").exists())

    def test_failed_cumulative_import_keeps_existing_sources(self) -> None:
        """Later import failures do not undo an established workspace."""

        first = self._file("one.py")
        self._prepare([first])
        second = self._file("two.py")
        third = self._file("three.py")
        original_copy = workspace._copy_file

        def interrupted(source, *args, **kwargs):
            if source.name == "three.py":
                raise OSError("copy interrupted")
            return original_copy(source, *args, **kwargs)

        with patch.object(workspace, "_copy_file", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "copy interrupted"):
                self._prepare([second, third])
        self.assertTrue((self.destination / "profile.ini").is_file())
        self.assertTrue((self.destination / "sources/one.py").is_file())
        self.assertTrue((self.destination / "sources/two.py").is_file())
        self.assertEqual(len(self._records()), 2)

    def test_copy_preserves_source_metadata(self) -> None:
        """Copied snapshots retain the source file modification time."""

        original = self._file("code.py", "test = True\n")
        os.utime(original, ns=(1_000_000_000, 2_000_000_000))
        project = self._prepare([original])
        snapshot = project.source / "code.py"
        self.assertEqual(
            snapshot.stat().st_mtime_ns, original.stat().st_mtime_ns
        )

    def test_failed_copy_removes_random_temporary_file(self) -> None:
        """Copy failure leaves no temporary file and preserves the copy."""

        original = self._file("code.py", "initial = 1\n")
        project = self._prepare([original])
        snapshot = project.source / "code.py"
        original.write_text("updated = 2\n", encoding="utf-8")
        with patch.object(
            workspace.shutil,
            "copyfileobj",
            side_effect=OSError("write failed"),
        ):
            with self.assertRaisesRegex(OSError, "write failed"):
                self._prepare([original], replace_existing=True)
        self.assertEqual(snapshot.read_text(encoding="utf-8"), "initial = 1\n")
        self.assertFalse(list(snapshot.parent.glob(".code.py.*.tmp")))

    def test_failed_copy_temporary_creation_keeps_old_snapshot(
        self,
    ) -> None:
        """A temp-file allocation error must not alter an existing copy."""

        original = self._file("code.py", "initial = 1\n")
        project = self._prepare([original])
        original.write_text("updated = 2\n", encoding="utf-8")
        with patch.object(
            workspace,
            "NamedTemporaryFile",
            side_effect=OSError("no temporary file"),
        ):
            with self.assertRaisesRegex(OSError, "no temporary file"):
                self._prepare([original], replace_existing=True)
        self.assertEqual(
            (project.source / "code.py").read_text(encoding="utf-8"),
            "initial = 1\n",
        )

    def test_temporary_copy_symlink_must_not_modify_external_file(
        self,
    ) -> None:
        """A stale .tmp symlink must not redirect the copy outside KíLín."""

        original = self._file("code.py", "source = 1\n")
        self._prepare([original])
        outside = self._file("outside/marker.txt", "PROTECTED\n")
        temporary = self.destination / "sources/code.py.tmp"
        temporary.symlink_to(outside)
        self._prepare([original], replace_existing=True)
        self.assertEqual(outside.read_text(encoding="utf-8"), "PROTECTED\n")
        self.assertFalse(
            (self.destination / "sources/code.py").is_symlink()
        )

    def test_links_and_folders_that_appear_later_are_not_replaced(
        self,
    ) -> None:
        """Look at the destination again when the file is copied."""

        source = self._file("notes.py")
        target = self._folder("target")
        (target / "folder.py").mkdir()
        outside = self._file("outside/kept.py", "kept = True\n")
        try:
            (target / "link.py").symlink_to(outside)
            (target / "linked").symlink_to(outside.parent,
                                           target_is_directory=True)
        except OSError as error:
            self.skipTest(f"No links on this system: {error}")
        for name, message in (
            ("folder.py", "not a regular file"),
            ("link.py", "Do not copy through a link"),
            ("linked/kept.py", "must not be a link"),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, message):
                    workspace._copy_file(source, target / name,
                                         replace_existing=True)
        self.assertEqual(outside.read_text(encoding="utf-8"),
                         "kept = True\n")

    def test_a_home_folder_takes_no_sources(self) -> None:
        """Files of a project that were copied there do not make it one."""

        source = self._file("code.py")
        self._prepare([])
        with patch.object(Path, "home", return_value=self.destination):
            with self.assertRaisesRegex(ValueError, "home or drive root"):
                workspace.add_project_sources(self.destination, [source])
        self.assertEqual(list((self.destination / "sources").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
