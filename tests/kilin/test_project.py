"""Test creating, opening, and deleting KíLín projects.

Exercise real profile files and disposable source directories without
loading models or writing to user projects. Cross-check that packaged
project-type definitions supply the defaults used by real projects, while
avoiding assumptions about mutable prompts and intent names.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import unittest
from unittest.mock import patch

from kilin import project
from kilin.model_defaults import (
    DEFAULT_CHAT_MODEL_MLX,
    DEFAULT_CHAT_MODEL_TORCH,
    DEFAULT_EMBEDDING_MODEL_MLX,
    DEFAULT_EMBEDDING_MODEL_TORCH,
)
from kilin.project_type import load_project_types, project_type

from tests.kilin._project_support import ProjectFixture


class TestProjectTypeIds(ProjectFixture):
    """Check the mapping from type definitions to project defaults."""

    def test_default_profiles_match_loaded_packaged_definitions(self) -> None:
        """File filters and size limits follow data, not hard-coded values."""

        for type_id, definition in load_project_types().items():
            with self.subTest(type_id=type_id):
                profile = project.default_project_profile(type_id)
                self.assertEqual(profile.type_id, type_id)
                self.assertEqual(profile.source, "sources")
                self.assertEqual(profile.extensions, definition.extensions)
                self.assertEqual(
                    profile.max_file_bytes, definition.max_file_bytes
                )
                self.assertEqual(profile.backend, "auto")
                self.assertEqual(profile.query_format, "qwen3")
                self.assertTrue(profile.allow_download)
                self.assertGreater(profile.retrieval_count, 0)
                self.assertGreater(profile.max_tokens, 0)
                self.assertLess(
                    profile.overlap_tokens, profile.target_tokens
                )

    def test_default_profiles_use_canonical_model_defaults(self) -> None:
        """Resolve chat and embedding settings for each selected backend."""

        for type_id in project.project_type_ids():
            with self.subTest(type_id=type_id):
                item = project.default_project_profile(type_id)
                self.assertEqual(item.chat_mlx, DEFAULT_CHAT_MODEL_MLX)
                self.assertEqual(item.chat_torch, DEFAULT_CHAT_MODEL_TORCH)
                self.assertEqual(
                    item.embedding_mlx, DEFAULT_EMBEDDING_MODEL_MLX
                )
                self.assertEqual(
                    item.embedding_torch, DEFAULT_EMBEDDING_MODEL_TORCH
                )
                self.assertEqual(item.chat_model("mlx"), item.chat_mlx)
                self.assertEqual(
                    item.chat_model("torch"), item.chat_torch
                )
                self.assertEqual(
                    item.embedding_model("mlx"), item.embedding_mlx
                )
                self.assertEqual(
                    item.embedding_model("torch"), item.embedding_torch
                )
                with self.assertRaises(FrozenInstanceError):
                    item.type_id = "other"

    def test_invalid_default_profile_kind_has_clear_error(self) -> None:
        """Reject unknown types before constructing a default profile."""

        with self.assertRaisesRegex(ValueError, "type_id: Unknown project"):
            project.default_project_profile("unknown")


class TestProjectInitialization(ProjectFixture):
    """Exercise creating and reopening project profiles in actual folders."""

    def test_initialize_all_types_without_modifying_source_files(
        self,
    ) -> None:
        """Initialize every packaged type and preserve existing data."""

        for type_id in project.project_type_ids():
            with self.subTest(type_id=type_id):
                directory = self._folder(type_id)
                original = self._write(
                    self.root, f"keep-{type_id}.txt", "keep this content"
                )
                result = project.initialize_project(directory, type_id)
                self.assertEqual(result.root, directory)
                self.assertEqual(result.source, directory / "sources")
                self.assertEqual(result.profile.type_id, type_id)
                self.assertEqual(
                    result.profile.extensions,
                    project_type(type_id).extensions,
                )
                self.assertEqual(
                    result.profile.max_file_bytes,
                    project_type(type_id).max_file_bytes,
                )
                self.assertTrue((directory / "profile.ini").is_file())
                self.assertTrue(result.indexes.is_dir())
                self.assertTrue(result.logs.is_dir())
                self.assertEqual(
                    original.read_text(encoding="utf-8"),
                    "keep this content",
                )

    def test_initialize_never_adopts_existing_source_folders(
        self,
    ) -> None:
        """Reject a folder that already holds source folders; adopt none."""

        for type_id, folder in (("code", "repository"),
                                ("literature", "documents")):
            with self.subTest(type_id=type_id):
                directory = self._folder(f"sources-{type_id}")
                (directory / folder).mkdir()
                (directory / "sources").mkdir()
                with self.assertRaises(project.WorkspaceOccupiedError):
                    project.initialize_project(directory, type_id)
                self.assertTrue((directory / folder).is_dir())
                self.assertTrue((directory / "sources").is_dir())
                self.assertFalse((directory / "profile.ini").exists())

    def test_initialize_creates_sources_for_every_type(self) -> None:
        """Every project type gets sources/, never a type-specific name."""

        for type_id in load_project_types():
            with self.subTest(type_id=type_id):
                directory = self.root / f"new-{type_id}"
                result = project.initialize_project(directory, type_id)
                self.assertEqual(result.source, directory / "sources")
                self.assertEqual(result.profile.source, "sources")
                self.assertEqual(
                    sorted(path.name for path in directory.iterdir()),
                    ["indexes", "logs", "memory", "outputs",
                     "profile.ini", "source_manifest.json", "sources",
                     "templates"],
                )

    def test_every_creation_path_uses_sources(self) -> None:
        """Core, mirror, and GUI creation give the same source folder."""

        from kilin.workspace import prepare_sources_workspace
        from kilin.workspace_resources import PROJECT_SOURCES_DIRECTORY

        original = self._folder("original")
        self._write(original, "notes.md", "text")
        for type_id in project.project_type_ids():
            with self.subTest(type_id=type_id):
                created = (
                    project.initialize_project(
                        self.root / f"core-{type_id}", type_id
                    ),
                    project.prepare_project_workspace(
                        original, type_id, self.root / f"mirror-{type_id}"
                    ),
                    prepare_sources_workspace(
                        [original], type_id, self.root / f"gui-{type_id}"
                    ),
                )
                for result in created:
                    self.assertEqual(
                        result.profile.source, PROJECT_SOURCES_DIRECTORY
                    )
                    self.assertEqual(
                        result.source, result.root / PROJECT_SOURCES_DIRECTORY
                    )

    def test_existing_source_folders_require_canonical_layout(self) -> None:
        """Reject retired source folders without moving any user data."""

        for folder in ("documents", "repository", "original-name", "sources"):
            with self.subTest(folder=folder):
                directory = self._profile(f"saved-{folder}", source=folder)
                paper = self._write(directory / folder, "a.md", "text")
                before = {
                    p.relative_to(directory): p.read_bytes()
                    for p in directory.rglob("*") if p.is_file()
                }
                entries = sorted(str(p) for p in directory.rglob("*"))
                if folder == "sources":
                    opened = project.open_project(directory)
                    self.assertEqual(opened.source, directory / "sources")
                    self.assertEqual(opened.profile.source, "sources")
                else:
                    with self.assertRaisesRegex(ValueError, "project.source"):
                        project.open_project(directory)
                self.assertEqual(paper.read_text(encoding="utf-8"), "text")
                self.assertEqual(
                    before, {
                        p.relative_to(directory): p.read_bytes()
                        for p in directory.rglob("*") if p.is_file()
                    },
                )
                self.assertEqual(
                    entries, sorted(str(p) for p in directory.rglob("*"))
                )

    def test_initialize_is_idempotent_and_preserves_existing_profile(
        self,
    ) -> None:
        """Do not replace an existing valid profile during initialization."""

        directory = self._profile("existing")
        self._edit(directory, "retrieval", "count", "17")
        before = (directory / "profile.ini").read_bytes()
        with self.assertRaises(project.ProjectAlreadyExistsError):
            project.initialize_project(directory, "code")
        first = project.open_project(directory)
        second = project.open_project(directory)
        self.assertEqual(first.profile.retrieval_count, 17)
        self.assertEqual(first, second)
        self.assertEqual((directory / "profile.ini").read_bytes(), before)

    def test_initialize_rejects_unknown_or_conflicting_kinds(self) -> None:
        """Invalid or conflicting type IDs must not overwrite the profile."""

        directory = self._profile("wrong-type_id")
        before = (directory / "profile.ini").read_bytes()
        with self.assertRaisesRegex(ValueError, "type_id: Unknown project"):
            project.initialize_project(directory, "unregistered")
        with self.assertRaises(project.ProjectAlreadyExistsError):
            project.initialize_project(directory, "literature")
        self.assertEqual((directory / "profile.ini").read_bytes(), before)

    def test_initialize_rejects_missing_file_or_nondirectory(self) -> None:
        """Create missing destinations but reject paths to regular files."""

        created = project.initialize_project(self.root / "missing", "code")
        self.assertTrue((created.root / "profile.ini").is_file())
        file_path = self._write(self.root, "regular.txt", "data")
        with self.assertRaises(NotADirectoryError):
            project.initialize_project(file_path, "code")

    def test_open_project_requires_profile_and_valid_source(self) -> None:
        """Reject missing project paths and invalid configured sources."""

        with self.assertRaises(FileNotFoundError):
            project.open_project(self.root / "not_there")
        path = self._write(self.root, "not_a_folder.txt", "data")
        with self.assertRaises(NotADirectoryError):
            project.open_project(path)
        directory = self._folder("missingprofile")
        with self.assertRaisesRegex(FileNotFoundError, "profile"):
            project.open_project(directory)
        directory = self._profile("missingsource")
        (directory / "sources").rmdir()
        with self.assertRaises(FileNotFoundError):
            project.open_project(directory)
        directory = self._profile("file-as-source")
        (directory / "sources").rmdir()
        self._write(directory, "sources", "data")
        with self.assertRaises(NotADirectoryError):
            project.open_project(directory)

    def test_open_rejects_noncanonical_source_spellings(self) -> None:
        """A different path spelling cannot redirect the project source."""

        source = self._folder("external")
        external_file = self._write(source, "a.py", "external = True")
        for index, value in enumerate((
            ".", "./sources", "sources/", "sources/../sources",
            "Sources", "sources\\", str(source), "C:\\sources",
        )):
            with self.subTest(source=value):
                directory = self._profile(f"invalid-{index}", source=value)
                profile = directory / "profile.ini"
                before = profile.read_bytes()
                with self.assertRaisesRegex(ValueError, "project.source"):
                    project.open_project(directory)
                self.assertEqual(profile.read_bytes(), before)
                self.assertEqual(external_file.read_text(), "external = True")
                self.assertFalse((source / "profile.ini").exists())

    def test_source_links_are_rejected_without_writes(self) -> None:
        """Resolve neither a symlink nor a junction as project sources."""

        external = self._folder("outside")
        sentinel = self._write(external, "keep.py", "untouched")
        directory = self._profile("linked")
        canonical = directory / "sources"
        canonical.rmdir()
        try:
            canonical.symlink_to(external, target_is_directory=True)
        except (NotImplementedError, OSError):
            self.skipTest("Symbolic links are unavailable")
        with self.assertRaisesRegex(ValueError, "must not be a link"):
            project.open_project(directory)
        self.assertTrue(canonical.is_symlink())
        self.assertEqual(sentinel.read_text(), "untouched")
        canonical.unlink()
        canonical.mkdir()
        with patch.object(Path, "is_junction", return_value=True):
            with self.assertRaisesRegex(ValueError, "must not be a link"):
                project.open_project(directory)
        self.assertEqual(list(canonical.iterdir()), [])


class TestDeleteProject(ProjectFixture):
    """Move a project into the deleted folder beside it."""

    def test_project_moves_to_deleted_and_keeps_its_files(self) -> None:
        papers = project.initialize_project(self.root / "papers", "code").root
        moved = project.delete_project(papers)
        self.assertEqual(moved, self.root / ".deleted" / "papers")
        self.assertFalse(papers.exists())
        self.assertTrue((moved / "profile.ini").is_file())

    def test_a_name_already_deleted_is_kept(self) -> None:
        for _ in range(3):
            project.initialize_project(self.root / "papers", "code")
            project.delete_project(self.root / "papers")
        self.assertEqual(
            sorted(path.name for path in (self.root / ".deleted").iterdir()),
            ["papers", "papers_2", "papers_3"],
        )

    def test_only_projects_are_moved(self) -> None:
        folder = self._folder("not-a-project")
        with self.assertRaises(FileNotFoundError):
            project.delete_project(folder)
        with self.assertRaises(FileNotFoundError):
            project.delete_project(self.root / "missing")
        papers = project.initialize_project(self.root / "papers", "code").root
        link = self.root / "link"
        link.symlink_to(papers)
        with self.assertRaisesRegex(ValueError, "link"):
            project.delete_project(link)
        self.assertTrue(papers.is_dir())
        self.assertFalse((self.root / ".deleted").exists())

    def test_a_project_named_deleted_is_not_used_as_the_bin(self) -> None:
        project.initialize_project(self.root / ".deleted", "code")
        papers = project.initialize_project(self.root / "papers", "code").root
        with self.assertRaisesRegex(ValueError, "is a project"):
            project.delete_project(papers)
        self.assertTrue(papers.is_dir())

    def test_a_linked_bin_is_not_used(self) -> None:
        elsewhere = self._folder("elsewhere")
        try:
            (self.root / ".deleted").symlink_to(
                elsewhere, target_is_directory=True,
            )
        except OSError as error:
            self.skipTest(f"No links on this system: {error}")
        papers = project.initialize_project(self.root / "papers", "code").root
        with self.assertRaisesRegex(ValueError, "must not be a link"):
            project.delete_project(papers)
        self.assertTrue(papers.is_dir())
        self.assertEqual(list(elsewhere.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
