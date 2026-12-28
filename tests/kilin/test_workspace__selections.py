"""Test which files of a source are imported.

Cover the rules of the project type, size limits, files named one by one,
and folders that cannot be scanned completely.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest
from unittest.mock import patch

from kilin import workspace
from kilin.project import default_project_profile
from kilin.project_type import project_type
from kilin.repository import SKIP_DIRECTORIES

from tests.kilin._workspace_support import WorkspaceFixture


class TestWorkspaceSelections(WorkspaceFixture):
    """Verify supported file types, size limits, and explicit selections.

    """

    def test_literature_import_uses_packaged_size_limit(self) -> None:
        """Import a realistic PDF under literature's configured budget."""

        code = default_project_profile("code")
        literature = default_project_profile("literature")
        self.assertEqual(
            code.max_file_bytes, project_type("code").max_file_bytes
        )
        self.assertEqual(
            literature.max_file_bytes,
            project_type("literature").max_file_bytes,
        )
        pdf = self.root / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4\n" + b"x" * (2 * 1024 * 1024))
        self.assertGreaterEqual(literature.max_file_bytes, pdf.stat().st_size)
        project = self._prepare([pdf], type_id="literature")
        self.assertEqual(
            (project.source / "paper.pdf").stat().st_size,
            pdf.stat().st_size,
        )
        self.assertEqual(
            project.profile.max_file_bytes, literature.max_file_bytes
        )

    def test_folder_selection_respects_extensions_and_skips(self) -> None:
        """Directory imports use repository scanning rules."""

        source = self._folder("research")
        self._file("research/code.py")
        self._file("research/readme.md", "# Readme\n")
        self._file("research/image.png", "image")
        self._file("research/.git/hidden.py")
        self._file("research/__pycache__/cached.py")
        project = self._prepare([source])
        self.assertTrue((project.source / "research/code.py").exists())
        self.assertTrue((project.source / "research/readme.md").exists())
        for relative in (
            "research/image.png",
            "research/.git/hidden.py",
            "research/__pycache__/cached.py",
        ):
            with self.subTest(relative=relative):
                self.assertFalse((project.source / relative).exists())
        self.assertEqual(
            self._records()[0]["files"], ["code.py", "readme.md"]
        )

    def test_direct_file_currently_bypasses_directory_skip_rules(
        self,
    ) -> None:
        """Direct selection uses suffix and size, not the full scanner."""

        self.assertIn("__pycache__", SKIP_DIRECTORIES)
        original = self._file("research/__pycache__/code.py")
        project = self._prepare([original])
        self.assertTrue((project.source / "code.py").is_file())

    def test_checked_files_and_advanced_settings_are_used(self) -> None:
        """Import checked files and update the active profile."""

        source = self._folder("research")
        self._file("research/package/keep.py")
        self._file("research/skip.py")
        project = self._prepare(
            [source],
            selected_files={str(source): ["package/keep.py"]},
            settings={"target_tokens": 90, "max_tokens": 120},
        )
        self.assertTrue(
            (project.source / "research/package/keep.py").is_file()
        )
        self.assertFalse((project.source / "research/skip.py").exists())
        self.assertEqual(project.profile.target_tokens, 90)
        self.assertEqual(project.profile.max_tokens, 120)
        self.assertEqual(
            self._records()[0]["files"], ["package/keep.py"]
        )

    def test_directory_selection_uses_scan_order_and_deduplicates(
        self,
    ) -> None:
        """The order of selected files follows the deterministic scan."""

        source = self._folder("research")
        self._file("research/z.py")
        self._file("research/a.py")
        self._file("research/b.py")
        self._prepare(
            [source],
            selected_files={str(source): ["z.py", "a.py", "a.py"]},
        )
        self.assertEqual(self._records()[0]["files"], ["a.py", "z.py"])

    def test_invalid_directory_selections_are_rejected(self) -> None:
        """Reject missing, empty, absolute, and deselected file paths."""

        source = self._folder("research")
        self._file("research/keep.py")
        self._file("research/deselected.png", "not supported")
        invalid = (
            [],
            ["absent.py"],
            ["deselected.png"],
            ["../elsewhere.py"],
            [str(self.root / "research/keep.py")],
        )
        for selected in invalid:
            with self.subTest(selected=selected):
                destination = self.root / f"target-{invalid.index(selected)}"
                with self.assertRaisesRegex(ValueError, "Invalid file"):
                    self._prepare(
                        [source],
                        destination=destination,
                        selected_files={str(source): selected},
                    )
                self.assertFalse((destination / "sources/research").exists())

    def test_direct_file_selection_must_name_the_file(self) -> None:
        """A direct source cannot be selected through another filename."""

        source = self._file("folder/code.py")
        for selection in ([], ["other.py"], ["code.py", "code.py"]):
            with self.subTest(selection=selection):
                with self.assertRaisesRegex(ValueError, "Invalid file"):
                    self._prepare(
                        [source],
                        selected_files={str(source): selection},
                    )

    def test_direct_file_selection_accepts_exact_name(self) -> None:
        """The exact direct filename is a valid checked selection."""

        source = self._file("folder/code.py")
        project = self._prepare(
            [source], selected_files={str(source): ["code.py"]}
        )
        self.assertEqual(
            (project.source / "code.py").read_bytes(), source.read_bytes()
        )

    def test_direct_file_can_use_unconfigured_extension(self) -> None:
        """Explicit imports bypass the automatic extension allowlist."""

        original = self._file("image.png", "selected explicitly")
        project = self._prepare([original])
        self.assertTrue((project.source / "image.png").is_file())
        self.assertNotIn(".png", project.profile.extensions)

    def test_empty_and_oversized_direct_files_are_rejected(self) -> None:
        """A direct source must be nonempty and within its profile limit."""

        empty = self._file("empty.py", "")
        with self.assertRaisesRegex(ValueError, "empty or exceeds"):
            self._prepare([empty])
        maximum = default_project_profile("code").max_file_bytes
        huge = self.root / "huge.py"
        with huge.open("wb") as stream:
            stream.truncate(maximum + 1)
        with self.assertRaisesRegex(ValueError, "empty or exceeds"):
            self._prepare([huge])

    def test_size_at_limit_and_uppercase_extension_are_accepted(
        self,
    ) -> None:
        """Apply an inclusive size limit and case-insensitive suffix rules."""

        original = self._file("CODE.PY", "abcde")
        project = self._prepare(
            [original], settings={"max_file_bytes": 5}
        )
        self.assertEqual(
            (project.source / "CODE.PY").read_text(encoding="utf-8"), "abcde"
        )

    def test_settings_can_select_additional_literal_extensions(
        self,
    ) -> None:
        """Allow new file types through the profile settings."""

        original = self._file("experiment.txt", "result")
        project = self._prepare(
            [original], settings={"extensions": [".TXT", ".py"]}
        )
        self.assertIn(".txt", project.profile.extensions)
        self.assertTrue((project.source / "experiment.txt").exists())

    def test_directory_scan_must_be_complete(self) -> None:
        """Incomplete scans abort import rather than copy partial evidence."""

        source = self._folder("folder")
        self._file("folder/code.py")
        incomplete = {"complete": False, "selected_files": ["code.py"]}
        with patch.object(
            workspace, "scan_repository", return_value=incomplete
        ):
            with self.assertRaisesRegex(ValueError, "completely scan"):
                self._prepare([source])
        self.assertFalse(
            (self.destination / "sources/folder/code.py").exists()
        )

    def test_empty_or_unselected_directory_is_rejected(self) -> None:
        """A directory with no eligible files cannot be imported."""

        source = self._folder("empty")
        self._file("empty/unsupported.png")
        with self.assertRaisesRegex(ValueError, "No selected files"):
            self._prepare([source])
        self.assertFalse((self.destination / "sources/empty").exists())

    def test_scan_excludes_nested_workspace(self) -> None:
        """The destination must not be recopied during parent import."""

        source = self._folder("research")
        self._file("research/code.py")
        destination = source / "workspace"
        with patch.object(
            workspace, "scan_repository", wraps=workspace.scan_repository
        ) as scanner:
            project = self._prepare([source], destination=destination)
        self.assertEqual(project.root, destination)
        self.assertFalse((project.source / "research/workspace").exists())
        self.assertEqual(
            scanner.call_args.kwargs["exclude_paths"], ("workspace",)
        )

    def test_scan_without_nested_workspace_uses_no_exclusion(
        self,
    ) -> None:
        """No exclusion is needed when the workspace is elsewhere."""

        source = self._folder("research")
        self._file("research/code.py")
        with patch.object(
            workspace, "scan_repository", wraps=workspace.scan_repository
        ) as scanner:
            self._prepare([source])
        self.assertEqual(scanner.call_args.kwargs["exclude_paths"], ())

    def test_repository_scan_limits_follow_active_profile(self) -> None:
        """Folder selection uses effective profile size and suffix options."""

        source = self._folder("research")
        self._file("research/code.py")
        with patch.object(
            workspace, "scan_repository", wraps=workspace.scan_repository
        ) as scanner:
            project = self._prepare(
                [source], settings={"max_file_bytes": 2048}
            )
        self.assertEqual(
            scanner.call_args.kwargs["max_file_bytes"],
            project.profile.max_file_bytes,
        )
        self.assertEqual(
            scanner.call_args.kwargs["extensions"],
            project.profile.extensions,
        )


if __name__ == "__main__":
    unittest.main()
