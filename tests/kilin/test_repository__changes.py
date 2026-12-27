"""Unit tests for the changes between a saved manifest and the files now.

Run the complete scan, hash, and compare workflow on disposable repositories.
No network or external repository is used.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import repository


class TestRepositoryChangeDetection(unittest.TestCase):
    """Test change detection against an actual temporary source tree."""

    def setUp(self) -> None:
        """Create a known initial manifest and source tree."""

        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name) / "source"
        self._write("README.md", "A project\n")
        self._write("src/main.py", "x = 1\n")
        self._write("src/helper.py", "y = 2\n")
        self._write("other.py", "z = 3\n")
        self._write("ignore.bin", "binary content")
        self._write(".env", "FAKE_SECRET=dummy")
        self.baseline = repository.build_repository_manifest(
            repository.scan_repository(self.root)
        )

    def _write(self, relative: str, content: str) -> Path:
        """Create or replace one repository file."""

        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def _changes(
        self, saved: dict[str, object] | None, **settings: object,
    ) -> dict[str, object]:
        """Compare the files as they are now with a saved manifest."""

        report = repository.scan_repository(self.root, **settings)
        return repository.compare_repository_manifests(
            saved, repository.build_repository_manifest(report),
        )

    def test_unchanged_source_matches_baseline(self) -> None:
        """Return no differences without altering the saved mapping."""

        before = deepcopy(self.baseline)
        self.assertEqual(
            self._changes(self.baseline),
            {"matches": True, "added": [], "removed": [],
             "modified": []},
        )
        self.assertEqual(self.baseline, before)

    def test_new_selected_files_are_added(self) -> None:
        """List new matching files in lexicographic order."""

        self._write("z-new.py", "new = 1\n")
        self._write("a-new.py", "new = 2\n")
        report = self._changes(self.baseline)
        self.assertFalse(report["matches"])
        self.assertEqual(report["added"], ["a-new.py", "z-new.py"])
        self.assertEqual(report["removed"], [])
        self.assertEqual(report["modified"], [])

    def test_deleted_files_are_removed(self) -> None:
        """Detect selected files missing from the current scan."""

        (self.root / "src/helper.py").unlink()
        (self.root / "README.md").unlink()
        report = self._changes(self.baseline)
        self.assertEqual(report["removed"], ["README.md", "src/helper.py"])
        self.assertEqual(report["added"], [])
        self.assertEqual(report["modified"], [])

    def test_changed_contents_are_modified_without_size_change(self) -> None:
        """Identify edits using hashes even when file size is unchanged."""

        self._write("src/main.py", "x = 9\n")
        report = self._changes(self.baseline)
        self.assertEqual(report["modified"], ["src/main.py"])
        self.assertEqual(report["added"], [])
        self.assertEqual(report["removed"], [])

    def test_simultaneous_added_removed_and_modified_changes(self) -> None:
        """Report all change categories in one detection pass."""

        (self.root / "src/helper.py").unlink()
        self._write("other.py", "z = 8\n")
        self._write("src/new.py", "n = 1\n")
        report = self._changes(self.baseline)
        self.assertEqual(report, {
            "matches": False,
            "added": ["src/new.py"],
            "removed": ["src/helper.py"],
            "modified": ["other.py"],
        })

    def test_unselected_changes_do_not_affect_manifest(self) -> None:
        """Ignore files outside the suffix and built-in safety selection."""

        self._write("ignore.bin", "new binary value")
        self._write(".env", "FAKE_SECRET=changed")
        self._write("another.jpeg", "not selected")
        report = self._changes(self.baseline)
        self.assertTrue(report["matches"])
        self.assertEqual(report["added"], [])
        self.assertEqual(report["modified"], [])

    def test_include_scope_is_respected(self) -> None:
        """Limit comparisons to the same explicit selection as the baseline."""

        settings = {"include_paths": ["src"]}
        source_baseline = repository.build_repository_manifest(
            repository.scan_repository(self.root, **settings)
        )
        self._write("README.md", "Changed project\n")
        self.assertTrue(self._changes(source_baseline, **settings)["matches"])
        self._write("src/main.py", "x = 9\n")
        changes = self._changes(source_baseline, **settings)
        self.assertEqual(changes["modified"], ["src/main.py"])
        self.assertEqual(changes["added"], [])

    def test_exclude_scope_is_respected(self) -> None:
        """Keep explicitly excluded modifications out of the comparison."""

        settings = {"exclude_paths": ["src"]}
        source_baseline = repository.build_repository_manifest(
            repository.scan_repository(self.root, **settings)
        )
        self._write("src/main.py", "x = 9\n")
        self.assertTrue(self._changes(source_baseline, **settings)["matches"])
        self._write("other.py", "z = 8\n")
        self.assertEqual(
            self._changes(source_baseline, **settings)["modified"],
            ["other.py"],
        )

    def test_changed_selection_policy_is_reflected_in_differences(
        self,
    ) -> None:
        """Compare selected paths without implicitly remapping scopes."""

        report = self._changes(self.baseline, extensions=[".py"])
        self.assertFalse(report["matches"])
        self.assertEqual(report["removed"], ["README.md"])
        self.assertEqual(report["added"], [])

    def test_missing_baseline_is_not_a_match(self) -> None:
        """Differentiate no saved manifest from an empty existing baseline."""

        report = self._changes(None)
        self.assertFalse(report["matches"])
        self.assertEqual(report["added"], sorted(
            self.baseline["files"]
        ))
        self.assertEqual(report["removed"], [])
        self.assertEqual(report["modified"], [])

    def test_missing_baseline_is_not_a_match_for_empty_selection(self) -> None:
        """Flag a missing baseline even when there are no selected files."""

        self.assertEqual(
            self._changes(None, extensions=[]),
            {"matches": False, "added": [], "removed": [], "modified": []},
        )
        empty = {"format_version": 1, "files": {}}
        self.assertEqual(
            self._changes(empty, extensions=[]),
            {"matches": True, "added": [], "removed": [], "modified": []},
        )

    def test_invalid_saved_manifest_version_propagates(self) -> None:
        """Reject an unsupported schema version during comparison."""

        invalid = {"format_version": 99, "files": {}}
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self._changes(invalid)

    def test_incomplete_scan_prevents_change_reporting(self) -> None:
        """Never classify inaccessible source files as removed."""

        report = repository.scan_repository(self.root)
        report["complete"] = False
        with patch.object(
            repository, "scan_repository", return_value=report
        ):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                self._changes(self.baseline)


if __name__ == "__main__":
    unittest.main()
