"""Unit tests for repository content manifests and comparison.

Construct disposable source trees and validate SHA-256 fingerprints against
independent digests. Comparison tests do not depend on filesystem access.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin import repository


class TestRepositoryManifestBuild(unittest.TestCase):
    """Test hashing and normalization of trusted scan reports."""

    def setUp(self) -> None:
        """Create a small repository with text and binary content."""

        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name) / "source"
        self.root.mkdir()
        self.data = {
            "README.md": b"# README\n",
            "src/code.py": b"print('hello')\n",
            "notes.txt": b"one\ntwo\n",
            "raw.dat": b"\x00\xff\x10\x80",
        }
        for relative, content in self.data.items():
            self._write(relative, content)

    def _write(self, relative: str, content: bytes) -> Path:
        """Create one binary source file in the temporary repository."""

        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return target

    def _manifest(self, **settings: object) -> dict[str, object]:
        """Scan and fingerprint the current repository content."""

        report = repository.scan_repository(self.root, **settings)
        self.assertTrue(report["complete"])
        return repository.build_repository_manifest(report)

    def test_manifest_has_expected_schema_and_sha256_values(self) -> None:
        """Hash selected bytes correctly and omit absolute source paths."""

        manifest = self._manifest(extensions=[".py", ".md", ".txt"])
        self.assertEqual(manifest["format_version"], 1)
        expected = {
            relative: {
                "size_bytes": len(self.data[relative]),
                "sha256": sha256(self.data[relative]).hexdigest(),
            }
            for relative in ("README.md", "notes.txt", "src/code.py")
        }
        self.assertEqual(manifest["files"], expected)
        self.assertEqual(set(manifest), {"format_version", "files"})
        self.assertNotIn(str(self.root), json.dumps(manifest))
        self.assertEqual(manifest, json.loads(json.dumps(manifest)))

    def test_binary_files_are_hashed_as_raw_bytes(self) -> None:
        """Hash non-UTF-8 input without decoding the source file."""

        manifest = self._manifest(extensions=[".dat"])
        self.assertEqual(
            manifest["files"]["raw.dat"],
            {
                "size_bytes": 4,
                "sha256": sha256(b"\x00\xff\x10\x80").hexdigest(),
            },
        )

    def test_hashes_are_stable_across_repeated_scans(self) -> None:
        """Ignore unmodified timestamps when building a manifest."""

        initial = self._manifest(extensions=[".py", ".md"])
        source = self.root / "src/code.py"
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        later = self._manifest(extensions=[".py", ".md"])
        self.assertEqual(initial, later)

    def test_manifest_is_independent_of_absolute_repository_path(self) -> None:
        """Produce the same manifest from equivalent source directories."""

        mirror = Path(self.temporary_directory.name) / "copy"
        mirror.mkdir()
        for relative, content in self.data.items():
            target = mirror / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        first = self._manifest(extensions=[".dat", ".py", ".txt"])
        second = repository.build_repository_manifest(
            repository.scan_repository(
                mirror, extensions=[".dat", ".py", ".txt"]
            )
        )
        self.assertEqual(first, second)

    def test_same_size_edit_changes_hash_not_size(self) -> None:
        """Detect content changes when filesystem file sizes are unchanged."""

        before = self._manifest(extensions=[".txt"])
        self._write("notes.txt", b"six\ntwo\n")
        after = self._manifest(extensions=[".txt"])
        earlier = before["files"]["notes.txt"]
        current = after["files"]["notes.txt"]
        self.assertEqual(earlier["size_bytes"], current["size_bytes"])
        self.assertNotEqual(earlier["sha256"], current["sha256"])

    def test_large_selected_file_is_hashed_in_blocks(self) -> None:
        """Hash a file exceeding one 1-MiB input block correctly."""

        payload = (b"0123456789abcdef" * 65_537) + b"end"
        self._write("large.dat", payload)
        manifest = self._manifest(
            extensions=[".dat"], max_file_bytes=2_000_000
        )
        self.assertEqual(manifest["files"]["large.dat"], {
            "size_bytes": len(payload),
            "sha256": sha256(payload).hexdigest(),
        })

    def test_empty_selection_generates_empty_manifest(self) -> None:
        """Represent no selected files as a valid, versioned manifest."""

        report = repository.scan_repository(self.root, extensions=[])
        with patch.object(Path, "open", side_effect=AssertionError):
            manifest = repository.build_repository_manifest(report)
        self.assertEqual(manifest, {"format_version": 1, "files": {}})

    def test_report_source_and_selection_fields_are_validated(self) -> None:
        """Reject reports without a string root and list of selected files."""

        cases = (
            {},
            {"repository": str(self.root)},
            {"repository": 123, "selected_files": []},
            {"repository": str(self.root), "selected_files": "README.md"},
            {"repository": str(self.root), "selected_files": [None]},
            {"repository": str(self.root), "selected_files": [123]},
        )
        for report in cases:
            with self.subTest(report=report):
                with self.assertRaises(ValueError):
                    repository.build_repository_manifest(report)

    def test_missing_root_and_selected_file_propagate(self) -> None:
        """Report vanished roots or files instead of silently omitting them."""

        scan = repository.scan_repository(self.root)
        (self.root / "README.md").unlink()
        with self.assertRaises(FileNotFoundError):
            repository.build_repository_manifest(scan)
        report = {
            "repository": str(self.root / "missing"),
            "complete": True,
            "selected_files": [],
        }
        with self.assertRaises(FileNotFoundError):
            repository.build_repository_manifest(report)

    def test_directories_cannot_be_hashed_as_files(self) -> None:
        """Reject a report that lists a directory as a selected file."""

        report = {
            "repository": str(self.root),
            "complete": True,
            "selected_files": ["src"],
        }
        with self.assertRaises(FileNotFoundError):
            repository.build_repository_manifest(report)

    def test_file_read_error_propagates(self) -> None:
        """Preserve a file-read failure during content hashing."""

        report = repository.scan_repository(self.root, extensions=[".md"])
        with patch.object(Path, "open", side_effect=PermissionError("no")):
            with self.assertRaises(PermissionError):
                repository.build_repository_manifest(report)


    def test_incomplete_scan_cannot_produce_manifest(self) -> None:
        """Reject partial inventories before opening any source file."""

        report = repository.scan_repository(self.root)
        report["complete"] = False
        with patch.object(Path, "open", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                repository.build_repository_manifest(report)

    def test_file_change_during_hashing_is_rejected(self) -> None:
        """Reject a file whose descriptor metadata changes while read."""

        report = repository.scan_repository(self.root, extensions=[".md"])
        original = repository.os.fstat
        calls = 0

        def changing_stat(fd: int) -> os.stat_result:
            """Simulate a changed size on the second descriptor check."""

            nonlocal calls
            calls += 1
            result = original(fd)
            if calls == 2:
                class Changed:
                    """Return all original fields except file size."""

                    def __getattr__(self, name: str) -> object:
                        """Proxy descriptor metadata with a changed size."""

                        if name == "st_size":
                            return result.st_size + 1
                        return getattr(result, name)

                return Changed()
            return result

        with patch.object(repository.os, "fstat", side_effect=changing_stat):
            with self.assertRaisesRegex(OSError, "changed while hashing"):
                repository.build_repository_manifest(report)
        self.assertEqual(calls, 2)

    def _report(self, *selected: str) -> dict[str, object]:
        """Return a complete report selecting the given paths."""

        return {
            "repository": str(self.root),
            "complete": True,
            "selected_files": list(selected),
        }

    def test_unsafe_paths_are_rejected_before_reading(self) -> None:
        """An untrusted report cannot name files outside (issue 42)."""

        outside = Path(self.temporary_directory.name) / "outside.py"
        outside.write_bytes(b"secret\n")
        for relative in (
            "", "/etc/passwd", str(outside), "../outside.py",
            "src/../../outside.py", "src/../code.py", "src//code.py",
            "./README.md", "src/./code.py", "src\\code.py", "C:/code.py",
            "src/co\x00de.py",
        ):
            for observer in (None, Mock()):
                with self.subTest(path=relative, index=observer is not None):
                    with patch.object(
                        Path, "open", side_effect=AssertionError("read")
                    ):
                        with self.assertRaisesRegex(
                            ValueError, "invalid path"
                        ):
                            repository.build_repository_manifest(
                                self._report(relative),
                                _on_unreadable=observer,
                            )

    def test_windows_unsafe_components_are_rejected_before_io(self) -> None:
        for relative in (
            "src/C:code.py", "src/NUL.py", "src/part. /code.py",
            "src/code.py:stream", "src/code?.py",
        ):
            with self.subTest(relative=relative):
                with (
                    patch.object(repository, "_WINDOWS_PATHS", True),
                    patch.object(Path, "open", side_effect=AssertionError),
                    self.assertRaisesRegex(ValueError, "invalid path"),
                ):
                    repository.build_repository_manifest(
                        self._report(relative)
                    )

    @unittest.skipUnless(hasattr(os, "symlink"), "needs symbolic links")
    def test_links_cannot_redirect_reads(self) -> None:
        """Neither a linked file nor a linked folder is read (issue 42)."""

        outside = Path(self.temporary_directory.name) / "outside"
        outside.mkdir()
        (outside / "secret.py").write_bytes(b"secret\n")
        try:
            (self.root / "linked.py").symlink_to(outside / "secret.py")
            (self.root / "linked").symlink_to(
                outside, target_is_directory=True
            )
            (self.root / "inside.py").symlink_to(self.root / "README.md")
        except OSError as error:
            self.skipTest(f"cannot create links: {error}")
        for relative in ("linked.py", "linked/secret.py", "inside.py"):
            for observer in (None, Mock()):
                with self.subTest(path=relative, index=observer is not None):
                    with self.assertRaisesRegex(ValueError, "Linked"):
                        repository.build_repository_manifest(
                            self._report(relative), _on_unreadable=observer,
                        )

    def test_path_resolving_outside_is_not_read(self) -> None:
        """A path resolving outside the root is rejected before reading."""

        outside = Path(self.temporary_directory.name) / "outside.md"
        resolve = Path.resolve

        def escaped(path: Path, strict: bool = False) -> Path:
            """Resolve README.md outside, as if a folder became a link."""

            return outside if path.name == "README.md" else resolve(
                path, strict=strict
            )

        for observer in (None, Mock()):
            with self.subTest(index=observer is not None):
                with (
                    patch.object(Path, "resolve", escaped),
                    patch.object(
                        Path, "open", side_effect=AssertionError("read")
                    ),
                    self.assertRaisesRegex(ValueError, "escaped its root"),
                ):
                    repository.build_repository_manifest(
                        self._report("README.md"), _on_unreadable=observer,
                    )

    def _replaced_lstat(self, replacement: os.stat_result) -> object:
        """Return an os module whose lstat reports README.md replaced."""

        class ReplacedOs:
            """Delegate to os, except for README.md's lstat."""

            def __getattr__(self, name: str) -> object:
                return getattr(os, name)

            @staticmethod
            def lstat(path: object) -> os.stat_result:
                if Path(path).name == "README.md":
                    return replacement
                return os.lstat(path)

        return ReplacedOs()

    def test_file_replaced_by_a_link_after_the_checks_is_not_read(
        self,
    ) -> None:
        """A path that became a link just before opening is not read."""

        real = os.lstat(self.root / "README.md")
        link = os.stat_result((
            stat.S_IFLNK | 0o777, real.st_ino, real.st_dev, 1, 0, 0,
            real.st_size, 0, 0, 0,
        ))
        for observer in (None, Mock()):
            with self.subTest(index=observer is not None):
                with (
                    patch.object(repository, "os", self._replaced_lstat(link)),
                    patch.object(
                        Path, "open", side_effect=AssertionError("read")
                    ),
                    self.assertRaisesRegex(OSError, "replaced"),
                ):
                    repository.build_repository_manifest(
                        self._report("README.md"), _on_unreadable=observer,
                    )
                if observer is not None:
                    observer.assert_not_called()

    def test_file_replaced_after_the_checks_is_not_read(self) -> None:
        """The file opened must be the one checked (issue 42)."""

        other = os.lstat(self.root / "notes.txt")
        for observer in (None, Mock()):
            with self.subTest(index=observer is not None):
                with (
                    patch.object(repository, "_RELIABLE_FILE_IDS", True),
                    patch.object(
                        repository, "os", self._replaced_lstat(other)
                    ),
                    self.assertRaisesRegex(OSError, "replaced"),
                ):
                    repository.build_repository_manifest(
                        self._report("README.md"), _on_unreadable=observer,
                    )
                if observer is not None:
                    observer.assert_not_called()

    def test_file_ids_are_compared_only_where_reliable(self) -> None:
        """Without reliable file IDs (Windows), the file is still read."""

        other = os.lstat(self.root / "notes.txt")
        with (
            patch.object(repository, "_RELIABLE_FILE_IDS", False),
            patch.object(repository, "os", self._replaced_lstat(other)),
        ):
            manifest = repository.build_repository_manifest(
                self._report("README.md")
            )
        self.assertEqual(
            manifest["files"]["README.md"]["sha256"],
            sha256(self.data["README.md"]).hexdigest(),
        )

    def test_valid_report_is_unchanged_by_the_checks(self) -> None:
        """Reports from scan_repository give the same manifest."""

        report = repository.scan_repository(self.root)
        manifest = repository.build_repository_manifest(report)
        self.assertEqual(
            sorted(manifest["files"]), sorted(report["selected_files"])
        )
        self.assertIn("src/code.py", manifest["files"])
        self.assertEqual(
            repository.build_repository_manifest(
                report, _on_unreadable=Mock()
            ),
            manifest,
        )


class TestRepositoryManifestComparison(unittest.TestCase):
    """Test structural validation and deterministic manifest differences."""

    @staticmethod
    def _manifest(**files: dict[str, object]) -> dict[str, object]:
        """Construct one supported manifest without touching the disk."""

        return {"format_version": 1, "files": files}

    @staticmethod
    def _record(marker: str = "a", size: int = 2) -> dict[str, object]:
        """Make one size and hexadecimal digest record."""

        return {"size_bytes": size, "sha256": marker * 64}

    def test_equal_manifests_match_without_changes(self) -> None:
        """Ignore dictionary insertion order and retained metadata fields."""

        saved = self._manifest(
            **{"b.py": self._record("b"), "a.py": self._record("a")}
        )
        current = self._manifest(
            **{"a.py": {**self._record("a"), "extra": "ignored"},
               "b.py": self._record("b")}
        )
        saved_before = deepcopy(saved)
        current_before = deepcopy(current)
        self.assertEqual(
            repository.compare_repository_manifests(saved, current),
            {"matches": True, "added": [], "removed": [],
             "modified": []},
        )
        self.assertEqual(saved, saved_before)
        self.assertEqual(current, current_before)

    def test_new_baseline_lists_all_current_files_as_added(self) -> None:
        """Treat None as missing baseline, even for an empty manifest."""

        for files, expected in (
            ({"b.py": self._record(), "a.py": self._record()},
             ["a.py", "b.py"]),
            ({}, []),
        ):
            with self.subTest(files=files):
                self.assertEqual(
                    repository.compare_repository_manifests(
                        None, self._manifest(**files)
                    ),
                    {"matches": False, "added": expected,
                     "removed": [], "modified": []},
                )

    def test_empty_saved_and_current_manifests_match(self) -> None:
        """Distinguish an existing empty baseline from a missing one."""

        empty = self._manifest()
        self.assertTrue(
            repository.compare_repository_manifests(
                empty, empty
            )["matches"]
        )

    def test_added_removed_and_modified_paths_are_sorted(self) -> None:
        """Separate and sort each kind of difference deterministically."""

        saved = self._manifest(**{
            "z-removed.py": self._record(),
            "b-removed.py": self._record(),
            "unchanged.py": self._record(),
            "a-modified.py": self._record("a"),
            "z-modified.py": self._record("a"),
        })
        current = self._manifest(**{
            "y-added.py": self._record(),
            "a-added.py": self._record(),
            "unchanged.py": self._record(),
            "a-modified.py": self._record("c"),
            "z-modified.py": self._record("a", size=3),
        })
        self.assertEqual(
            repository.compare_repository_manifests(saved, current),
            {
                "matches": False,
                "added": ["a-added.py", "y-added.py"],
                "removed": ["b-removed.py", "z-removed.py"],
                "modified": ["a-modified.py", "z-modified.py"],
            },
        )

    def test_size_and_digest_each_participate_in_comparison(self) -> None:
        """Mark a record modified when either normalized field differs."""

        initial = self._manifest(**{"main.py": self._record()})
        variants = (self._record(size=3), self._record("b"))
        for record in variants:
            with self.subTest(record=record):
                result = repository.compare_repository_manifests(
                    initial, self._manifest(**{"main.py": record})
                )
                self.assertFalse(result["matches"])
                self.assertEqual(result["modified"], ["main.py"])

    def test_invalid_versions_and_file_mappings(self) -> None:
        """Reject unsupported versions and absent or malformed mappings."""

        invalid = (
            {},
            {"format_version": 2, "files": {}},
            {"format_version": "1", "files": {}},
            {"format_version": 1},
            {"format_version": 1, "files": []},
            {"format_version": 1, "files": None},
        )
        valid = self._manifest()
        for value in invalid:
            for saved in (False, True):
                with self.subTest(value=value, saved=saved):
                    with self.assertRaises(ValueError):
                        if saved:
                            repository.compare_repository_manifests(
                                value, valid
                            )
                        else:
                            repository.compare_repository_manifests(
                                valid, value
                            )

    def test_invalid_file_record_structure(self) -> None:
        """Require string keys, dict records, exact sizes, and text hashes."""

        invalid_files = (
            {7: self._record()},
            {"a.py": []},
            {"a.py": None},
            {"a.py": {}},
            {"a.py": {"size_bytes": True, "sha256": "a" * 64}},
            {"a.py": {"size_bytes": 2.0, "sha256": "a" * 64}},
            {"a.py": {"size_bytes": 2, "sha256": None}},
            {"a.py": {"size_bytes": 2, "sha256": 3}},
        )
        for files in invalid_files:
            with self.subTest(files=files):
                with self.assertRaises(ValueError):
                    repository.compare_repository_manifests(
                        self._manifest(),
                        {"format_version": 1, "files": files},
                    )


    def test_manifest_rejects_invalid_paths_sizes_and_digests(self) -> None:
        """Enforce the existing version-one manifest field contract."""

        invalid = (
            ("", self._record()),
            ("/absolute.py", self._record()),
            ("../outside.py", self._record()),
            ("src/../file.py", self._record()),
            ("src//file.py", self._record()),
            ("src/./file.py", self._record()),
            ("src\\file.py", self._record()),
            ("C:/file.py", self._record()),
            ("valid.py", self._record(size=-1)),
            ("valid.py", {"size_bytes": 1, "sha256": "bad"}),
            ("valid.py", {"size_bytes": 1, "sha256": "g" * 64}),
        )
        for path, record in invalid:
            with self.subTest(path=path, record=record):
                with self.assertRaises(ValueError):
                    repository.compare_repository_manifests(
                        self._manifest(),
                        {"format_version": 1, "files": {path: record}},
                    )

    def test_uppercase_sha256_is_equivalent_to_lowercase(self) -> None:
        """Normalize valid hexadecimal digests for comparison."""

        saved = self._manifest(**{"main.py": self._record("a")})
        current = self._manifest(**{"main.py": self._record("A")})
        self.assertTrue(repository.compare_repository_manifests(
            saved, current
        )["matches"])

    def test_boolean_manifest_version_is_invalid(self) -> None:
        """Do not accept True as integer format version one."""

        with self.assertRaises(ValueError):
            repository.compare_repository_manifests(
                self._manifest(), {"format_version": True, "files": {}}
            )


if __name__ == "__main__":
    unittest.main()
