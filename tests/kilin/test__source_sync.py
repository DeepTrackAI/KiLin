"""Check how a change of the documents on the disk is noticed.

A snapshot holds what the system says about each file. The contents are
compared by their hash, before they are used as evidence.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin._source_sync import (
    SourceSnapshot, capture_snapshot, verify_content,
)
from kilin.source_views import SourceViewConflict


class _Documents(unittest.TestCase):
    """A project with two documents."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.project = kilin.initialize_project(self.folder / "p", "code")
        self.names = ("alpha.md", "beta.md")
        for name in self.names:
            self.write(name, f"Text of {name}\n")

    def write(self, name: str, text: str) -> Path:
        path = self.project.source / name
        path.write_text(text, encoding="utf-8")
        return path

    def replace_secretly(self, name: str) -> None:
        """Change a letter, and set the time of the file back."""

        path = self.project.source / name
        status, text = path.stat(), path.read_text(encoding="utf-8")
        self.write(name, text.replace("Text", "Tent"))
        os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))
        self.assertEqual((path.stat().st_size, path.stat().st_mtime_ns),
                         (status.st_size, status.st_mtime_ns))


class TestSnapshot(_Documents):

    def test_files_are_in_order_and_an_unchanged_project_is_equal(self):
        snapshot = capture_snapshot(self.project, ("beta.md", "alpha.md"))
        self.assertEqual(snapshot.names, self.names)
        self.assertEqual(snapshot, capture_snapshot(self.project, self.names))

    def test_each_change_makes_another_snapshot(self) -> None:
        before = capture_snapshot(self.project, self.names)
        self.assertNotEqual(before, capture_snapshot(
            self.project, ("alpha.md",),
        ))
        settings = replace(self.project.profile, max_tokens=650)
        self.assertNotEqual(before, capture_snapshot(
            replace(self.project, profile=settings), self.names,
        ))
        self.write("alpha.md", "Another and longer text\n")
        self.assertNotEqual(before, capture_snapshot(
            self.project, self.names,
        ))

    @unittest.skipIf(os.name == "nt", "Windows has no time of the change.")
    def test_a_change_is_seen_when_size_and_time_are_the_same(self) -> None:
        before = capture_snapshot(self.project, self.names)
        self.assertTrue(before.reliable)
        self.replace_secretly("alpha.md")
        self.assertNotEqual(before, capture_snapshot(
            self.project, self.names,
        ))

    def test_unusable_stamps_are_not_trusted(self) -> None:
        good = (1, 7, 20, 0, 0)
        for system, folder, stamp, reliable in (
            ("posix", (1, 2), good, True), ("nt", (1, 2), good, False),
            ("posix", (1, 0), good, False),
            ("posix", (1, 2), (1, 0, 20, 0, 0), False),
            ("posix", (1, 2), (1, 7, 20, -1, 0), False),
            ("posix", (1, 2), (1, 7, 20, 0, -1), False),
        ):
            snapshot = SourceSnapshot(self.folder, folder, (
                ("alpha.md", good), ("beta.md", stamp),
            ), ())
            with self.subTest(system=system, folder=folder, stamp=stamp), \
                    patch("kilin._source_sync.os.name", system):
                self.assertIs(snapshot.reliable, reliable)

    def test_what_is_no_document_is_refused(self) -> None:
        (self.project.source / "folder").mkdir()
        for names in (("missing.md",), ("folder",), ("../profile.ini",),
                      ("alpha.md", "alpha.md")):
            with self.subTest(names=names), \
                    self.assertRaises(SourceViewConflict):
                capture_snapshot(self.project, names)

    def test_a_missing_folder_is_refused(self) -> None:
        self.project.source.rename(self.folder / "elsewhere")
        with self.assertRaisesRegex(SourceViewConflict, "please retry"):
            capture_snapshot(self.project, self.names)


class TestVerifyContent(_Documents):

    def setUp(self) -> None:
        super().setUp()
        self.snapshot = capture_snapshot(self.project, self.names)
        self.index = {"files": {
            name: {"sha256": sha256(
                (self.project.source / name).read_bytes()
            ).hexdigest()}
            for name in self.names
        }}

    def verify(self, *names: str) -> None:
        verify_content(self.project, self.snapshot, self.index, names)

    def test_only_the_named_files_are_compared(self) -> None:
        self.write("beta.md", "Changed\n")
        self.verify("alpha.md", "alpha.md")
        with self.assertRaisesRegex(SourceViewConflict, "changed: beta.md"):
            self.verify("alpha.md", "beta.md")

    def test_a_change_with_the_same_size_and_time_is_noticed(self) -> None:
        self.replace_secretly("alpha.md")
        with self.assertRaisesRegex(SourceViewConflict, "changed: alpha.md"):
            self.verify("alpha.md")

    def test_a_file_outside_the_snapshot_or_the_index_is_refused(self):
        self.write("gamma.md", "New\n")
        self.index["files"]["gamma.md"] = {"sha256": sha256(
            b"New\n",
        ).hexdigest()}
        with self.assertRaisesRegex(SourceViewConflict, "unavailable"):
            self.verify("gamma.md")
        del self.index["files"]["beta.md"]
        with self.assertRaisesRegex(SourceViewConflict, "unavailable"):
            self.verify("beta.md")

    def test_a_file_that_became_a_link_is_refused(self) -> None:
        path = self.project.source / "alpha.md"
        copy = self.folder / "copy.md"
        path.rename(copy)
        try:
            path.symlink_to(copy)
        except OSError:
            self.skipTest("Links cannot be made here.")
        with self.assertRaisesRegex(SourceViewConflict, "unavailable"):
            self.verify("alpha.md")

    def test_a_file_that_cannot_be_read_is_refused(self) -> None:
        with patch.object(Path, "open", side_effect=PermissionError(13, "")):
            with self.assertRaisesRegex(SourceViewConflict, "Cannot verify"):
                self.verify("alpha.md")


if __name__ == "__main__":
    unittest.main()
