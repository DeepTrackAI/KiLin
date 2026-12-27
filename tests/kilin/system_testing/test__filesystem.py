"""Test how the files of a workspace are listed and identified."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from hashlib import file_digest, sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing import _filesystem


class TestFileIdentity(unittest.TestCase):

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "source.txt"
        self.path.write_bytes(b"Some text\n" * 200_000)

    def test_size_and_hash_belong_to_the_whole_file(self):
        self.assertEqual(
            _filesystem.file_identity(self.path, "sources/source.txt"),
            {"size_bytes": 2_000_000,
             "sha256": sha256(self.path.read_bytes()).hexdigest()})

    def test_file_that_changes_meanwhile_is_refused(self):
        def digest(stream, name):
            result = file_digest(stream, name)
            with self.path.open("ab") as other:
                other.write(b"More")
            return result

        with patch.object(_filesystem, "file_digest", digest), (
                self.assertRaisesRegex(
                    ValueError, "File changed: sources/source.txt")):
            _filesystem.file_identity(self.path, "sources/source.txt")

    def test_missing_file_is_an_error_of_the_system(self):
        with self.assertRaises(FileNotFoundError):
            _filesystem.file_identity(self.path.with_name("other"), "other")


class TestRaiseError(unittest.TestCase):

    def test_walk_stops_at_a_folder_that_cannot_be_read(self):
        with TemporaryDirectory() as name:
            missing = Path(name) / "missing"
            self.assertEqual(list(os.walk(missing)), [])
            with self.assertRaises(FileNotFoundError):
                list(os.walk(missing, onerror=_filesystem.raise_error))
            with self.assertRaises(FileNotFoundError):
                list(missing.walk(on_error=_filesystem.raise_error))


if __name__ == "__main__":
    unittest.main()
