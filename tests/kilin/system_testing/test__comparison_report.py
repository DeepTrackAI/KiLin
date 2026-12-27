"""Test the writer of all report files."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing._comparison_report import write_artifacts


class TestWriteArtifacts(unittest.TestCase):
    """All destinations are checked before the first file is written."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.first, self.second = (self.root / name
                                   for name in ("report.json", "report.md"))

    def test_texts_are_written_with_the_same_line_ends_everywhere(self):
        write_artifacts({self.first: "{}\n", self.second: "KíLín\n\nEnd"},
                        overwrite=False)
        self.assertEqual(self.first.read_bytes(), b"{}\n")
        self.assertEqual(self.second.read_bytes(),
                         "KíLín\n\nEnd".encode("utf-8"))
        self.assertEqual(sorted(self.root.iterdir()),
                         [self.first, self.second])

    def test_existing_files_are_replaced_only_on_request(self):
        self.second.write_text("Mine", encoding="utf-8")
        contents = {self.first: "One", self.second: "Two"}
        with self.assertRaisesRegex(FileExistsError, "report.md"):
            write_artifacts(contents, overwrite=False)
        self.assertFalse(self.first.exists())
        self.assertEqual(self.second.read_text(encoding="utf-8"), "Mine")
        write_artifacts(contents, overwrite=True)
        self.assertEqual([path.read_text(encoding="utf-8")
                          for path in contents], ["One", "Two"])

    def test_links_and_folders_are_refused_in_both_cases(self):
        self.second.mkdir()
        contents = {self.first: "One", self.second: "Two"}
        for overwrite in (False, True):
            with self.subTest(overwrite=overwrite), self.assertRaisesRegex(
                    ValueError, "Not a regular file: .*report.md"):
                write_artifacts(contents, overwrite=overwrite)
        self.second.rmdir()
        self.second.write_text("Mine", encoding="utf-8")
        with patch.object(Path, "is_symlink", autospec=True,
                          side_effect=lambda path: path == self.second), (
                self.assertRaisesRegex(ValueError, "Not a regular file")):
            write_artifacts(contents, overwrite=True)
        self.assertEqual(list(self.root.iterdir()), [self.second])
        self.assertEqual(self.second.read_text(encoding="utf-8"), "Mine")

    def test_file_that_appears_after_the_check_stays(self):
        self.first.write_text("Mine", encoding="utf-8")
        with patch.object(Path, "exists", return_value=False), (
                self.assertRaises(FileExistsError)):
            write_artifacts({self.first: "Other"}, overwrite=False)
        self.assertEqual(self.first.read_text(encoding="utf-8"), "Mine")
        self.assertEqual(list(self.root.iterdir()), [self.first])


if __name__ == "__main__":
    unittest.main()
