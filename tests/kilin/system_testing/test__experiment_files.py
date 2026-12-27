"""Test the names of an experiment's files."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.system_testing import _experiment_files
from kilin.system_testing._experiment_files import ExperimentFiles


class TestExperimentFiles(unittest.TestCase):

    def test_names_are_those_of_the_existing_suites(self):
        # Suites and their Git rules have files with these names, so a change
        # here would lose them.
        folder = Path("suite") / "workspaces"
        files = ExperimentFiles(folder, "010_first")
        self.assertEqual(vars(files), {
            "name": "010_first",
            "recipe": folder / "010_first_generator.ipynb",
            "fixtures": folder / "010_first_fixtures",
            "original": folder / "010_first_original",
            "receipt": folder / "010_first_reference.json",
            "certificate": folder / "010_first_baseline.json",
            "replay": folder / "010_first_replay",
            "comparison": folder / "010_first_comparison.json",
            "report": folder / "010_first_comparison.md",
            "analysis": folder / "010_first_analysis.md",
            "notebooks": {"comparison": folder / "010_first.ipynb",
                          "answers": folder / "010_first_answers.ipynb"},
        })
        self.assertEqual(_experiment_files.BATCH_SUMMARY,
                         ("_batch_summary.json", "_batch_summary.md"))
        self.assertEqual(_experiment_files.SUITE_SUMMARY,
                         ("_suite_summary.json", "_suite_summary.md"))
        self.assertEqual(_experiment_files.REPLAY_ARCHIVE, "_replay_archive")

    def test_files_are_found_from_the_reference(self):
        folder = Path("workspaces")
        for original, name in (("010_first_original", "010_first"),
                               ("my_project", "my_project"),
                               ("a_original_original", "a_original")):
            with self.subTest(original=original):
                files = ExperimentFiles.beside(folder / original)
                self.assertEqual(files.name, name)
                self.assertEqual(files.replay, folder / f"{name}_replay")

    def test_references_of_a_folder_are_sorted_by_their_names(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            self.assertEqual(_experiment_files.references(folder), {})
            for entry in ("020_b_original", "010_a_original", "010_a_replay",
                          "030_c_original_old"):
                (folder / entry).mkdir()
            found = _experiment_files.references(folder)
        self.assertEqual(list(found.items()), [
            ("010_a", folder / "010_a_original"),
            ("020_b", folder / "020_b_original")])
        self.assertEqual(_experiment_files.references(folder), {})


if __name__ == "__main__":
    unittest.main()
