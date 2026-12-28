"""Verify how the file of a suite is found and read."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from kilin.system_testing import (
    InvalidRecordingError, ValidationIssue, ValidationReport,
)
from kilin.system_testing.recorded_contracts import AnswerRules
from kilin.system_testing.source_contracts import SourceRules
from kilin.system_testing.suite import Suite, load_suite

RULES = '''"""Rules of a small suite."""

from pathlib import Path

from kilin.system_testing.baseline import Baseline
from kilin.system_testing.source_contracts import SourceRules
from kilin.system_testing.suite import Suite

SUITE = Suite(
    Path(__file__).parent,
    sources={"020_papers": SourceRules(1)},
    baseline=Baseline("0.1.0", "1" * 40, ("020_papers",)),
)
'''


class TestSuite(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root / "workspaces").mkdir()

    def test_rules_are_read_from_either_folder(self):
        (self.root / "suite.py").write_text(RULES, encoding="utf-8")
        modules = set(sys.modules)
        for folder in (self.root, str(self.root),
                       self.root / "workspaces"):
            with self.subTest(folder=folder):
                suite = load_suite(folder)
                self.assertEqual(suite.root, self.root)
                self.assertEqual(suite.workspaces, self.root / "workspaces")
                self.assertEqual(set(suite.sources), {"020_papers"})
                self.assertEqual(suite.baseline.version, "0.1.0")
        # Another suite can be loaded in the same process.
        self.assertEqual(set(sys.modules), modules)

    def test_file_is_read_again(self):
        path = self.root / "suite.py"
        path.write_text(RULES, encoding="utf-8")
        load_suite(self.root)
        path.write_text(RULES.replace("020_papers", "030_longer_name"),
                        encoding="utf-8")
        self.assertEqual(set(load_suite(self.root).sources),
                         {"030_longer_name"})

    def test_suite_without_rules(self):
        suite = load_suite(self.root)
        self.assertEqual((suite.sources, suite.answers, suite.baseline,
                          suite.plugins), ({}, {}, None, ()))
        self.assertEqual(suite.check_source_recording("010_hello", None), [])
        self.assertEqual(suite.check_recorded_contracts(
            "010_hello", None, None)["status"], "not_run")

    def test_wrong_folder_and_wrong_file(self):
        with self.assertRaisesRegex(ValueError, "No folder of a test suite"):
            load_suite(self.root / "elsewhere")
        path = self.root / "suite.py"
        for text in ("", "SUITE = None\n"):
            path.write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No SUITE in"):
                load_suite(self.root)

    def test_root_does_not_depend_on_the_working_directory(self):
        before = Path.cwd()
        self.addCleanup(os.chdir, before)
        os.chdir(self.root)
        suite = Suite(".")
        os.chdir(before)
        self.assertEqual(suite.root, self.root)

    def test_recipes_are_found_by_their_name(self):
        for name in ("020_papers_generator.ipynb", "notes.ipynb",
                     "010_hello_generator.ipynb", "010_hello_replay.ipynb"):
            (self.root / "workspaces" / name).write_text("{}")
        self.assertEqual(list(Suite(self.root).recipes()),
                         ["010_hello", "020_papers"])

    def test_rules_apply_to_their_experiment_only(self):
        report = ValidationReport(self.root, (
            ValidationIssue("fixture.invalid", "Invalid."),), (), 0, (), ())
        suite = Suite(self.root, sources={"010_hello": SourceRules(1)},
                      answers={"010_hello": AnswerRules()})
        for stem, strict, status in (("010_hello", True, "failed"),
                                     ("010_hello", False, "review"),
                                     ("020_papers", True, "not_run")):
            with self.subTest(stem=stem, strict=strict):
                row = suite.check_recorded_contracts(
                    stem, report, self.root, strict=strict)
                self.assertEqual((row["experiment"], row["status"]),
                                 (stem, status))
                self.assertEqual("fixture.invalid" in str(row["error"]),
                                 status != "not_run")
        with self.assertRaises(InvalidRecordingError):
            suite.check_source_recording("010_hello", report)
        self.assertEqual(suite.check_source_recording("020_papers", report),
                         [])


if __name__ == "__main__":
    unittest.main()
