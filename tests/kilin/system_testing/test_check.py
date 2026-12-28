"""Verify the check of recipes and input files that precedes a run."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.system_testing.baseline import Baseline
from kilin.system_testing.check import check_suite, main
from kilin.system_testing.source_contracts import SourceRules
from kilin.system_testing.suite import Suite

STEM, OTHER = "010_hello", "020_papers"


class TestCheck(unittest.TestCase):

    def setUp(self):
        """Create a suite of two experiments with listed input files."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.workspaces = self.root / "workspaces"
        self._recipe(STEM, 'FILES = Path("010_hello_fixtures")')
        self._recipe(OTHER, "answer = 1")
        self._input(f"{STEM}_fixtures/note.md", "The boat is blue.")
        self._input(f"{STEM}_fixtures/data/one.csv", "a,b\n1,2\n")
        self._input(f"{OTHER}_fixtures/note.md", "The boat is blue.")
        self.origins = {f"{OTHER}_fixtures/note.md":
                        f"Copy of `{STEM}_fixtures/note.md`"}
        self._list()

    def _recipe(self, stem, *sources, **changes):
        self.workspaces.mkdir(exist_ok=True)
        cells = [{"cell_type": "markdown", "id": "title",
                  "source": [f"# {stem}"]}]
        cells += [{"cell_type": "code", "id": f"cell-{number}",
                   "source": source.splitlines(True), "outputs": [],
                   "execution_count": None, **changes}
                  for number, source in enumerate(sources)]
        (self.workspaces / f"{stem}_generator.ipynb").write_text(json.dumps({
            "nbformat": 4, "cells": cells}), encoding="utf-8")

    def _input(self, name, text):
        path = self.workspaces / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _list(self):
        """Write the list for the input files as they are now."""
        rows = [f"| `{path.relative_to(self.workspaces).as_posix()}` | "
                + self.origins.get(
                    path.relative_to(self.workspaces).as_posix(), "Invented")
                + f" | `{sha256(path.read_bytes()).hexdigest()}` |"
                for path in sorted(self.workspaces.glob("*_fixtures/**/*"))
                if path.is_file()]
        (self.workspaces / "GENERATOR_FIXTURES.md").write_text("\n".join([
            "# Input files", "", "| File | Origin | SHA-256 |",
            "| --- | --- | --- |", *rows]), encoding="utf-8")

    def _errors(self, *experiments):
        return list(check_suite(Suite(self.root),
                                experiments or None).errors)

    def test_suite_in_order(self):
        self.assertEqual(check_suite(Suite(self.root)).errors, ())
        self.assertEqual(check_suite(Suite(self.root)).notes, ())

    def test_code_that_does_not_compile_is_located(self):
        self._recipe(STEM, "x = 1", "y = 1\nz = (")
        self.assertEqual(len(self._errors()), 1)
        self.assertIn("010_hello_generator.ipynb, cell 3, line 2",
                      self._errors()[0])
        # Another experiment can be run in the meantime.
        self.assertEqual(self._errors(OTHER), [])

    def test_unreadable_and_foreign_notebooks(self):
        path = self.workspaces / f"{STEM}_generator.ipynb"
        for text in ("{", "[]", '{"nbformat": 4}',
                     '{"nbformat": 4, "cells": [{}]}'):
            path.write_text(text, encoding="utf-8")
            self.assertIn("is no readable notebook", self._errors()[0])
        path.write_text('{"nbformat": 3, "cells": []}', encoding="utf-8")
        self.assertIn("has the notebook format 3", self._errors()[0])

    def test_two_cells_with_one_id(self):
        self._recipe(STEM, "x = 1", "y = 2", id="same")
        self.assertIn("two cells with the same id", self._errors()[0])

    def test_saved_outputs_are_only_noted(self):
        self._recipe(STEM, "print(1)", execution_count=1)
        found = check_suite(Suite(self.root))
        self.assertEqual(found.errors, ())
        self.assertEqual(found.notes, (
            "010_hello_generator.ipynb was saved with outputs.",))

    def test_input_files_of_another_experiment(self):
        self._recipe(OTHER, 'FILES = Path("010_hello_fixtures")')
        self.assertEqual(self._errors(), [
            "020_papers_generator.ipynb names the input files of another "
            "experiment: 010_hello_fixtures"])

    def test_changed_missing_and_new_input_files(self):
        name = f"{STEM}_fixtures/note.md"
        self._input(name, "The boat is red.")
        self._input(f"{STEM}_fixtures/new.md", "New.")
        (self.workspaces / f"{STEM}_fixtures/data/one.csv").unlink()
        errors = self._errors()
        self.assertEqual(errors[0], "Missing input file: "
                                    "010_hello_fixtures/data/one.csv")
        # The line can be copied into the list.
        self.assertIn("| `010_hello_fixtures/new.md` | … | `"
                      + sha256(b"New.").hexdigest() + "` |", errors[1])
        self.assertEqual(errors[2:], [f"Changed input file: {name}"])
        self.assertEqual(self._errors(OTHER), [])

    def test_files_that_belong_to_no_input_are_ignored(self):
        for name in ("__pycache__/x.pyc", ".DS_Store", "data/._one.csv",
                     "x.pyc"):
            self._input(f"{STEM}_fixtures/{name}", "noise")
        self.assertEqual(self._errors(), [])

    def test_copies_stay_the_same(self):
        self._input(f"{STEM}_fixtures/note.md", "The boat is red.")
        self._list()
        self.assertEqual(self._errors(), [
            f"{OTHER}_fixtures/note.md is no copy of "
            f"{STEM}_fixtures/note.md."])

    def test_file_that_is_listed_twice(self):
        path = self.workspaces / "GENERATOR_FIXTURES.md"
        path.write_text(path.read_text(encoding="utf-8") + "\n"
                        + path.read_text(encoding="utf-8"), encoding="utf-8")
        self.assertIn("lists 010_hello_fixtures/data/one.csv twice",
                      self._errors()[0])

    def test_suite_without_a_list(self):
        (self.workspaces / "GENERATOR_FIXTURES.md").unlink()
        self._input(f"{STEM}_fixtures/note.md", "The boat is red.")
        self.assertEqual(self._errors(), [])

    def test_rules_for_experiments_that_do_not_exist(self):
        suite = Suite(self.root, sources={"030_paper": SourceRules(1)},
                      baseline=Baseline("0.1.0", "1" * 40, (STEM, "040_no")),
                      plugins=(self.root / "plugins" / "tool",))
        errors = check_suite(suite).errors
        self.assertEqual(len(errors), 3)
        self.assertIn("no experiment 040_no, but the baseline", errors[0])
        self.assertIn("no experiment 030_paper, but a rule", errors[1])
        self.assertIn("Missing plugin", errors[2])

    def test_command(self):
        def command(*arguments):
            with redirect_stdout(StringIO()) as output:
                status = main(["--suite", str(self.root), *arguments])
            return status, output.getvalue()

        self.assertEqual(command(), (
            0, "2 recipes and their input files are in order.\n"))
        self._recipe(STEM, "x = (")
        status, text = command()
        self.assertEqual(status, 1)
        self.assertIn("Error: 010_hello_generator.ipynb, cell 2", text)
        self.assertEqual(command(OTHER), (
            0, "1 recipe and its input files are in order.\n"))
        with redirect_stderr(StringIO()) as output:
            with self.assertRaises(SystemExit):
                main(["--suite", str(self.root), "030_paper"])
        self.assertIn("unknown experiments: 030_paper", output.getvalue())


if __name__ == "__main__":
    unittest.main()
