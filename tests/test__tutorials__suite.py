"""Run the tutorial on system tests, and the suite that it makes.

The suite runs in a process of its own, as with Jupyter, because it needs
private settings and plugins. Only the models are replaced; see
``_tutorial_suite_run.py``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing.check import check_suite
from kilin.system_testing.suite import load_suite

from tests._tutorial_support import (
    ROOT, TutorialRun, run_tutorial, tutorial_root,
)


EXAMPLE = "examples/system_tests"
PROJECT_TYPE = (
    "tutorials/data/210_220_llm_plugins/project_types/"
    "tutorial-research-notes.json"
)


def _without_jupyter(command: list[str], **options: object) -> object:
    """Run a notebook with the stand-ins, and any other command as it is.

    Parameters
    ----------
    command: list[str]
        Command of the tutorial, or of KíLín.
    **options: object
        Options of ``subprocess.run()``.

    Returns
    -------
    object
        Result of the command.

    """

    if command[1:4] == ["-m", "jupyter", "execute"]:
        path = os.pathsep.join(
            filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))),
        )
        command = [
            sys.executable, "-m", "tests._tutorial_suite_run", command[-1],
        ]
        options["env"] = {
            **os.environ, "PYTHONPATH": path, "PYTHONIOENCODING": "utf-8",
        }
    return _RUN(command, **options)


_RUN = subprocess.run


class TestSuiteTutorial(unittest.TestCase):
    def setUp(self) -> None:
        """Make a small checkout with the example and the project type."""

        self.root = tutorial_root(
            self.enterContext(TemporaryDirectory()), EXAMPLE, PROJECT_TYPE,
        )

    def _run(self, **changes: str) -> TutorialRun:
        """Run the tutorial, with other values for some of its variables."""

        with patch("subprocess.run", side_effect=_without_jupyter):
            return run_tutorial(240, self.root, changes=changes)

    def test_the_suite_is_made_and_checked_without_a_model(self) -> None:
        run = self._run()

        for line in (
            "Blocked: Q01 used ['dye_b.md'].",
            "Not in GENERATOR_FIXTURES.md: | `030_two_dyes_fixtures/dye_a.md`",
            "Not in GENERATOR_FIXTURES.md: | `030_two_dyes_fixtures/dye_b.md`",
            "Errors: 0",
            "Changed input file: 030_two_dyes_fixtures/dye_a.md",
            'backend="torch"',
            'experiments=["030_two_dyes"]',
            "No answers were recorded; set RUN_SUITE = True.",
            "Experiments: 010_first_chat, 020_lab_notes, 030_two_dyes",
        ):
            with self.subTest(line=line):
                self.assertIn(line, run.output)
        folder = run.names["suite_folder"]
        found = check_suite(load_suite(folder))
        self.assertEqual((found.errors, found.notes), ((), ()))
        self.assertFalse(list(folder.glob("workspaces/*_original")))
        for path in (ROOT / EXAMPLE).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                name = path.relative_to(ROOT)
                with self.subTest(unchanged=name.as_posix()):
                    self.assertEqual(
                        (self.root / name).read_bytes(), path.read_bytes(),
                    )

    def test_a_changed_project_type_shows_in_the_transcript(self) -> None:
        run = self._run(RUN_SUITE="True")

        folder = run.names["suite_folder"]
        self.assertIn("Status: completed", run.output)
        self.assertIn("REVIEW: Q02: no note names a microscope.", run.output)
        self.assertIn(
            "030_two_dyes recorded contracts: verified", run.output,
        )
        # The second run has kept the reference, and replayed it once more.
        self.assertEqual(
            len(list((folder / "_replay_archive").iterdir())), 1,
        )
        page = (folder / "transcripts/030_two_dyes.md").read_text(
            encoding="utf-8",
        )
        self.assertIn("3 turns: 0 same, 3 different answers", page)
        self.assertIn("'Answer in one short sentence.'", page)
        self.assertEqual(page.count("⚠️ different · Prompts"), 3)
        self.assertIn("| **Answer ≠** | It took <del>", page)

    def test_each_run_has_a_folder_of_its_own(self) -> None:
        for number in ("", "_2"):
            self.assertEqual(
                Path(self._run().names["suite_folder"]).name,
                f"tutorial_240_system_tests{number}",
            )


if __name__ == "__main__":
    unittest.main()
