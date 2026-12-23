"""Check that every shipped tool repeats with the same seed.

The tools get one question each, twice, in processes of their own with another
hash seed of Python (see ``_repeated_run``). The same question, sources,
settings and seed have to give the same model calls, answer and files. This
finds what reading the code does not, such as an order that comes from a set.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from kilin.tools import registered_tools

_ROOT = Path(__file__).resolve().parents[3]
_SEED = 7


class TestRepeatedTools(unittest.TestCase):
    """Compare two complete runs of all shipped tools."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run all tools in two processes at the same time."""

        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        running = []
        for number in (1, 2):
            folder = Path(temporary.name).resolve() / str(number)
            folder.mkdir()
            running.append(subprocess.Popen(
                [sys.executable, "-m", "tests.kilin.tools._repeated_run",
                 str(folder), str(_SEED)],
                cwd=_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8",
                env={**os.environ, "PYTHONHASHSEED": str(number),
                     "PYTHONIOENCODING": "utf-8"},
            ))
        cls.runs = []
        for process in running:
            output, errors = process.communicate(timeout=300)
            if process.returncode:
                raise AssertionError(f"A run of the tools failed:\n{errors}")
            cls.runs.append(json.loads(output.splitlines()[-1]))

    def test_each_question_reaches_its_tool(self) -> None:
        """Leave no shipped tool out, and accept no other answer."""

        shipped = {
            name for name, tool in registered_tools().items()
            if tool.run.__module__.startswith("kilin.tools.")
        }
        self.assertEqual(set(self.runs[0]), shipped)
        self.assertEqual(
            {name: run["tool"] for name, run in self.runs[0].items()},
            {name: name for name in shipped},
        )

    def test_same_seed_gives_the_same_calls_answers_and_files(self) -> None:
        """Compare part by part, so a failure names the tool and the part."""

        first, second = self.runs
        for name in first:
            for part in ("calls", "answer", "random_choices", "files"):
                with self.subTest(tool=name, part=part):
                    self.assertEqual(first[name][part], second[name][part])

    def test_seed_of_the_turn_reaches_every_random_choice(self) -> None:
        """Let sampled calls count on from it, and tools draw from it."""

        sampled = 0
        for name, run in self.runs[0].items():
            seeds = [c["seed"] for c in run["calls"] if c["sampled"]]
            sampled += len(seeds)
            with self.subTest(tool=name):
                self.assertEqual(
                    seeds, list(range(_SEED, _SEED + len(seeds))),
                )
        self.assertGreater(sampled, 20)
        self.assertEqual(
            [name for name, run in self.runs[0].items()
             if run["random_choices"]], ["assistant_guide"],
        )


if __name__ == "__main__":
    unittest.main()
