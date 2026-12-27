"""Run the tutorial on custom tools, and check what it shows.

The registered report tool, its checks and the example tool run for real; only
the model is replaced. Tutorials 210 and 220 have their own tests in
``test__llm_plugin_tutorials.py``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import kilin

from tests._tutorial_support import (
    ROOT, run_tutorial, tutorial_root, writing_llm,
)


PAPER = "tests/fixtures/pdfs/patil25deep.pdf"


class TestCustomToolTutorial(unittest.TestCase):
    def setUp(self) -> None:
        """Make a small checkout with the paper and the example tool."""

        self.root = tutorial_root(
            self.enterContext(TemporaryDirectory()),
            PAPER, "examples/plugins/tools/word_count",
        )

    def test_the_report_and_the_word_count(self) -> None:
        names = run_tutorial(190, self.root).names

        original = (ROOT / PAPER).read_bytes()
        project = names["project"]
        result = names["result"]
        self.assertTrue(result.summary["valid"])
        self.assertEqual(result.summary["template"], "lab_summary")
        saved = project.root / result.summary["saved"]
        self.assertEqual(saved.parent, project.root / "outputs")
        self.assertEqual((self.root / PAPER).read_bytes(), original)
        self.assertEqual(
            (project.source / Path(PAPER).name).read_bytes(), original,
        )
        self.assertEqual(
            (names["templates"] / "research_briefing.md").read_bytes(),
            names["briefing_file"].read_bytes(),
        )
        self.assertEqual(
            names["word_count_result"].summary["count"],
            len(saved.read_text(encoding="utf-8").split()),
        )

    def test_the_stand_in_host_gives_real_views(self) -> None:
        """Let empty restrictions and changed files fail closed."""

        names = run_tutorial(190, self.root).names

        original = (ROOT / PAPER).read_bytes()
        copied = names["project"].source / Path(PAPER).name
        member = Path(PAPER).name
        bind = names["bind_sources"]
        policy = kilin.SourcePolicy()
        services = bind(policy, kilin.SourceScope(
            "restricted", (Path(member),),
        ))
        self.assertEqual(services.view.targets, (Path(member),))
        self.assertTrue(services.chunks)
        self.assertEqual(services.read_bytes(Path(member)), original)
        empty = bind(policy, kilin.SourceScope("restricted"))
        self.assertEqual((empty.chunks, empty.files), ((), ()))
        with self.assertRaises(kilin.SourceViewConflict):
            empty.read_bytes(Path(member))
        with self.assertRaises(RuntimeError):
            services.rank("a question")
        copied.write_bytes(original + b"\n")
        with self.assertRaises(kilin.SourceViewConflict):
            services.validate()
        with self.assertRaises(kilin.SourceViewConflict):
            services.read_bytes(Path(member))
        self.assertEqual((self.root / PAPER).read_bytes(), original)

    def test_a_model_without_a_usable_report_does_not_stop_it(self) -> None:
        run = run_tutorial(
            190, self.root, changes={"RUN_REAL_MODEL": "True"},
            create_llm=writing_llm(lambda messages, seed: "I cannot do this."),
        )

        self.assertIn(
            "The tool did not save a report. Its explanation:", run.output,
        )
        self.assertIsNone(run.names["llm"]._runtime.model)
        self.assertIn(
            "whitespace-separated words.",
            run.names["word_count_result"].answer,
        )


if __name__ == "__main__":
    unittest.main()
