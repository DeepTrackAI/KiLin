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
import re
from tempfile import TemporaryDirectory
import unittest

import kilin

from tests._tutorial_support import (
    ROOT, notebook_cells, run_tutorial, tutorial_root, writing_llm,
)


PAPER = "tests/fixtures/pdfs/patil25deep.pdf"


class TestCustomToolTutorial(unittest.TestCase):
    def setUp(self) -> None:
        """Make a small checkout with the paper and the example tool."""

        self.root = tutorial_root(
            self.enterContext(TemporaryDirectory()),
            PAPER, "examples/plugins/tools/word_count",
            "examples/plugins/project_types/output-word-count.json",
        )

    def test_the_small_tool_comes_first(self) -> None:
        run = run_tutorial(190, self.root)

        self.assertLess(len(run.output), 20_000)
        small, report = run.output.split("title: Research Briefing")
        for line in (
            "Counted 10 words\nnote.md has 10 whitespace-separated words.\n"
            "Frequent words: the (4), trap (1), holds (1)\n",
            "Another path: Choose a Markdown output basename.",
            '"name": "word_count"',
        ):
            with self.subTest(line=line):
                self.assertIn(line, small)
        # What the text says about the stand-in context: no more is needed.
        self.assertEqual(
            set(vars(run.names["small_context"])), {"project_root", "done"},
        )
        self.assertIn("patil25deep_summary.md has ", report)
        self.assertEqual(report.count("\n- Lew, T. T. S."), 1)

    def test_the_cells_show_the_settings_of_the_package(self) -> None:
        package = (
            ROOT / "examples/plugins/tools/word_count/__init__.py"
        ).read_text(encoding="utf-8")
        cells = "\n".join(notebook_cells(190).values())
        for line in (
            "    top_words: int = 5\n",
            '    reject_unknown(where, data, ("top_words",))\n',
            'top_words=check_int(where, data, "top_words", 5, 1, 50)\n',
        ):
            with self.subTest(line=line):
                self.assertIn(line, package)
                self.assertIn(line, cells)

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

    def test_a_report_that_is_too_long_is_saved_with_a_warning(self) -> None:
        seeds = set()

        def write(messages: list[dict[str, str]], seed: int | None) -> str:
            """Write each section as long as it may be, in one sentence."""

            seeds.add(seed)
            system, prompt = (message["content"] for message in messages)
            if "\n\nWrite bullet notes with every fact" in prompt:
                number = re.search(r"(?m)^\[(\d+)\] ", prompt)[1]
                return f"- A plant has stress [{number}]"
            if "choose references" in system:
                return "1, 2, 3"
            limit = re.search(r"about \d+ words \(\d+-(\d+)\)", prompt)
            if limit is None:
                return "Plants show their stress early"
            return "Plants" + " grow" * (int(limit[1]) - 1) + " [1]."

        run = run_tutorial(
            190, self.root, changes={"RUN_REAL_MODEL": "True"},
            create_llm=writing_llm(write),
        )

        self.assertEqual(seeds, {42})
        self.assertRegex(
            run.output,
            r"The report has \d+ words in its sections; it may have at most "
            r"700\.\n\nSave the report despite these warnings\?\n\n"
            r"-> Save report anyway\n",
        )
        self.assertIn("\nvalid: False\nproblems: ['The report has", run.output)
        self.assertTrue(run.names["saved"].is_file())

    def test_notes_that_do_not_end_are_read_again_in_halves(self) -> None:
        """Refuse a list of notes that was cut off, as a session does."""

        read = []

        def write(messages: list[dict[str, str]], seed: int | None) -> str:
            """Go on without an end in the first reply to the second part."""

            prompt = messages[-1]["content"]
            if "\n\nWrite bullet notes with every fact" not in prompt:
                return "A short text [1]."
            number = re.search(r"(?m)^\[(\d+)\] ", prompt)[1]
            if "Below is part 2 of" in prompt:
                read.append(len(re.findall(r"(?m)^\[\d+\] ", prompt)))
            endless = len(read) == 1 and "Below is part 2 of" in prompt
            return f"- A plant has stress [{number}]\n" * (
                20_000 if endless else 1
            )

        run = run_tutorial(
            190, self.root, changes={"RUN_REAL_MODEL": "True"},
            create_llm=writing_llm(write),
        )

        self.assertEqual(run.names["llm"].settings.max_new_tokens, 4096)
        self.assertEqual(len(read), 3)
        self.assertEqual(read[0], read[1] + read[2])
        self.assertIn(
            "· Output limit reached; reading part 2 of 5 again in halves",
            run.output,
        )
        self.assertIn("\nvalid: ", run.output)


if __name__ == "__main__":
    unittest.main()
