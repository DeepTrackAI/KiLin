"""Test complete scans: what is listed, what is counted, what is saved."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from kilin._citation_text import cited_numbers
from kilin.tools import ToolRequest
from kilin.tools.scan_and_list import tool
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    run_context,
)


class TestScan(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare a project with 30 mentions in two files."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.context = run_context(
            [
                chunk("a", "\n".join(["MRI and EEG"] * 5), path="a.md"),
                chunk("b", "\n".join(["MRI"] * 25), path="b.md"),
            ],
            project_root=Path(temporary.name),
        )

    def _run(self, question='List every mention of "MRI".', **settings):
        """Scan for a question.

        Parameters
        ----------
        question: str, optional
            The question, with quoted terms.
        **settings
            Settings of the tool.

        Returns
        -------
        ToolResult
            The answer.

        """

        return tool.run(tool.ScanSettings(**settings),
                        ToolRequest(question, question), self.context)

    def test_list_without_somebody_to_ask(self) -> None:
        result = self._run(max_listed=28)
        self.assertEqual(result.summary["total_mentions"], 30)
        self.assertEqual((result.summary["listed"], len(result.evidence)),
                         (28, 28))
        self.assertIn("28. b.md", result.answer)
        self.assertLess(result.answer.index("- b.md: 25"),
                        result.answer.index("- a.md: 5"))
        self.assertIn("28 of 30", result.answer)
        message = self.context.done.call_args
        self.assertEqual(message.args, ("Found 30 mentions in 2 files",))

    def test_numbers_in_code_cite_nothing(self) -> None:
        source = replace(
            chunk("a", "low = rows[7]\nhigh = rows[8]", path="tide.py"),
            kind="python_function")
        self.context = run_context([source])
        answer = self._run('Where are "rows[7]" and "rows[8]" used?').answer
        self.assertIn("\n- `rows[7]`: 1\n- `rows[8]`: 1\n", answer)
        self.assertIn(": `low = rows[7]` [1]\n", answer)
        self.assertIn(": `high = rows[8]` [2]\n", answer)
        self.assertEqual(cited_numbers(answer), (1, 2))

    def test_only_the_spelling_of_the_question_is_counted(self) -> None:
        self.context = run_context([
            chunk("a", "The mill race.\nA mill-race.\nAnother mill race.")])
        for term, number, others in (
            ("mill-race", 1, "“mill race” (2)"),
            ("mill_race", 0, "“mill race” (2), “mill-race” (1)"),
        ):
            with self.subTest(term=term):
                result = self._run(f'How often is "{term}" mentioned?')
                self.assertEqual(result.summary["total_mentions"], number)
                self.assertEqual(len(result.evidence), number)
                self.assertIn(
                    f"\n\nOther spellings, not counted here: {others}.\n",
                    result.answer)
        self.assertEqual(result.summary["other_spellings"],
                         {"mill race": 2, "mill-race": 1})

    def test_long_list_is_offered_as_a_file(self) -> None:
        self.context.choose = Mock(return_value=1)
        self.assertEqual(self._run().summary["listed"], 20)
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.assertEqual((result.summary["listed"], result.evidence), (0, ()))
        saved = self.context.project_root / result.summary["saved"]
        self.assertEqual(saved.name, "mentions_mri.md")
        self.assertIn("30. b.md", saved.read_text(encoding="utf-8"))
        self.assertIn("- b.md: 25", result.answer)
        self.assertIn(result.summary["saved"], result.answer)
        self.assertNotIn("1. a.md", result.answer)

    def test_several_terms(self) -> None:
        result = self._run('List every "EEG" and "CT".')
        self.assertIn("- “EEG”: 5", result.answer)
        self.assertIn("- “CT”: 0", result.answer)
        self.assertNotIn("- b.md", result.answer)

    def test_no_mention(self) -> None:
        result = self._run('List every "CT" in a.md.')
        self.assertEqual(result.summary["total_mentions"], 0)
        self.assertEqual(result.evidence, ())
        self.assertIn("a.md", result.answer)
        self.assertNotIn("\n1. ", result.answer)

    def test_files_that_were_not_scanned(self) -> None:
        for count, text in (
            (8, "8 source files have no searchable text"),
            (1, "1 source file has no searchable text"),
        ):
            with self.subTest(count=count):
                names = [f"scan{number}.pdf" for number in range(count)]
                bind_sources(self.context, selected=[
                    Path(name) for name in ("a.md", "b.md", *names)
                ])
                result = self._run()
                self.assertEqual(result.summary["unsearchable_files"], names)
                self.assertIn(text, result.answer)
                self.assertIn("scan0.pdf", result.answer)
                self.assertNotIn("scan7.pdf", result.answer)

    def test_document_that_is_not_there(self) -> None:
        result = self._run('List every "MRI" in missing.md.')
        self.assertIn("missing.md", result.answer)
        self.assertIn("source_resolution", result.summary)


if __name__ == "__main__":
    unittest.main()
