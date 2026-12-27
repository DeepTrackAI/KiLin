"""Test which passages of a paper an overview reads, and what it says."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.tools import ToolRequest
from kilin.tools.paper_overview import tool
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    run_context,
)


class TestOverview(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare a paper of eight passages, with a supplement."""

        self.passages = [
            chunk(f"p{n}", f"Passage {n}. " + "word " * 100, path="paper.md",
                  line=n) for n in range(8)
        ]
        self.context = run_context(
            [*self.passages, chunk("x", "Extra.", path="extra.md")],
            write=Mock(return_value="It works [1]."),
        )
        self._bind()

    def _bind(self, *others) -> None:
        """Bind the files, with links to the paper.

        Parameters
        ----------
        *others
            Further selected files that belong to the paper.

        """

        names = ("extra.md", *others)
        bind_sources(
            self.context,
            selected=[Path(name) for name in ("paper.md", *names)],
            links=tuple((name, "paper.md", "supplement_to")
                        for name in names),
            roles=dict.fromkeys(names, "supplementary"),
        )

    def _run(self, question="Summarize paper.md.", **settings):
        """Write an overview.

        Parameters
        ----------
        question: str, optional
            The question.
        **settings
            Settings of the tool.

        Returns
        -------
        ToolResult
            The answer.

        """

        return tool.run(tool.OverviewSettings(**settings),
                        ToolRequest(question, question), self.context)

    def test_complete_paper(self) -> None:
        result = self._run(max_tokens=4000)
        self.assertEqual(result.answer, "It works [1].")
        self.assertEqual([item["start_line"] for item in result.evidence],
                         list(range(8)))
        self.assertTrue(result.summary["reading_complete"])
        self.assertTrue(result.streamed)

    def test_opening_and_best_ranked_passages(self) -> None:
        self.context.rank = lambda text: [
            HybridResult(1.0, self.passages[6], ("semantic",))
        ]
        result = self._run(max_tokens=400)
        opening = tool._config.OPENING_PASSAGES
        self.assertEqual([item["start_line"] for item in result.evidence],
                         [*range(opening), 6])
        self.assertFalse(result.summary["reading_complete"])
        notice = result.answer.splitlines()[-1]
        self.assertIn(f"{opening + 1} of 8 passages read", notice)
        self.assertIn(f"{opening + 1}/8 indexed passages read",
                      self.context.write.call_args.args[1])

    def test_files_that_belong_to_the_paper(self) -> None:
        self._bind("scan.pdf")
        result = self._run(max_tokens=4000,
                           related_evidence=("supplement_to",))
        self.assertEqual(result.evidence[-1]["path"], Path("extra.md"))
        self.assertIn("scan.pdf", result.answer)

    def test_passages_that_do_not_fit(self) -> None:
        result = self._run(max_tokens=10)
        self.assertEqual(result.evidence, ())
        self.assertEqual(
            result.answer,
            "Every passage is longer than the reading limit, so nothing was "
            "read. Reading coverage: paper.md: 0 of 8 passages read.")
        self.context.write.assert_not_called()

    def test_paper_without_text(self) -> None:
        self._bind("scan.pdf")
        result = self._run("Summarize scan.pdf.", max_tokens=4000)
        self.assertEqual(
            result.answer,
            "The document has no text that can be read. Reading coverage: "
            "scan.pdf: no searchable text.")
        self.context.write.assert_not_called()

    def test_citations_without_a_passage(self) -> None:
        self.context.write = Mock(return_value="It works [1, 99] [2-900].")
        summary = self._run(max_tokens=4000).summary
        self.assertEqual(summary["invalid_citations"], [99])
        self.assertEqual(len(summary["invalid_citation_groups"]), 1)

    def test_no_paper(self) -> None:
        result = self._run("Summarize missing.md.")
        self.assertIn("missing.md", result.answer)
        self.assertNotIn("paper", result.summary)


if __name__ == "__main__":
    unittest.main()
