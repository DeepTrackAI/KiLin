"""Test complete reviews: what is read, and how the answer discloses it.

The model takes notes from each part and writes the answer from them. The
notes here copy the first words of a passage with its number.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
import unittest
from unittest.mock import Mock

from kilin._model_completion import IncompleteModelResponse
from kilin.retrievals import CodeEntity, CodeGraph
from kilin.tools import ToolRequest
from kilin.tools.batch_review import tool
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    run_context,
)

QUESTION = "Read paper.md completely and list the methods."


def _notes(system: str, prompt: str, tokens: int | None) -> str:
    """Note the first words of every passage in the prompt.

    Parameters
    ----------
    system: str
        The instructions.
    prompt: str
        Numbered passages.
    tokens: int | None
        Limit of the reply.

    Returns
    -------
    str
        One line per passage.

    """

    return "\n".join(
        f"- {text} [{number}]" for number, text in
        re.findall(r"^\[(\d+)\][^[]*?((?:Method|Extra) \d)", prompt, re.M)
    )


class TestReview(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare a paper of five passages with a supplement."""

        self.context = run_context(
            [
                *(chunk(f"p{n}", f"Method {n} " + "word " * 60,
                        path="paper.md", line=n) for n in range(5)),
                chunk("x", "Extra 9 " + "word " * 60, path="extra.md"),
            ],
            graph=CodeGraph((), ()),
            ask_model=Mock(side_effect=_notes),
            write=Mock(return_value="It uses methods [1]."),
        )
        bind_sources(
            self.context, links=(("extra.md", "paper.md", "supplement_to"),),
            roles={"extra.md": "supplementary"},
        )

    def _run(self, choice=None, question=QUESTION, **settings):
        """Review with a choice of the user, if one is given.

        Parameters
        ----------
        choice: str | None, optional
            What the user answers to the plan; None asks nobody.
        question: str, optional
            The question.
        **settings
            Settings of the tool.

        Returns
        -------
        ToolResult
            The answer.

        """

        self.context.confirm = Mock(return_value=choice) if choice else None
        settings.setdefault("confirmation", "always" if choice else "never")
        return tool.run(tool.ReviewSettings(**settings),
                        ToolRequest(question, question), self.context)

    def _lines(self, result) -> list[int]:
        """Return the first lines of the evidence.

        Parameters
        ----------
        result: ToolResult
            The answer.

        Returns
        -------
        list[int]
            In order of the citations.

        """

        return [item["start_line"] for item in result.evidence]

    def test_whole_document(self) -> None:
        result = self._run()
        self.assertEqual(self._lines(result), list(range(5)))
        self.assertTrue(result.summary["reading_complete"])
        self.assertEqual((result.summary["notes"],
                          result.summary["invalid_citations"]), (5, []))
        self.assertEqual(result.answer, "It uses methods [1].")
        self.assertIn("Method 4 [5]", self.context.write.call_args.args[1])

    def test_linked_file(self) -> None:
        result = self._run(related_evidence=("supplement_to",))
        self.assertEqual(result.evidence[-1]["path"], Path("extra.md"))
        self.assertIn("extra.md", result.answer)
        prompt = self.context.write.call_args.args[1]
        self.assertIn("Part 2: extra.md", prompt)

    def test_limit_of_calls(self) -> None:
        result = self._run(part_tokens=100, max_model_calls=2)
        self.assertEqual(self._lines(result), [0, 1])
        self.assertFalse(result.summary["reading_complete"])
        self.assertIn("2 of 5 passages", result.answer)

    def test_quick_version_reads_the_most_relevant(self) -> None:
        passages = self.context.chunks
        ranking = [passages[3], passages[1], *passages]
        self.context.rank = lambda text: [
            Mock(chunk=passage) for passage in ranking
        ]
        result = self._run("quick", part_tokens=180)
        self.assertEqual(self._lines(result), [1, 3])
        self.assertIn("2 of 5 passages", result.answer)

    def test_quick_version_with_terms(self) -> None:
        self.context.ask_router = Mock(
            return_value=json.dumps({"terms": ["Method 2"]})
        )
        question = "Read paper.md: what is Method 2?"
        result = self._run("quick", question)
        self.assertEqual(self._lines(result), [2])
        self.assertIn("those that mention “Method 2”", result.answer)
        self.context.chunks[3] = replace(
            self.context.chunks[3], text="Method 2 again. " + "word " * 60
        )
        bind_sources(self.context)
        self._run("quick", question, part_tokens=80, max_model_calls=1)
        note = self.context.confirm.call_args.args[0].quick_note
        self.assertIn("permits only 1", note)

    def test_quick_version_without_a_mention(self) -> None:
        self.context.ask_router = Mock(return_value='{"terms": ["EEG"]}')
        result = self._run("quick", "Read paper.md: does it use EEG?")
        self.assertEqual((result.summary["term_hits"], result.evidence),
                         (0, ()))
        self.assertIn("“EEG”", result.answer)
        self.context.ask_model.assert_not_called()
        self.context.write.assert_not_called()

    def test_cancelled(self) -> None:
        result = self._run("cancel")
        self.assertEqual(result.summary["choice"], "cancel")
        self.assertIn("paper.md", result.answer)
        self.context.ask_model.assert_not_called()

    def test_passages_that_do_not_fit(self) -> None:
        result = self._run("quick", part_tokens=10)
        self.assertEqual(result.evidence, ())
        self.context.write.assert_not_called()

    def test_parts_that_fail(self) -> None:
        stopped = IncompleteModelResponse("cut off", reason="token_limit")
        self.context.ask_model = Mock(side_effect=[
            stopped, *(f"- Method [{n}]" for n in range(2, 6))
        ])
        result = self._run(part_tokens=100)
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(self._lines(result), [1, 2, 3, 4])
        self.assertIn("Some reading parts failed",
                      self.context.write.call_args.args[1])
        self.context.write.reset_mock()
        self.context.ask_model = Mock(side_effect=stopped)
        result = self._run(part_tokens=100)
        self.assertEqual(result.summary["status"], "incomplete")
        self.context.write.assert_not_called()

    def test_wrong_citations(self) -> None:
        self.context.write = Mock(return_value="It works [2, 77] [2-900].")
        result = self._run(part_tokens=100, max_model_calls=1)
        self.assertEqual(result.summary["invalid_citations"], [2, 77])
        self.assertIn("invalid_citation_groups", result.summary)

    def test_function_of_a_file(self) -> None:
        code = [
            replace(chunk(name, f"Method {n} of {name}", path="fit.py",
                          line=n), symbol=name)
            for n, name in enumerate(("load_data", "fit_curve"), start=1)
        ]
        self.context.chunks = [*self.context.chunks, *code]
        self.context.graph = CodeGraph(tuple(
            CodeEntity(f"fit.{item.symbol}", "python_function", item.path)
            for item in code
        ), ())
        bind_sources(self.context)
        result = self._run(question="Read the function fit_curve and list "
                           "its steps.")
        self.assertEqual(result.summary["functions"], ["fit.fit_curve"])
        self.assertEqual([item["symbol"] for item in result.evidence],
                         ["fit_curve"])
        self.assertIn("fit.fit_curve in fit.py",
                      result.summary["plan"]["summary"])

    def test_no_document(self) -> None:
        result = self._run(question="Read missing.md completely.")
        self.assertIn("missing.md", result.answer)
        self.assertNotIn("document", result.summary)
        bind_sources(self.context,
                     selected=[Path("paper.md"), Path("scan.pdf")])
        result = self._run(question="Read scan.pdf completely.")
        self.assertEqual(result.evidence, ())
        self.assertIn("scan.pdf", result.answer)


if __name__ == "__main__":
    unittest.main()
