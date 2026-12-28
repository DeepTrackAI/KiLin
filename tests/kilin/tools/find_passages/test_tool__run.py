"""Test complete passage searches with functions in place of the models.

The model chooses the numbers of matching sentences. What is read, how much
of it, and what the answer says about it is decided by code and checked here.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from kilin._model_completion import IncompleteModelResponse
from kilin.tools import ToolRequest
from kilin.tools.find_passages import (
    PassageSettings,
    run,
    split_sentences,
)
from kilin.tools.find_passages.tool import _tokens
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    run_context,
)

QUESTION = "Find the sentences about noise."


def _about_noise(system: str, prompt: str, tokens: int | None) -> str:
    """Return the numbers of the sentences with the word noise.

    Parameters
    ----------
    system: str
        The instructions.
    prompt: str
        Numbered sentences.
    tokens: int | None
        Limit of the reply.

    Returns
    -------
    str
        Numbers, or NONE.

    """

    numbers = re.findall(r"^(\d+)\. .*\bnoise\b", prompt, re.M | re.I)
    return ", ".join(numbers) or "NONE"


class TestPassageSearch(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare two files, three of whose sentences are about noise."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.topic = {"topic": "noise", "document": None}
        self.terms: list[str] = []
        self.context = run_context(
            [
                chunk("a", "The noise of the camera is low.\n\n"
                      "We tracked every cell for hours.", path="a.md"),
                chunk("b", "A filter removes the noise again.\n\n"
                      "Thermal noise remains in all images.", path="b.md"),
            ],
            ask_router=Mock(side_effect=self._router),
            ask_model=Mock(side_effect=_about_noise),
            project_root=Path(temporary.name),
        )

    def _router(self, system, prompt, tokens):
        """Name the topic, or the exact terms of the question.

        Parameters
        ----------
        system: str
            The instructions, which tell what is asked.
        prompt: str
            The question.
        tokens: int
            Limit of the reply.

        Returns
        -------
        str
            JSON.

        """

        if '"terms"' in system + prompt:
            return json.dumps({"terms": self.terms})
        return json.dumps(self.topic)

    def _run(self, question=QUESTION, choice=None, **settings):
        """Search with a choice of the user, if one is given.

        Parameters
        ----------
        question: str, optional
            The question.
        choice: str | None, optional
            What the user answers to the plan; None asks nobody.
        **settings
            Settings of the tool.

        Returns
        -------
        ToolResult
            The answer.

        """

        self.context.confirm = Mock(return_value=choice) if choice else None
        settings.setdefault(
            "confirmation", "always" if choice else "never"
        )
        return run(PassageSettings(**settings),
                   ToolRequest(question, question), self.context)

    def test_every_matching_sentence(self) -> None:
        result = self._run()
        self.assertEqual(result.summary["found"], 3)
        self.assertEqual((result.summary["read"],
                          result.summary["sentences"]), (4, 4))
        self.assertEqual([item["path"].name for item in result.evidence],
                         ["a.md", "b.md"])
        for text in ("The noise of the camera is low.” (line 1) [1]",
                     "Thermal noise remains in all images.” (line 3) [2]"):
            self.assertIn(text, result.answer)
        self.assertNotIn("tracked", result.answer)
        self.assertNotIn("status", result.summary)

    def test_files_instead_of_sentences(self) -> None:
        self.topic["list"] = "files"
        result = self._run("Which files are about noise?")
        self.assertTrue(result.summary["by_file"])
        lines = [line for line in result.answer.splitlines()
                 if line.startswith("- ")]
        self.assertEqual([line[4:8] for line in lines], ["b.md", "a.md"])
        self.assertIn("2 sentences", lines[0])
        result = self._run("Which files are about noise in a.md?")
        self.assertFalse(result.summary["by_file"])

    def test_rows_of_a_table_with_their_header(self) -> None:
        self.context.chunks = [chunk(
            "a", "Table 1. Properties of the cameras.\n\n"
            "Property | Camera A | Camera B\nNoise | 1.2 | 3.4\n"
            "Weight | 200 | 300\n", path="a.md",
        )]
        bind_sources(self.context)
        header = "columns: Property | Camera A | Camera B"
        result = self._run()
        prompt = self.context.ask_model.call_args.args[1]
        self.assertIn(f"\n3. Noise | 1.2 | 3.4 ({header})\n", prompt)
        self.assertIn(f"- “Noise | 1.2 | 3.4” ({header}; line 4) [1]",
                      result.answer)
        # The header counts for the size of a batch.
        self.assertGreater(
            _tokens(split_sentences(self.context.chunks)[-1]),
            _tokens(split_sentences([chunk("b", "Weight | 200 | 300")],
                                    min_words=1)[0]),
        )
        self.context.chunks.append(chunk("b", "It is warm in here.",
                                         path="b.md"))
        bind_sources(self.context)
        self.topic["list"] = "files"
        result = self._run("Which files are about noise?")
        self.assertIn(f"“Noise | 1.2 | 3.4” ({header}) [1]", result.answer)

    def test_named_file_and_the_others(self) -> None:
        result = self._run(
            "Find the sentences about noise in b.md and in the other papers.")
        self.assertEqual([item["path"].name for item in result.evidence],
                         ["b.md", "a.md"])
        self.assertEqual(result.summary["plan"]["scope"],
                         "All 2 indexed files, b.md first")
        prompt = self.context.ask_model.call_args.args[1]
        self.assertLess(prompt.index("filter"), prompt.index("camera"))

    def test_limit_of_the_list(self) -> None:
        result = self._run(max_listed=1)
        self.assertEqual(result.summary["found"], 3)
        self.assertEqual(result.answer.count("\n- “"), 1)
        self.assertIn("3", result.answer.splitlines()[-1])

    def test_nothing_found(self) -> None:
        self.context.ask_model = Mock(return_value="NONE")
        for topic in ({}, {"list": "files"}):
            self.topic.update(topic)
            with self.subTest(topic=topic):
                result = self._run()
                self.assertEqual(result.summary["found"], 0)
                self.assertEqual(result.evidence, ())
                self.assertGreater(len(result.answer.splitlines()), 1)

    def test_topic_from_the_wording(self) -> None:
        for reply in ("no JSON", '{"topic": ""}', '{"topic": "weather"}'):
            self.context.ask_router = Mock(return_value=reply)
            with self.subTest(reply=reply):
                self.assertIn("noise", self._run().summary["topic"])
        self.context.ask_router = Mock(side_effect=RuntimeError("stopped"))
        self.assertIn("noise", self._run().summary["topic"])

    def test_question_without_a_topic(self) -> None:
        self.context.ask_router = Mock(return_value='{"topic": ""}')
        result = self._run("Find the sentences about?")
        self.assertEqual(result.summary["topic"], "")
        self.context.ask_model.assert_not_called()

    def test_cancelled(self) -> None:
        result = self._run(choice="cancel")
        self.assertEqual(result.summary["choice"], "cancel")
        self.assertEqual(result.evidence, ())
        self.context.ask_model.assert_not_called()

    def test_quick_version_reads_the_best_passages(self) -> None:
        result = self._run(choice="quick", quick_passages=1)
        self.assertEqual((result.summary["read"], result.summary["found"]),
                         (2, 1))
        self.assertIn("Quick sample: 2 sentences", result.answer)

    def test_quick_version_with_exact_terms(self) -> None:
        self.terms = ["thermal noise"]
        result = self._run("Find thermal noise.", choice="quick")
        self.context.ask_model.assert_not_called()
        self.assertEqual(result.summary["exact_terms"], ["thermal noise"])
        self.assertEqual((result.summary["read"], result.summary["found"]),
                         (0, 1))
        self.assertIn("“thermal noise”", result.answer)

    def test_reading_that_stops_early(self) -> None:
        result = self._run(batch_tokens=1, max_model_calls=1)
        self.assertEqual((result.summary["read"], result.summary["found"]),
                         (1, 1))
        self.assertIn("1 of 4 sentences", result.answer)

    def test_batches_without_a_complete_reply(self) -> None:
        stopped = IncompleteModelResponse("cut off", reason="token_limit")
        self.context.ask_model = Mock(side_effect=[stopped, "1", "1", "1"])
        result = self._run(batch_tokens=1)
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual((result.summary["read"], result.summary["found"]),
                         (3, 3))
        self.assertEqual(result.summary["batches_completed"], 3)
        self.context.ask_model = Mock(side_effect=stopped)
        result = self._run(batch_tokens=1)
        self.assertEqual(result.summary["status"], "incomplete")
        self.context.ask_model = Mock(side_effect=RuntimeError("stopped"))
        with self.assertRaisesRegex(IncompleteModelResponse, "stopped"):
            self._run()

    def test_long_list_is_saved(self) -> None:
        self.context.chunks = [
            chunk(str(n), f"Noise of kind {n} is quite low.", line=n)
            for n in range(1, 26)
        ]
        bind_sources(self.context)
        self.context.choose = Mock(return_value=0)
        result = self._run()
        self.assertEqual(result.evidence, ())
        saved = self.context.project_root / result.summary["saved"]
        text = saved.read_text(encoding="utf-8")
        self.assertEqual(text.count("\n- “"), 25)
        self.assertNotIn("[1]", text)
        self.context.choose = Mock(return_value=1)
        result = self._run()
        self.assertNotIn("saved", result.summary)
        self.assertEqual(result.answer.count("\n- “"), 20)

    def test_sources_that_cannot_be_read(self) -> None:
        result = self._run("Find the sentences about noise in missing.md.")
        self.assertIn("missing.md", result.answer)
        self.assertIn("source_resolution", result.summary)
        bind_sources(self.context,
                     selected=[Path("a.md"), Path("b.md"), Path("scan.pdf")])
        result = self._run()
        self.assertIn("scan.pdf", result.answer)
        self.context.chunks = []
        bind_sources(self.context, selected=[Path("scan.pdf")])
        result = self._run()
        self.assertEqual(result.summary["unsearchable_files"], ["scan.pdf"])
        self.assertNotIn("topic", result.summary)


if __name__ == "__main__":
    unittest.main()
