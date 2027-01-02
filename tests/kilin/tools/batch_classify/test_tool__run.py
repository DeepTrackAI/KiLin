"""Test complete classifications with functions in place of the models.

The model gives each mention a group. Counting, asking again for missing
labels, and saying what was not classified is done by code and checked here.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest
from unittest.mock import Mock

from kilin._model_completion import IncompleteModelResponse
from kilin.tools import ToolRequest
from kilin.tools._shared.mentions import scan_mentions
from kilin.tools.batch_classify import tool
from tests.kilin.tools._shared._support import (
    bind_sources,
    chunk,
    run_context,
)

QUESTION = 'Which mentions of "Python" are own code and which are citations?'
GROUPS = ("own code", "citation")


def _labels(system: str, prompt: str, tokens: int | None) -> str:
    """Give every mention the group that its passage names.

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
        A JSON array.

    """

    return json.dumps([
        {"id": int(number), "reason": "`runs[1]` in [2]",
         "category": "citation" if "cite" in text else "own code"}
        for number, text in re.findall(r"^\[(\d+)\] .*\n(.*)$", prompt, re.M)
    ])


class TestClassification(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare four mentions in two files and a user to ask."""

        self.context = run_context(
            [
                chunk("a", "We wrote Python scripts.\n\nWe cite Python.\n\n"
                      "Python ran for days.", path="a.md"),
                chunk("b", "They cite Python again.", path="b.md"),
            ],
            ask_router=Mock(return_value=json.dumps(
                {"terms": ["Python"], "categories": GROUPS}
            )),
            ask_model=Mock(side_effect=_labels),
        )

    def _run(self, choice=None, question=QUESTION, **settings):
        """Classify with a choice of the user, if one is given.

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
        settings = {
            "confirmation": "always" if choice else "never",
            "context_lines": 0, **settings,
        }
        return tool.run(tool.ClassifySettings(**settings),
                        ToolRequest(question, question), self.context)

    def test_counts_and_lists_by_group(self) -> None:
        result = self._run()
        self.assertEqual(result.summary["counts"],
                         {"own code": 2, "citation": 2, "unclear": 0})
        self.assertEqual(result.summary["categories_from"], "router")
        self.assertEqual(
            [(item["path"].name, item["start_line"])
             for item in result.evidence],
            [("a.md", 1), ("a.md", 5), ("a.md", 3), ("b.md", 1)],
        )
        self.assertIn("4 of 4 mentions", result.answer)
        self.assertLess(result.answer.index("**own code**"),
                        result.answer.index("**citation**"))
        self.assertIn("— `runs[1]` in (2) [4]", result.answer)
        self.assertNotIn("**unclear**", result.answer)

    def test_groups_of_the_project_type(self) -> None:
        result = self._run(categories=("citation", "own code"))
        self.assertEqual(result.summary["categories_from"], "configuration")
        self.assertLess(result.answer.index("**citation**"),
                        result.answer.index("**own code**"))
        self.context.ask_router = Mock(return_value='{"terms": ["Python"]}')
        result = self._run()
        self.assertEqual(result.summary["categories"], [])
        self.assertEqual(result.evidence, ())
        self.assertEqual(self.context.ask_model.call_count, 1)

    def test_other_spellings_are_only_named(self) -> None:
        question = 'Which mentions of "We cite" are citations?'
        self.context = run_context(
            [chunk("a", "We cite one. We-cite two. We_cite three, we-cite.")],
            ask_router=Mock(return_value=json.dumps(
                {"terms": ["We cite"], "categories": GROUPS})),
            ask_model=Mock(side_effect=_labels),
        )
        result = self._run(question=question)
        self.assertEqual(result.summary["total_mentions"], 1)
        self.assertIn("\n\nOther spellings, not counted here: “We-cite” (2), "
                      "“We_cite” (1).\n", result.answer)

    def test_nothing_to_classify(self) -> None:
        result = self._run(question='Which mentions of "Python" in '
                           "missing.md are own code?")
        self.assertIn("missing.md", result.answer)
        self.context.ask_model.assert_not_called()

    def test_cancelled(self) -> None:
        result = self._run("cancel")
        self.assertEqual(result.summary["choice"], "cancel")
        self.assertIn("4 mentions", result.answer)
        self.context.ask_model.assert_not_called()

    def test_quick_version_takes_from_every_file(self) -> None:
        result = self._run("quick", batch_tokens=25)
        self.assertEqual(result.summary["classified"], 2)
        self.assertEqual({item["path"].name for item in result.evidence},
                         {"a.md", "b.md"})
        self.assertIn("Quick sample: 2 mentions", result.answer)

    def test_limits_of_calls_and_of_the_list(self) -> None:
        result = self._run("continue", batch_tokens=1, max_model_calls=3)
        self.assertEqual((result.summary["classified"],
                          result.summary["not_sent"]), (3, 1))
        self.assertIn("1 mention was not sent", result.answer)
        plan = self.context.confirm.call_args.args[0]
        self.assertIn("leaves 1 mention unclassified",
                      " ".join(plan.details))
        result = self._run(max_listed=1)
        self.assertEqual(len(result.evidence), 1)
        self.assertIn("Listed 1 of 4", result.answer)

    def test_missing_labels_are_asked_again(self) -> None:
        first = json.dumps([{"id": 1, "category": "own code"},
                            {"id": 2, "category": "poetry"}])
        self.context.ask_model = Mock(side_effect=[
            first, *(_labels("", f"[{n}] a.md\ntext", None)
                     for n in range(2, 5))
        ])
        with_retries = self._run()
        calls = self.context.ask_model.call_args_list
        self.assertNotIn("[1]", calls[1].args[1])
        self.assertIn("[2]", calls[1].args[1])
        self.assertEqual(with_retries.summary["model_calls"], len(calls))
        self.context.ask_model = Mock(return_value="I cannot tell.")
        result = self._run()
        self.assertEqual((result.summary["labelled"],
                          result.summary["not_classified"]), (0, 4))
        self.assertIn("not classified: 4", result.answer)

    def test_replies_that_are_cut_off(self) -> None:
        stopped = IncompleteModelResponse("cut off", reason="token_limit")
        self.context.ask_model = Mock(side_effect=[
            _labels("", "[1] a.md\ntext", None), stopped,
            _labels("", "[3] a.md\ntext", None),
            _labels("", "[4] b.md\ntext", None),
        ])
        result = self._run(batch_tokens=1)
        self.assertEqual(result.summary["status"], "partial")
        self.assertEqual(
            [item["items"] for item in result.summary["incomplete_items"]],
            [[2]],
        )
        self.context.ask_model = Mock(side_effect=["[]", stopped])
        result = self._run()
        self.assertEqual(result.summary["status"], "incomplete")
        self.assertIn("missing labels",
                      result.summary["incomplete_items"][0]["item"])

    def test_model_that_fails(self) -> None:
        self.context.ask_model = Mock(side_effect=RuntimeError("stopped"))
        self.context.trace.include_content = True
        result = self._run()
        self.assertEqual(result.summary["labelled"], 0)
        self.assertIn("failed: stopped", [
            call.kwargs["data"].get("raw")
            for call in self.context.trace.emit.call_args_list
        ])

    def test_scope_and_files_without_text(self) -> None:
        bind_sources(self.context,
                     selected=[Path("a.md"), Path("b.md"), Path("scan.pdf")])
        self.assertIn("scan.pdf", self._run().answer)
        result = self._run(question='Which mentions of "Python" in a.md are '
                           "own code and which are citations?")
        self.assertEqual(result.summary["scope"], ["a.md"])
        self.assertEqual(result.summary["labelled"], 3)
        self.assertNotIn("b.md", result.answer)


class TestReplies(unittest.TestCase):
    """Read replies that are not what was asked for."""

    def test_groups(self) -> None:
        for categories, found in (
            (["a", " A ", 3, "unclear", "b  c", "x" * 41], ("a", "b c")),
            ("a, b", ()), (["a"], ()), (list("abcdefg"), ()),
        ):
            with self.subTest(categories=categories):
                self.assertEqual(tool.validated_categories(
                    json.dumps({"categories": categories})
                ), found)

    def test_labels(self) -> None:
        def label(number, category="Own  code", reason="why"):
            return json.dumps(
                {"id": number, "category": category, "reason": reason}
            )

        for reply, found in (
            (f"[{label(1)}, {label(2)[:-9]}", {1}),
            (f"Here: [{label(1)}, {{bad}}, {label(2)}", {1, 2}),
            (f'[1, "a", {label(1)}]', {1}),
            (f"[{label('1')}, {label(3)}, {label(True)}]", set()),
            (f"[{label(1, 5)}, {label(2, 'other')}]", set()),
            ("nothing", set()),
        ):
            with self.subTest(reply=reply):
                self.assertEqual(
                    set(tool.parse_labels(reply, [1, 2], GROUPS)), found
                )
        labels = tool.parse_labels(
            f"[{label(1, reason=None)}, {label(1, 'citation')}, "
            f"{label(2, 'UNCLEAR', 'x' * 200)}]", [1, 2], GROUPS,
        )
        self.assertEqual((labels[1].category, labels[1].reason),
                         ("own code", ""))
        self.assertEqual((labels[2].category, len(labels[2].reason)),
                         ("unclear", 120))


class TestPlan(unittest.TestCase):
    """Divide mentions into batches, and choose those of a quick answer."""

    def test_sample_goes_through_the_files(self) -> None:
        mentions = scan_mentions([
            chunk("a", "X\nX\nX\nX", path="a.md"),
            chunk("b", "X", path="b.md"), chunk("c", "X\nX", path="c.md"),
        ], ["X"]).mentions
        texts = ["x" * 400] * len(mentions)
        self.assertEqual(tool.quick_sample(mentions, texts, 10_000),
                         list(range(7)))
        self.assertEqual(tool.quick_sample(mentions, texts, 450), [0, 1, 4, 5])
        self.assertEqual(tool.quick_sample(mentions, texts, 1), [0])

    def test_durations(self) -> None:
        for seconds, text in ((0.2, "1 s"), (89, "89 s"), (150, "2 min")):
            with self.subTest(seconds=seconds):
                self.assertEqual(tool._duration(seconds), text)


if __name__ == "__main__":
    unittest.main()
