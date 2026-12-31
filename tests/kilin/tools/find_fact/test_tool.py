"""Test the fact search without live model backends.

Check settings, prompts, and the citations and evidence of an answer.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin._instructions import InstructionContext
from kilin.project_type import project_type
from kilin.tools import ToolRequest, find_fact as tool
from kilin.tools._shared.planning import (
    PLAN_CHOICE_CONTINUE,
    PLAN_CHOICE_QUICK,
)
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.find_fact._support import _quick_context


class TestFindFact(unittest.TestCase):
    """Verify independent configuration and offline functionality."""

    def test_invalid_project_type_settings(self) -> None:
        """Reject out-of-range, mistyped and unknown overrides.

        """

        invalid_settings = (
            {'part_tokens': 15},
            {'max_model_calls': 0},
            {"quick_passages": 4},
            {"quick_passages": 501},
            {"findings_tokens": 999},
            {"findings_tokens": 200001},
            {"unknown": True},
        )
        for values in invalid_settings:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_prompts_of_the_answer(self) -> None:
        """Answer from what was found, or from the ranked passages."""

        found = "paper.md:\n- parameter: 12 [3]"
        _, full = tool.fact_prompt(
            "Which parameter?", found, "Every passage was read.", None)
        _, ranked = tool.ranked_prompt(
            "Which parameter?", "paper.md:\n[3] value 12",
            "Some passages were read.", "Be brief")
        self.assertIn(f"What was found:\n\n{found}\n\n", full)
        self.assertIn("\nEvery passage was read.\nFollow any length", full)
        self.assertIn("Passages by document:\n\npaper.md:\n[3] value 12\n",
                      ranked)
        self.assertIn("\nSome passages were read.\nFollow any length", ranked)
        self.assertIn("question asks for. Be brief\n", ranked)
        system, empty = tool.fact_prompt(
            "Which parameter?", "Nothing was found in paper.md.",
            "Every passage was read.", None)
        self.assertIn("give no passage numbers", empty)
        self.assertNotRegex(system + empty, r"\[\d+\]")
        # "The answer for each document" must not list a supplement as one.
        for prompts in (
            tool.fact_prompt("Q?", found, "Read.", None, linked=True),
            tool.ranked_prompt("Q?", found, "Read.", None, linked=True),
        ):
            self.assertIn('\nRead.\nA file marked "linked to" belongs to',
                          prompts[1])

    def test_invalid_ranges_are_reported_in_tool_summary(self) -> None:
        """Preserve numeric diagnostics and report invalid range parts.

        """

        passages = [
            chunk("a", "An observation.", path="a.md"),
            chunk("b", "Another observation.", path="a.md"),
        ]
        context = _quick_context(passages, ["unmatched phrase"])
        context.write.return_value = "Supported [1, 2-9] and [7]."
        result = tool.run(
            tool.FactSettings(),
            ToolRequest("Which evidence?", "Which evidence?"),
            context,
        )
        self.assertEqual(result.summary["invalid_citations"], [7])
        self.assertEqual(
            result.summary["invalid_citation_groups"], ["2-9"]
        )
        self.assertEqual([e["citation"] for e in result.evidence], [1])

    def test_answer_that_names_its_citation_keeps_its_evidence(self) -> None:
        """Link an answer that writes "Citation: 2" instead of "[2]"."""

        passages = [
            chunk("a", "ALDER uses a 37 ms exposure.", path="paper_a.md"),
            chunk("b", "The ALDER and BIRCH instruments share a maintenance "
                  "interval of 14 days.", path="shared_supplement.md"),
        ]
        question = ("What maintenance interval is reported for ALDER in the "
                    "linked supplement?")
        context = _quick_context(passages, ["ALDER"])
        context.ask_model = Mock(side_effect=[
            "- ALDER uses a 37 ms exposure [1]",
            "- The ALDER and BIRCH instruments share a maintenance interval "
            "of 14 days [2]",
        ])
        context.write = Mock(return_value=(
            "The maintenance interval for ALDER is reported as 14 days in "
            "the linked supplement.\n\nCitation: 2"
        ))
        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )
        self.assertIn("\n\nCitation: [2]\n\n*Quick answer", result.answer)
        self.assertEqual(
            [(item["citation"], item["path"].as_posix())
             for item in result.evidence],
            [(2, "shared_supplement.md")],
        )
        self.assertEqual(result.summary["linked_citations"], 1)
        # Another answer to the same notes needs no change.
        context.ask_model.side_effect = [
            "- ALDER uses a 37 ms exposure [1]",
            "- The ALDER and BIRCH instruments share a maintenance interval "
            "of 14 days [2]",
        ]
        context.write.return_value = "It is 14 days [2]."
        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )
        self.assertTrue(result.answer.startswith("It is 14 days [2]."))
        self.assertNotIn("linked_citations", result.summary)

    def test_notes_follow_selected_reading_plan(self) -> None:
        """Read exact-term passages or all passages through real notes."""

        passages = [
            chunk("a", "Implemented in MATLAB with C++.", path="a.md"),
            chunk("b", "Additional implementation details.", path="a.md"),
        ]
        question = "How is MATLAB used?"
        for choice, expected_count in ((PLAN_CHOICE_QUICK, 1),
                                       (PLAN_CHOICE_CONTINUE, 2)):
            with self.subTest(choice=choice):
                context = _quick_context(passages, ["MATLAB"])
                context.confirm.return_value = choice
                context.ask_model = Mock(return_value="- MATLAB and C++ [1]")
                result = tool.run(
                    tool.FactSettings(confirmation="always"),
                    ToolRequest(question, question), context,
                )
                context.ask_model.assert_called_once()
                prompt = context.ask_model.call_args.args[1]
                self.assertIn("[1] Implemented in MATLAB", prompt)
                self.assertEqual("[2] Additional implementation" in prompt,
                                 choice == PLAN_CHOICE_CONTINUE)
                self.assertEqual(result.summary["passages_read"],
                                 expected_count)
                self.assertEqual(result.summary["choice"], choice)
                context.write.assert_called_once()
                self.assertIn("- MATLAB and C++ [1]",
                              context.write.call_args.args[1])
                self.assertEqual([e["citation"] for e in result.evidence], [1])

    def test_named_paper_and_the_others(self) -> None:
        """The named paper is read first, so a limit does not leave it out."""

        passages = [
            chunk("a", "Study A used 20 degrees.", path="a.md"),
            chunk("b", "Study B used 30 degrees.", path="b.md"),
        ]
        for question, scope, first in (
            ("Which papers give a higher temperature than b.md?",
             "All 2 indexed files, b.md first", "Study B"),
            ("Which temperatures do a.md and b.md give?",
             "a.md, b.md (named in the question)", "Study A"),
        ):
            with self.subTest(question=question):
                context = _quick_context(passages, [])
                context.confirm.return_value = PLAN_CHOICE_CONTINUE
                context.ask_model = Mock(return_value="- 30 degrees [1]")
                context.write.return_value = "None [1]."
                result = tool.run(
                    tool.FactSettings(max_model_calls=1),
                    ToolRequest(question, question), context,
                )
                self.assertEqual(result.summary["plan"]["scope"], scope)
                context.ask_model.assert_called_once()
                self.assertIn(first, context.ask_model.call_args.args[1])

    def test_only_the_answer_receives_project_instructions(self) -> None:
        """Take notes without them; compose only the final answer."""

        question = (
            "What maintenance interval is reported for ALDER in the linked "
            "supplement?"
        )
        context = _quick_context([
            chunk("b", "CALIBRATION means comparing an instrument to a "
                  "reference under stated conditions.", path="background.md"),
            chunk("s", "The ALDER and BIRCH instruments share a maintenance "
                  "interval of 14 days.", path="shared_supplement.md"),
        ], [])
        context.confirm.return_value = PLAN_CHOICE_CONTINUE
        context.ask_model = Mock(side_effect=[
            "- CALIBRATION means comparing an instrument to a reference [1]",
            "- ALDER and BIRCH share a maintenance interval of 14 days [2]",
        ])
        context.write.return_value = "The interval is 14 days [2]."
        literature = project_type("literature")
        context.instruct = InstructionContext(
            literature.system_prompt, "Intent marker.",
        ).compose

        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context,
        )

        self.assertEqual(context.ask_model.call_count, 2)
        for call in context.ask_model.call_args_list:
            self.assertTrue(call.args[0].startswith(
                "You read one part of a document for KíLín and take notes."
            ))
            self.assertNotIn(literature.system_prompt, call.args[0])
            self.assertNotIn("Intent marker.", call.args[0])
        self.assertTrue(context.write.call_args.args[0].startswith(
            f"{literature.system_prompt}\n\nIntent marker.\n\n"
        ))
        self.assertNotEqual(result.summary.get("status"), "partial")
        self.assertEqual([e["citation"] for e in result.evidence], [2])

    def test_nothing_found(self) -> None:
        """How much was read decides what may be called absent."""

        passages = [
            chunk("a", "Implemented in MATLAB.", path="a.md"),
            chunk("b", "Implemented in MATLAB, too.", path="b.md"),
            chunk("c", "It has three modules.", path="b.md"),
        ]
        for choice, read, rule in (
            (PLAN_CHOICE_QUICK, 2, "does not cover every passage of b.md."),
            (PLAN_CHOICE_CONTINUE, 3, "Every passage of these documents"),
        ):
            with self.subTest(choice=choice):
                context = _quick_context(passages, ["MATLAB"])
                context.confirm.return_value = choice
                context.ask_model = Mock(side_effect=[
                    "NOTHING", "- price: not given in this part [2]"])
                context.write.return_value = "It was not found."
                context.instruct = InstructionContext(conditional=(
                    ("evidence_available", "Evidence marker."),
                    ("evidence_unavailable", "No evidence marker."),
                    ("incomplete_coverage", "Coverage marker."),
                )).compose
                question = "What does MATLAB cost?"
                result = tool.run(
                    tool.FactSettings(), ToolRequest(question, question),
                    context,
                )
                self.assertEqual(result.summary["passages_read"], read)
                self.assertEqual(result.summary["record"], {
                    "documents": 2, "with_findings": 0,
                    "read_completely": read - 1, "findings": 0, "remarks": 1,
                    "moved_citations": 0, "left_out": 0,
                })
                system, prompt, _ = context.write.call_args.args
                self.assertIn("No evidence marker.", system)
                self.assertNotIn("Evidence marker.", system)
                self.assertEqual("Coverage marker." in system, read < 3)
                self.assertIn("\n\nNothing was found in a.md and b.md.\n\n",
                              prompt)
                self.assertIn(rule, prompt)
                self.assertNotRegex(system + prompt, r"\[\d+\]")
                self.assertFalse(result.evidence)

    def test_a_part_without_the_fact_in_other_words(self) -> None:
        """It was read. The range has passage 2, which the part has not."""

        context = _quick_context([
            chunk("a", "MATLAB draws the figures.", path="a.md"),
            chunk("b", "The figures are in colour.", path="a.md"),
            chunk("c", "MATLAB reads the tables.", path="a.md"),
        ], ["MATLAB"])
        context.ask_model = Mock(return_value=(
            "- No information on the price is given in this section [1-3]."))
        context.write.return_value = "It was not found in the passages read."
        question = "What does MATLAB cost?"
        result = tool.run(tool.FactSettings(),
                          ToolRequest(question, question), context)
        self.assertNotIn("Incomplete items", result.answer)
        self.assertNotIn("status", result.summary)
        self.assertEqual(result.summary["passages_read"], 2)
        prompt = context.write.call_args.args[1]
        self.assertIn("What was found:\n\nNothing was found in a.md.\n\n",
                      prompt)
        self.assertIn("does not cover every passage of a.md.", prompt)

    def test_files_beyond_the_limit_are_not_empty(self) -> None:
        """Nothing is said to be missing in a file that was not read."""

        context = _quick_context([
            chunk("a", "Study A used 20 degrees.", path="a.md"),
            chunk("b", "Study B used 30 degrees.", path="b.md"),
        ], [])
        context.confirm.return_value = PLAN_CHOICE_CONTINUE
        context.ask_model = Mock(return_value="- temperature: 20 degrees [1]")
        context.write.return_value = "20 degrees [1]."
        question = "Which temperature did each study use?"
        result = tool.run(tool.FactSettings(max_model_calls=1),
                          ToolRequest(question, question), context)
        prompt = context.write.call_args.args[1]
        self.assertIn("a.md:\n- temperature: 20 degrees [1]\n\n"
                      "Not read: b.md.\n\n", prompt)
        self.assertIn("does not cover every passage of b.md.", prompt)
        self.assertIn("every passage of a.md was read", prompt)
        self.assertIn("Read 1 of 2 passages", result.answer)

    def test_a_file_without_text_is_a_gap(self) -> None:
        """All passages were read, and the file can still have the fact."""

        for choice in (PLAN_CHOICE_QUICK, PLAN_CHOICE_CONTINUE):
            with self.subTest(choice=choice):
                context = _quick_context(
                    [chunk("a", "The bell is of bronze.", path="bell.md")],
                    [], selected=(Path("bell.md"), Path("scan.pdf")))
                context.confirm.return_value = choice
                context.ask_model = Mock(return_value="NOTHING")
                context.instruct = InstructionContext(conditional=(
                    ("incomplete_coverage", "Coverage marker."),)).compose
                question = "How heavy is the bell?"
                tool.run(tool.FactSettings(),
                         ToolRequest(question, question), context)
                system, prompt, _ = context.write.call_args.args
                self.assertIn("Coverage marker.", system)
                self.assertIn("\nEvery passage of bell.md was read.", prompt)
                self.assertIn("Do not infer facts or absence from those files",
                              prompt)

    def test_more_findings_than_the_last_step_can_take(self) -> None:
        """Those from the best-ranked passages stay, and the answer says so."""

        passages = [
            chunk(str(number), f"Bridge {number} was built in stone.",
                  path=f"bridge_{number}.md") for number in (1, 2, 3)
        ]
        found = ("- bridge {0}: built in stone, " + "with an arch " * 170
                 + "[{0}]")
        question = "Which bridges are of stone?"
        for limit, left in ((1000, 2), (1700, 0)):
            with self.subTest(limit=limit):
                # The ranking of these tests begins with the last passage.
                context = _quick_context(passages, [])
                context.confirm.return_value = PLAN_CHOICE_CONTINUE
                context.ask_model = Mock(
                    side_effect=[found.format(n) for n in (1, 2, 3)])
                context.write.return_value = "Bridge 3 is of stone [3]."
                result = tool.run(
                    tool.FactSettings(findings_tokens=limit),
                    ToolRequest(question, question), context,
                )
                prompt = context.write.call_args.args[1]
                self.assertEqual(prompt.count("\n- bridge"), 3 - left)
                self.assertIn("bridge_3.md:\n- bridge 3: built", prompt)
                self.assertEqual("Something was found in bridge_1.md and "
                                 "bridge_2.md, but it does not fit here."
                                 in prompt, bool(left))
                self.assertEqual("Every passage" in prompt, not left)
                self.assertEqual(result.summary["record"]["left_out"], left)
                self.assertEqual(
                    "\n\n*Written from the 1 of 3 findings that rank best for "
                    "the question; ask about fewer documents to use all of "
                    "them.*" in result.answer, bool(left))
                self.assertEqual([e["citation"] for e in result.evidence],
                                 [3])

    def test_one_record_for_a_document_of_many_parts(self) -> None:
        """A part without the fact does not speak against the others."""

        text = "The bridge was repaired in several steps. " * 60
        passages = [chunk(name, f"{text} {end}", path="bridge.md")
                    for name, end in (("a", "It has 14 arches."),
                                      ("b", "It is made of stone."),
                                      ("c", "Its 14 arches are round."))]
        context = _quick_context(passages, [])
        context.confirm.return_value = PLAN_CHOICE_CONTINUE
        context.ask_model = Mock(side_effect=[
            "- arches of the bridge: 14 [1]",
            "- arches of the bridge: not stated in this part [2]",
            "- arches of the bridge: 14 [3]",
        ])
        context.write.return_value = "It has 14 arches [1, 3]."
        question = "How many arches does the bridge have?"
        result = tool.run(tool.FactSettings(part_tokens=1000),
                          ToolRequest(question, question), context)
        self.assertEqual(context.ask_model.call_count, 3)
        prompt = context.write.call_args.args[1]
        self.assertIn("bridge.md:\n- arches of the bridge: 14 [1, 3]", prompt)
        self.assertNotIn("not stated in this part", prompt)
        self.assertIn("Every passage of bridge.md was read.", prompt)
        self.assertEqual([e["citation"] for e in result.evidence], [1, 3])


if __name__ == "__main__":
    unittest.main()
