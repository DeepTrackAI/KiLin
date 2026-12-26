"""Test the find_fact tool package without live model backends.

Check configuration ownership, public registry entries, settings validation,
and deterministic execution behavior.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin._instructions import InstructionContext
from kilin.project_type import project_type
from kilin.retrievals.strategies.retrieval_hybrid import HybridResult
from kilin.tools import ToolRequest
from kilin.tools import find_fact as tool
from kilin.tools.find_fact.tool import _cited
from kilin.tools._shared.planning import (
    PLAN_CHOICE_CONTINUE,
    PLAN_CHOICE_QUICK,
)

from tests.kilin.tools._contract_support import (
    assert_packaged_defaults,
    assert_registry_entry,
)
from tests.kilin.tools._shared._support import bind_sources, chunk


def _quick_context(passages, terms):
    """Return tool services that choose the quick answer."""

    reply = json.dumps({"terms": list(terms)})
    context = SimpleNamespace(
        instruct=lambda system, **kwargs: system,
        chunks=passages,
        ask_router=Mock(return_value=reply),
        ask_check=None,
        rank=Mock(return_value=[
            HybridResult(1.0, passage, ("semantic",))
            for passage in reversed(passages)
        ]),
        retrieval_count=2,
        confirm=Mock(return_value=PLAN_CHOICE_QUICK),
        write=Mock(return_value=(
            'It is "implemented in MATLAB with C++" [1].'
        )),
        progress=Mock(),
        done=Mock(),
        trace=SimpleNamespace(emit=Mock(), include_content=True),
        trace_turn_id="test",
        model_id="fake",
    )
    bind_sources(context)
    return context


class TestFindFact(unittest.TestCase):
    """Verify independent configuration and offline functionality."""

    def test_registry_uses_package_entry_points(self) -> None:
        """Resolve parser and runner to the packaged implementation.

        """

        assert_registry_entry(
            self, "find_fact", tool
        )

    def test_packaged_defaults_and_project_type_overrides(self) -> None:
        """Use the tool-local JSON when settings are not supplied.

        """

        assert_packaged_defaults(
            self, tool, tool.FactSettings,
        )

    def test_invalid_project_type_settings(self) -> None:
        """Reject out-of-range, mistyped and unknown overrides.

        """

        invalid_settings = (
            {'part_tokens': 15},
            {'max_model_calls': 0},
            {"unknown": True},
        )
        for values in invalid_settings:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    tool.parse_settings(values, "example")

    def test_fact_prompts_distinguish_quick_and_full(self) -> None:
        """Distinguish ranked passages from complete-document notes.

        """

        _, full = tool.fact_prompt(
            "Which parameter?", [("paper.md", ["[3] value 12"])],
            None,
        )
        _, quick = tool.fact_prompt(
            "Which parameter?", [("paper.md", ["[3] value 12"])],
            "Be brief", quick=True,
        )
        self.assertIn("Notes by document", full)
        self.assertIn("Passages by document", quick)
        self.assertIn("Be brief", quick)
        system, empty = tool.fact_prompt(
            "Which parameter?", [("paper.md", [])], None,
        )
        self.assertIn("give no passage", empty)
        self.assertNotRegex(system + empty, r"\[\d+\]")

    def test_evidence_uses_only_valid_bounded_citations(self) -> None:
        """Reject oversized ranges without admitting partial evidence.

        """

        self.assertEqual(_cited("Found [1, 3-9]", 3), {1})
        self.assertEqual(_cited("Found [1-99999999]", 2), set())
        self.assertEqual(_cited("Found [1–2]", 2), {1, 2})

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

    def test_quick_answer_ranks_when_no_passage_has_the_terms(self) -> None:
        """Answer from ranked passages when the exact terms are absent.

        """

        passages = [
            chunk("a", "Introduction to brain networks.", path="a.md"),
            chunk("b", "Graph measures and statistics.", path="a.md"),
            chunk("c", "Implemented in MATLAB with C++ parts.", path="a.md"),
        ]
        question = "Which languages does metadata table C6 list?"
        context = _quick_context(passages, ["metadata table C6"])
        context.instruct = InstructionContext(
            "Project", "Intent", (
                ("evidence_available", "Evidence marker."),
                ("evidence_unavailable", "No evidence marker."),
                ("multiple_sources", "Multiple sources marker."),
                ("incomplete_coverage", "Coverage marker."),
            ),
        ).compose

        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )

        context.write.assert_called_once()
        self.assertTrue(context.write.call_args.args[0].startswith(
            "Project\n\nIntent\n\n"
        ))
        system = context.write.call_args.args[0]
        self.assertIn("Evidence marker.", system)
        self.assertIn("Coverage marker.", system)
        self.assertNotIn("No evidence marker.", system)
        self.assertNotIn("Multiple sources marker.", system)
        prompt = context.write.call_args.args[1]
        self.assertIn("Passages by document", prompt)
        # Ranked passages are numbered 1, 2... in reading order.
        self.assertIn("[1] Graph measures", prompt)
        self.assertIn("[2] Implemented in MATLAB", prompt)
        self.assertNotIn("Introduction to brain networks", prompt)
        # The quote is in passage [2], so the citation moves there.
        self.assertIn('C++" [2].', result.answer)
        self.assertEqual(
            result.summary["quote_citations"], {"moved": 1, "unplaced": 0}
        )
        self.assertIn("best-ranked passages", result.answer)
        self.assertIn("“metadata table C6”", result.answer)
        self.assertEqual(
            result.summary["terms_without_hits"], ["metadata table C6"]
        )
        self.assertEqual(
            [(item["citation"], item["text"]) for item in result.evidence],
            [(2, "Implemented in MATLAB with C++ parts.")],
        )
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.quick_label, "Quick answer")
        self.assertIn("No passage mentions", plan.quick_note)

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

    def test_only_the_answer_receives_project_instructions(self) -> None:
        """Read 130 Q2's files literally; compose only the final answer."""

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

    def test_empty_notes_activate_no_evidence(self) -> None:
        """A completed read without cited notes is not citable evidence."""

        passages = [chunk("a", "Implemented in MATLAB.", path="a.md")]
        context = _quick_context(passages, ["MATLAB"])
        context.ask_model = Mock(return_value="NOTHING")
        context.write.return_value = "Not found in the examined text."
        context.instruct = InstructionContext(conditional=(
            ("evidence_available", "Evidence marker."),
            ("evidence_unavailable", "No evidence marker."),
            ("incomplete_coverage", "Coverage marker."),
        )).compose
        result = tool.run(
            tool.FactSettings(), ToolRequest("MATLAB?", "MATLAB?"), context,
        )
        self.assertEqual(result.summary["passages_read"], 1)
        system, prompt, _ = context.write.call_args.args
        self.assertIn("No evidence marker.", system)
        self.assertNotIn("Evidence marker.", system)
        self.assertIn("Coverage marker.", system)
        self.assertNotRegex(system + prompt, r"\[\d+\]")
        self.assertFalse(result.evidence)

    def test_quick_plan_estimates_optional_extra_page(self) -> None:
        """Show a worst-case passage count before the user confirms."""

        passages = [
            chunk(str(i), f"Passage number {i}", path="paper.md")
            for i in range(5)
        ]
        context = _quick_context(passages, [])
        context.retrieval_count = 2
        context.ask_check = Mock(return_value="yes")
        tool.run(
            tool.FactSettings(), ToolRequest("Which?", "Which?"),
            context,
        )
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.quick_items, 4)
        self.assertIn("up to 4 passages", plan.quick_note)
        self.assertGreater(plan.quick_seconds, 0)
        context.ask_check.assert_called_once()

    def test_quick_search_zero_disables_check(self) -> None:
        """One extra page is a default, not a mandatory model call."""

        passages = [
            chunk(str(i), f"Passage number {i}", path="paper.md")
            for i in range(5)
        ]
        context = _quick_context(passages, [])
        context.ask_check = Mock(return_value="no")
        result = tool.run(
            tool.FactSettings(extra_searches=0),
            ToolRequest("Which?", "Which?"), context,
        )
        context.ask_check.assert_not_called()
        self.assertEqual(result.summary["extra_searches"], 0)
        self.assertEqual(context.confirm.call_args.args[0].quick_items, 2)

    def test_quick_answer_reads_further_when_not_enough(self) -> None:
        """Add the next-ranked passages when the router says no.

        """

        passages = [
            chunk("a", "Introduction to brain networks.", path="a.md"),
            chunk("b", "Graph measures and statistics.", path="a.md"),
            chunk("c", "Implemented in MATLAB with C++ parts.", path="a.md"),
        ]
        question = "Which languages are used?"
        context = _quick_context(passages, [])
        context.retrieval_count = 1
        context.ask_check = Mock(return_value="No.")

        result = tool.run(
            tool.FactSettings(), ToolRequest(question, question), context
        )

        prompt = context.write.call_args.args[1]
        self.assertIn("[1] Graph measures", prompt)
        self.assertIn("[2] Implemented in MATLAB", prompt)
        self.assertEqual(result.summary["extra_searches"], 1)
        check = context.ask_check.call_args.args[1]
        self.assertIn("not the whole documents", check)
        self.assertIn("[1] Implemented in MATLAB", check)
        self.assertNotIn("Graph measures", check)
        context.ask_router.assert_called_once()  # Only to name terms.


if __name__ == "__main__":
    unittest.main()
