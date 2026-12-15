"""Verify dictionary-shaped tool evidence at the live source boundary."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import unittest
from unittest.mock import patch

from kilin import rag
from kilin.answering import RouteDecision
from kilin._evidence_provenance import _chunk_evidence
from kilin.source_views import SourceViewConflict
from kilin.tools import ToolResult, ToolUse
from kilin.tools._contract import ToolRequest
from kilin.tools.filter_results.tool import FilterSettings
from kilin.tools.show_source.tool import SourceSettings
from tests.kilin.test_rag__source_synchronization import _prepared


class TestToolSourceFreshness(unittest.TestCase):
    """Distinguish current evidence from explicitly historical excerpts."""

    def test_dictionary_shaped_current_evidence(self):
        with _prepared() as (session, _, a, b):
            chunk = session.chunks[0]
            evidence = _chunk_evidence(chunk, 1)
            outcome = ToolResult("Answer [1]", (evidence,), {})
            use = ToolUse("reference_check", object())
            with patch.object(rag, "run_tool", return_value=outcome):
                with patch.object(
                    session, "_verify_source_paths",
                    wraps=session._verify_source_paths,
                ) as verify:
                    actual = session._run_tool(
                        use, "Question", RouteDecision("test", True),
                        trace_turn_id=None, report_phase=lambda *a, **k: None,
                    )
                    self.assertEqual(actual, outcome)
                    self.assertEqual(verify.call_args.args[0], [chunk.path])

    def test_current_source_display_uses_real_registry(self):
        with _prepared() as (session, _, a, b):
            session.ask("Explain alpha.md", use_router=False)
            decision = RouteDecision("test", False, (1,), refers_back=True)
            with patch.object(rag, "side_reply", return_value="Explanation"):
                with patch.object(
                    session, "_verify_source_paths",
                    wraps=session._verify_source_paths,
                ) as verify:
                    result = session._run_tool(
                        ToolUse("show_source", SourceSettings()),
                        "Explain the saved item", decision,
                        trace_turn_id=None, report_phase=lambda *a, **k: None,
                    )
                    self.assertTrue(result.evidence)
                    self.assertEqual(result.summary["historical_passages"],
                                     [])
                    self.assertEqual(verify.call_args.args[0],
                                     [Path("alpha.md")])

    def test_removed_source_remains_available_as_saved_excerpt(self):
        with _prepared() as (session, _, a, b):
            session.ask("Explain alpha.md", use_router=False)
            turn = session.turns[-1]
            self.assertTrue(turn.evidence)
            self.assertTrue(all(item.path == Path("alpha.md")
                                for item in turn.evidence))
            a.unlink()
            session.ensure_sources_current()
            decision = RouteDecision("test", False, (1,), refers_back=True)
            for name, settings, response in (
                ("show_source", SourceSettings(), "Explanation"),
                ("filter_results", FilterSettings(), "1"),
            ):
                with self.subTest(tool=name), patch.object(
                    rag, "side_reply", return_value=response,
                ):
                    result = session._run_tool(
                        ToolUse(name, settings), "Explain the saved item",
                        decision, trace_turn_id=None,
                        report_phase=lambda *a, **k: None,
                    )
                    self.assertTrue(result.evidence)
                    self.assertEqual(result.evidence[0]["path"],
                                     Path("alpha.md"))

    def test_unavailable_live_evidence_still_fails(self):
        with _prepared() as (session, _, a, b):
            evidence = _chunk_evidence(
                next(c for c in session.chunks if c.path.name == a.name), 1
            )
            a.unlink()
            session.ensure_sources_current()
            result = ToolResult("Answer", (evidence,), {})
            with self.assertRaises(SourceViewConflict):
                session._verify_tool_result_sources(
                    ToolUse("reference_check", object()),
                    ToolRequest("Question", "Question"), result,
                )

    def test_historical_marker_cannot_authorize_invented_excerpt(self):
        with _prepared() as (session, _, a, b):
            session.ask("Explain alpha.md", use_router=False)
            earlier = session._earlier_turns(
                RouteDecision("test", False, (1,), refers_back=True)
            )
            chunk = next(c for c in session.chunks if c.path.name == a.name)
            evidence = _chunk_evidence(chunk, 1)
            result = ToolResult("Historical", (
                {**evidence, "text": "Not the recorded text"},
            ), {"turn": 1, "historical_passages": [1]})
            with self.assertRaises(SourceViewConflict):
                session._verify_tool_result_sources(
                    ToolUse("show_source", SourceSettings()),
                    ToolRequest("Question", "Question", earlier=earlier),
                    result,
                )


if __name__ == "__main__":
    unittest.main()
