"""Test deterministic compact context independently of model generation.

The tests use saved-turn fixtures and the existing history selector.
They verify the new channel's eligibility, boundaries, rendering and
aggregate estimate without changing source or conversation state.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import Mock, patch
import unittest

from kilin import answering
from kilin._chat_context import CompactChatContext, build_chat_context
from kilin.project_type import (
    HISTORY_POLICY_NONE,
    HISTORY_POLICY_RECENT,
    HISTORY_POLICY_RELEVANT,
    project_type,
)
from kilin.retrievals.document_reading import estimate_tokens
from tests.kilin._rag_support import _evidence, _turn


class TestCompactChatContext(unittest.TestCase):

    def setUp(self):
        self.project = project_type("code")

    def build(self, turns, **options) -> CompactChatContext:
        """Construct a section with deterministic default test inputs."""

        return build_chat_context(
            turns,
            self.project,
            **{
                "history_policy": HISTORY_POLICY_RELEVANT,
                "enabled": True,
                "max_tokens": 512,
                **options,
            },
        )

    def assert_empty(self, result, reason):
        """Check that an absent section has no prompt or provenance cost."""

        self.assertEqual(result.text, "")
        self.assertEqual(result.turn_ids, ())
        self.assertEqual(result.summary_models, ())
        self.assertEqual(result.estimated_tokens, 0)
        self.assertEqual(result.reason, reason)

    def test_reuses_saved_summary_and_preserves_user_text(self):
        turn = _turn(
            "Original question",
            "Original complete answer. Further information.",
            (_evidence(path="secret/source.pdf", text="Raw evidence"),),
            parameters={
                "representation": {
                    "turn_id": 92,
                    "question": " What does [1] mean?\n  ångström 中文 ",
                    "summary": "<think>hidden</think>Answer [2, 3].\n  Δ.",
                    "sources": ["source.pdf:func"],
                    "summary_model": "local/router",
                }
            },
        )
        saved = deepcopy(turn)
        result = self.build([turn])
        self.assertEqual(result.turn_ids, (1,))
        self.assertEqual(result.summary_models, ("local/router",))
        self.assertEqual(
            result.text,
            (
                "EARLIER CHAT CONTEXT (compact excerpts; not source evidence)"
                "\n\nEarlier turn 1\n"
                "User: What does [1] mean? ångström 中文\n"
                "Assistant excerpt: Answer. Δ."
            ),
        )
        self.assertNotIn("hidden", result.text)
        self.assertNotIn("source.pdf", result.text)
        self.assertNotIn("Raw evidence", result.text)
        self.assertNotIn("local/router", result.text)
        self.assertNotIn(turn.conversation_turn_uuid, result.text)
        self.assertEqual(turn, saved)
        with self.assertRaises(FrozenInstanceError):
            result.text = "replacement"

    def test_uses_existing_first_sentence_for_invalid_representation(self):
        valid = {
            "turn_id": 25,
            "question": "Saved Q",
            "summary": "Saved answer",
            "sources": [],
        }
        malformed = (
            None,
            "malformed",
            {},
            {**valid, "question": None},
            {**valid, "question": "   "},
            {**valid, "summary": None},
            {**valid, "summary": "A" * 201},
            {**valid, "sources": ["x", 1]},
            {**valid, "sources": ["x"] * 6},
            {**valid, "question": "Q" * 201},
        )
        for representation in malformed:
            with self.subTest(representation=representation):
                turn = _turn(
                    "  Actual question\nsecond line ",
                    "<think>hidden</think>Actual first [1]. Second.",
                    parameters={"representation": representation},
                )
                previous = deepcopy(turn.parameters)
                result = self.build([turn])
                self.assertEqual(result.turn_ids, (1,))
                self.assertIn("User: Actual question second line", result.text)
                self.assertTrue(
                    result.text.endswith("Assistant excerpt: Actual first.")
                )
                self.assertEqual(result.summary_models, (None,))
                self.assertEqual(turn.parameters, previous)

    def test_unusable_saved_summary_falls_back_to_original(self):
        for summary in (
            "  ",
            "[1, 2]",
            "<think>private</think>",
            "<think>unfinished",
            "private</think>",
        ):
            with self.subTest(summary=summary):
                turn = _turn(
                    "Actual question",
                    "Visible first sentence. Visible second sentence.",
                    parameters={
                        "representation": {
                            "turn_id": 5,
                            "question": "Saved question",
                            "summary": summary,
                            "sources": [],
                            "summary_model": "router",
                        }
                    },
                )
                result = self.build([turn])
                self.assertTrue(
                    result.text.endswith(
                        "User: Actual question\n"
                        "Assistant excerpt: Visible first sentence."
                    )
                )
                self.assertEqual(result.summary_models, (None,))

    def test_absent_representation_preserves_existing_excerpt_limits(self):
        turn = _turn(
            "Q" * 250,
            "<think>hidden</think>" + "A" * 250 + ". Second sentence.",
        )
        result = self.build([turn])
        self.assertEqual(result.text.splitlines()[-2], "User: " + "Q" * 200)
        self.assertEqual(
            result.text.splitlines()[-1], "Assistant excerpt: " + "A" * 200
        )
        self.assertNotIn("representation", turn.parameters)
        self.assertEqual(result.summary_models, (None,))

    def test_saved_summary_cannot_resurrect_unusable_answer(self):
        representation = {
            "turn_id": 1,
            "question": "Saved question",
            "summary": "Saved summary",
            "sources": [],
        }
        turns = [
            _turn("Q1", "   "),
            _turn("Q2", "[1, 2] [source]"),
            _turn("Q3", "<think>secret</think>"),
            _turn("Q4", "<think>unfinished"),
            _turn(
                "Q5",
                "Draft",
                parameters={
                    "completion": {"status": "incomplete"},
                },
            ),
            _turn(" ", "Nonempty reply"),
            _turn("Q7", "Answer", parameters={"completion": None}),
        ]
        for number, original in enumerate(turns, 1):
            with self.subTest(number=number):
                turn = replace(
                    original,
                    parameters={
                        **original.parameters,
                        "representation": representation,
                    },
                )
                result = self.build([turn])
                self.assert_empty(result, "no_eligible_turns")
                self.assertEqual(result.omitted_count, 1)
        # Partial tool output retains the baseline history eligibility.
        turn = _turn(
            "Q",
            "Partial result.",
            parameters={
                "completion": {"status": "partial"},
                "representation": representation,
            },
        )
        result = self.build([turn])
        self.assertEqual(result.turn_ids, (1,))
        self.assertIn("Saved summary", result.text)

    def test_saved_intent_semantics_take_precedence(self):
        turns = [
            _turn(
                "Ignored saved route",
                "A",
                parameters={
                    "intent": "code_explanation",
                    "intent_history_policy": "none",
                    "intent_retrieval_mode": "none",
                    "intent_tool_used": False,
                },
            ),
            _turn(
                "Ignored current fallback",
                "A",
                parameters={
                    "intent": "small_talk",
                },
            ),
            _turn(
                "Eligible saved route",
                "A",
                parameters={
                    "intent": "small_talk",
                    "intent_history_policy": "relevant",
                    "intent_retrieval_mode": "none",
                    "intent_tool_used": False,
                },
            ),
            _turn(
                "Eligible tool",
                "A",
                parameters={
                    "intent_history_policy": "none",
                    "intent_retrieval_mode": "none",
                    "intent_tool_used": True,
                },
            ),
            _turn(
                "Eligible unknown intent",
                "A",
                parameters={
                    "intent": "retired_intent",
                },
            ),
        ]
        result = self.build(turns)
        self.assertEqual(result.turn_ids, (3, 4, 5))
        self.assertEqual(result.omitted_count, 2)
        self.assertNotIn("Ignored", result.text)
        self.assertIn("Eligible tool", result.text)

    def test_actual_history_pairs_expose_original_restored_positions(self):
        turns = [
            _turn("Q1 [1]", "<think>hidden</think>Visible [1]."),
            _turn("Q2", "<think>unfinished"),
            _turn(
                "Q3",
                "Incomplete.",
                parameters={
                    "completion": {"status": "incomplete"},
                },
            ),
            _turn("Q4", "Disliked."),
            _turn(
                "Q5",
                "Partial.",
                parameters={
                    "completion": {"status": "partial"},
                },
            ),
        ]
        numbers = [5, 1, 2, 3, 4]
        excluded = frozenset({4})
        pairs = list(
            answering._history_pairs(
                turns,
                numbers,
                excluded_turn_ids=excluded,
            )
        )
        self.assertEqual(
            pairs,
            [
                (5, "Q5", "Partial."),
                (1, "Q1 [1]", "Visible."),
            ],
        )
        self.assertEqual(
            answering.history_messages(
                turns,
                numbers,
                excluded_turn_ids=excluded,
            ),
            [
                {"role": "user", "content": "Q5"},
                {"role": "assistant", "content": "Partial."},
                {"role": "user", "content": "Q1 [1]"},
                {"role": "assistant", "content": "Visible."},
            ],
        )

    def test_relevant_adds_earlier_turns_including_standalone(self):
        turns = [_turn(f"Q{i}", f"A{i}") for i in range(1, 7)]
        for standalone, expected in (
            (True, (1, 2, 3, 4, 5)),
            (False, (1, 3, 4)),
        ):
            with self.subTest(standalone=standalone):
                decision = answering.RouteDecision(
                    "code_explanation",
                    standalone,
                    () if standalone else (2,),
                )
                selected = answering.select_history(
                    len(turns),
                    HISTORY_POLICY_RELEVANT,
                    2,
                    decision,
                )
                restored = list(answering._history_pairs(turns, selected))
                result = self.build(
                    turns,
                    restored_turn_ids={p[0] for p in restored},
                )
                self.assertEqual(result.turn_ids, expected)
                self.assertEqual(
                    result.omitted_count, len(turns) - len(expected)
                )

    def test_recent_window_is_never_widened_or_backfilled(self):
        turns = [
            _turn("Older decision", "A"),
            _turn("Older unrelated", "A"),
            _turn(
                "Incomplete",
                "A",
                parameters={
                    "completion": {"status": "incomplete"},
                },
            ),
            _turn("Disliked", "A"),
            _turn("Current recent", "A"),
        ]
        excluded = frozenset({4})
        recent = answering.select_history(
            len(turns),
            HISTORY_POLICY_RECENT,
            2,
            answering.RouteDecision("code_explanation", True),
            excluded_turn_ids=excluded,
        )
        self.assertEqual(recent, [3, 5])
        restored = list(
            answering._history_pairs(
                turns,
                recent,
                excluded_turn_ids=excluded,
            )
        )
        self.assertEqual([p[0] for p in restored], [5])
        result = self.build(
            turns,
            history_policy=HISTORY_POLICY_RECENT,
            recent_turn_ids=recent,
            restored_turn_ids={5},
            excluded_turn_ids=excluded,
        )
        self.assert_empty(result, "no_eligible_turns")
        self.assertEqual(result.omitted_count, 2)
        result = self.build(
            turns,
            history_policy=HISTORY_POLICY_RECENT,
            recent_turn_ids=[5, 3, 5],
            excluded_turn_ids=excluded,
        )
        self.assertEqual(result.turn_ids, (5,))
        self.assertNotIn("Older", result.text)

    def test_never_reads_turns_for_disabled_or_empty_policy(self):
        turns = Mock()
        turns.__len__ = Mock(side_effect=AssertionError("Read turns"))
        for options, reason in (
            ({"enabled": False}, "disabled"),
            ({"max_tokens": 0}, "zero_budget"),
            ({"history_policy": HISTORY_POLICY_NONE}, "history_none"),
        ):
            with self.subTest(options=options):
                result = self.build(turns, **options)
                self.assert_empty(result, reason)
                self.assertEqual(result.omitted_count, 0)
        turns.__len__.assert_not_called()

    def test_empty_chat_and_empty_recent_window(self):
        self.assert_empty(self.build([]), "no_candidates")
        self.assert_empty(
            self.build(
                [_turn()],
                history_policy=HISTORY_POLICY_RECENT,
            ),
            "no_candidates",
        )

    def test_exact_identity_and_authoritative_exclusion_deduplication(self):
        turns = [
            _turn("Identical question", "Identical answer.") for _ in range(5)
        ]
        result = self.build(
            turns,
            excluded_turn_ids={1},
            restored_turn_ids={3},
            memory_turn_uuids={
                turns[1].conversation_turn_uuid,
                turns[3].conversation_turn_uuid,
            },
        )
        self.assertEqual(result.turn_ids, (5,))
        self.assertEqual(result.omitted_count, 4)
        self.assertEqual(result.text.count("Identical question"), 1)
        # Identical text with a different UUID must not be deduplicated.
        result = self.build(
            turns,
            memory_turn_uuids={turns[1].conversation_turn_uuid},
        )
        self.assertEqual(result.turn_ids, (1, 3, 4, 5))

    def test_branch_local_committed_turns_and_inherited_identity(self):
        parent = [
            _turn("First", "A"),
            _turn("Second", "B"),
            _turn("Later parent decision", "C"),
        ]
        branch = [*parent[:2], _turn("New branch decision", "D")]
        result = self.build(
            branch,
            memory_turn_uuids={parent[0].conversation_turn_uuid},
            excluded_turn_ids={2},
        )
        self.assertEqual(result.turn_ids, (3,))
        self.assertIn("New branch decision", result.text)
        self.assertNotIn("Later parent decision", result.text)
        self.assertNotIn("First", result.text)
        self.assertNotIn("Second", result.text)

    def test_aggregate_budget_includes_heading_pairs_and_overhead(self):
        turns = [_turn("Q1", "A1"), _turn("Q2", "A2")]
        overhead = "\n\nHistorical guard.\n\nCURRENT REQUEST:\nQuestion."
        result = self.build(turns, overhead_text=overhead)
        expected = estimate_tokens(overhead + result.text)
        self.assertEqual(result.estimated_tokens, expected)
        self.assertEqual(result.turn_ids, (1, 2))
        exact = self.build(
            turns,
            max_tokens=expected,
            overhead_text=overhead,
        )
        self.assertEqual(exact, result)
        smaller = self.build(
            turns,
            max_tokens=expected - 1,
            overhead_text=overhead,
        )
        self.assertEqual(smaller.turn_ids, (2,))
        self.assertTrue(smaller.budget_limited)
        self.assertLessEqual(smaller.estimated_tokens, expected - 1)
        single = self.build(turns[1:], overhead_text=overhead)
        self.assert_empty(
            self.build(
                turns[1:],
                max_tokens=single.estimated_tokens - 1,
                overhead_text=overhead,
            ),
            "budget_exhausted",
        )
        self.assert_empty(
            self.build(
                turns,
                max_tokens=1,
                overhead_text=overhead,
            ),
            "budget_exhausted",
        )

    def test_skips_pair_that_cannot_fit_without_truncating_it(self):
        turns = [
            _turn("Older small", "Short answer."),
            _turn("Q" * 200, "A" * 200),
            _turn("Newest small", "Short answer."),
        ]
        expected = self.build(turns, excluded_turn_ids={2})
        limited = self.build(turns, max_tokens=expected.estimated_tokens)
        self.assertEqual(limited.turn_ids, (1, 3))
        self.assertEqual(limited.text, expected.text)
        self.assertTrue(limited.budget_limited)
        self.assertEqual(limited.omitted_count, 1)

    def test_long_chat_is_bounded_and_deterministic(self):
        turns = [_turn(f"Q{i:05d}", f"A{i:05d}.") for i in range(1000)]
        result = self.build(turns)
        self.assertEqual(result, self.build(turns))
        self.assertLessEqual(result.estimated_tokens, 512)
        self.assertGreater(len(result.turn_ids), 1)
        self.assertLess(len(result.turn_ids), len(turns))
        self.assertEqual(
            result.turn_ids,
            tuple(
                range(
                    len(turns) - len(result.turn_ids) + 1,
                    len(turns) + 1,
                )
            ),
        )
        self.assertEqual(
            result.omitted_count, len(turns) - len(result.turn_ids)
        )
        self.assertEqual(
            result.text.count("Assistant excerpt:"), len(result.turn_ids)
        )
        self.assertTrue(result.budget_limited)

    def test_construction_has_no_inference_or_filesystem_side_effects(self):
        turns = [
            _turn("Original question", "First. Second."),
            _turn("Other question", "Already complete."),
        ]
        before = deepcopy(turns)
        with (
            patch.object(answering, "summarize_answer") as summarize,
            patch.object(answering, "side_reply") as side,
            patch.object(Path, "open") as filesystem,
        ):
            result = self.build(turns)
        self.assertEqual(result.turn_ids, (1, 2))
        self.assertEqual(turns, before)
        summarize.assert_not_called()
        side.assert_not_called()
        filesystem.assert_not_called()

    def test_validation_rejects_bad_budget_flag_policy_and_positions(self):
        for options in (
            {"max_tokens": True},
            {"max_tokens": -1},
            {"max_tokens": 1.5},
            {"enabled": "true"},
            {"history_policy": "unknown"},
            {"history_policy": HISTORY_POLICY_RECENT, "recent_turn_ids": [0]},
            {"history_policy": HISTORY_POLICY_RECENT, "recent_turn_ids": [2]},
            {
                "history_policy": HISTORY_POLICY_RECENT,
                "recent_turn_ids": [True],
            },
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.build([_turn()], **options)


if __name__ == "__main__":
    unittest.main()
