"""Preserve core-owned timelines when serializing engine turns.

Tests use lightweight turn objects, without Qt or models.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.answer_timeline import AnswerTimeline, AnswerTimelineStep
from kilin.gui.engine import _turn_payloads
from kilin.rag import ConversationTurn


class TestAnswerTimelines(unittest.TestCase):
    """Receive recorded core timelines without GUI-side persistence."""

    def test_saved_timelines_return_with_their_turns(self) -> None:
        """Serialize the timeline already attached to each completed turn."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            timeline = AnswerTimeline(4200, (
                AnswerTimelineStep("routing", "Identifying intent", 1200),
                AnswerTimelineStep("generating", "Generating answer", 3000),
            ))
            first = ConversationTurn(
                "2026-10-07T10:00:00+00:00", "First?", "Yes.",
                (), {"usage": {"input_tokens": 1, "output_tokens": 2}},
                timeline,
            )
            second = ConversationTurn(
                "2026-10-07T10:05:00+00:00", "Second?", "No.",
                (), {}, None,
            )
            payloads = json.loads(json.dumps(_turn_payloads([
                first, second,
            ])))
            self.assertEqual(payloads[0]["timeline"], {
                "elapsed_ms": 4200,
                "steps": [
                    {"phase": "routing", "label": "Identifying intent",
                     "ms": 1200},
                    {"phase": "generating", "label": "Generating answer",
                     "ms": 3000},
                ],
            })
            self.assertEqual(payloads[0]["question"], "First?")
            self.assertEqual(payloads[0]["parameters"], first.parameters)
            self.assertIsNone(payloads[1]["timeline"])
            self.assertFalse(
                (root / "logs" / "answer_timelines.json").exists()
            )

    def test_without_timing_turns_keep_other_fields(self) -> None:
        """Preserve a valid answer lacking timing with a null timeline."""
        turn = ConversationTurn("t", "Q", "A", (), {"x": 1})
        self.assertEqual(_turn_payloads([turn]), [{
            "timestamp": "t", "question": "Q", "answer": "A",
            "evidence": (), "parameters": {"x": 1}, "timeline": None,
            "conversation_turn_uuid": turn.conversation_turn_uuid,
            "seed": None,
        }])
