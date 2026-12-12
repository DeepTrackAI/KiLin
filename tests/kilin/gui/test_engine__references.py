"""Preserve evidence previews and core-owned timelines in the GUI.

Tests use lightweight event and turn objects, without Qt or models.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from configparser import ConfigParser
from dataclasses import asdict
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.gui.engine import _turn_payloads
from kilin.gui._reference_preview import (
    _PreviewTurns, _ReferencePreviewCache, _preview_saved_evidence,
    _reference_context,
)
from kilin.answer_timeline import AnswerTimeline, AnswerTimelineStep
from kilin.rag import ConversationTurn, Evidence
from kilin.project import initialize_project


class TestReferencePreview(unittest.TestCase):
    """Source previews use saved evidence and show nearby lines."""

    def test_text_preview_highlights_only_the_cited_lines(self) -> None:
        """Highlight exactly the cited lines in a text preview."""
        preview = _reference_context(
            "first\nbefore\nmemory\ncapacity\nafter\n",
            "memory\ncapacity",
            3,
            4,
            False,
        )

        self.assertEqual(preview["start_line"], 3)
        self.assertEqual(preview["end_line"], 4)
        self.assertEqual(
            [
                line["number"]
                for line in preview["lines"]
                if line["highlighted"]
            ],
            [3, 4],
        )
        self.assertEqual(preview["lines"][1]["text"], "before")

    def test_pdf_preview_uses_the_recorded_page(self) -> None:
        """Keep saved PDF page and line highlighting together."""
        preview = _reference_context(
            "First page\n\fSecond page\nmemory\ncapacity\nlast\n",
            "memory\ncapacity",
            2,
            3,
            True,
            page=2,
        )

        self.assertEqual(preview["page"], 2)
        self.assertEqual(
            [
                line["number"]
                for line in preview["lines"]
                if line["highlighted"]
            ],
            [2, 3],
        )

    def test_preview_opens_only_saved_evidence(self) -> None:
        """Reject unknown citations and fall back to saved evidence."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            project = initialize_project(root / "project", "code")
            source = project.source
            file = source / "notes.md"
            file.write_text(
                "before\nmemory\ncapacity\nafter\n", encoding="utf-8"
            )
            evidence = Evidence(
                1,
                Path("notes.md"),
                2,
                3,
                None,
                "memory\ncapacity",
            )
            turns = _PreviewTurns()
            turns.set_active("chat", [{
                "conversation_turn_uuid": "a" * 32,
                "evidence": [dict(asdict(evidence), path="notes.md")],
            }])
            cache = _ReferencePreviewCache()
            item = turns.evidence("chat", "a" * 32, 0, 1)
            preview = _preview_saved_evidence(cache, project.root, item)
            self.assertEqual(preview["path"], "notes.md")
            self.assertEqual(preview["lines"][0]["text"], "before")
            with self.assertRaises(ValueError):
                turns.evidence("chat", "a" * 32, 0, 2)

            file.unlink()
            preview = _preview_saved_evidence(cache, project.root, item)
            self.assertIn("saved passage", preview["note"])
            self.assertTrue(
                all(line["highlighted"] for line in preview["lines"])
            )

    def test_invalid_source_root_uses_saved_passage_without_reading(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            project = initialize_project(root / "project", "code")
            outside = root / "outside"
            outside.mkdir()
            (outside / "notes.md").write_text("unrelated", encoding="utf-8")
            evidence = Evidence(1, Path("notes.md"), 1, 1, None, "saved")
            cache = _ReferencePreviewCache()
            original = project.source.with_name("original_sources")
            project.source.rename(original)
            project.source.symlink_to(outside, target_is_directory=True)
            for changed_profile in (False, True):
                with self.subTest(changed_profile=changed_profile):
                    if changed_profile:
                        project.source.unlink()
                        original.rename(project.source)
                        profile = project.root / "profile.ini"
                        config = ConfigParser()
                        config.read(profile, encoding="utf-8")
                        config.set("project", "source", str(outside))
                        with profile.open("w", encoding="utf-8") as stream:
                            config.write(stream)
                    with patch.object(cache, "read",
                                      side_effect=AssertionError(
                                          "Unexpected read")) as reader:
                        preview = _preview_saved_evidence(
                            cache, project.root, evidence,
                        )
                    reader.assert_not_called()
                    self.assertIn("saved passage", preview["note"])
                    self.assertEqual(preview["lines"][0]["text"], "saved")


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
        }])
