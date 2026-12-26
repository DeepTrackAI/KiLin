"""Read saved chats in the window while the engine is busy.

The tests need PySide6, but no Qt application.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.conversation_format import new_conversation_session
from tests.kilin._conversation_support import (
    conversation_metadata,
    resumable_state,
    saved_turn,
)


class TestSavedConversationTurns(unittest.TestCase):
    """Qt reads a saved chat from its file, never from the engine."""

    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.read = staticmethod(importlib.import_module(
                "kilin.gui.window"
            ).saved_conversation_turns)
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("PySide6"):
                raise unittest.SkipTest("PySide6 is not installed") from error
            raise

    def _save(self, root: Path, name: str, state: dict) -> None:
        """Write one conversation file in the canonical format."""

        traces = root / "logs" / "traces"
        traces.mkdir(parents=True, exist_ok=True)
        payload = {"sessions": {
            "05_conversations": new_conversation_session(state)
        }}
        (traces / name).write_text(json.dumps(payload), encoding="utf-8")

    def test_turns_of_the_requested_chat_with_their_timing(self):
        """Keep each timeline stored within the matching saved turn."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            timing = {"elapsed_ms": 1200, "steps": [{
                "phase": "generating", "label": "Generating answer",
                "ms": 1200,
            }]}
            first = saved_turn("Q1", "A1", timestamp="t1", timeline=timing)
            second = saved_turn("Q2", "A2", timestamp="t2")
            self._save(root, "conversation_1.json", {
                **conversation_metadata("other"),
                **resumable_state([second]),
            })
            self._save(root, "conversation_2.json", {
                **conversation_metadata("wanted"),
                **resumable_state([first]),
            })
            turns = self.read(root, "wanted")
            self.assertFalse(
                (root / "logs" / "answer_timelines.json").exists()
            )
        self.assertEqual(turns, [first])

    def test_missing_or_unreadable_chats_give_none(self):
        """An unknown ID or a broken file is not shown as an empty chat."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertIsNone(self.read(root, "wanted"))
            traces = root / "logs" / "traces"
            traces.mkdir(parents=True)
            (traces / "conversation_bad.json").write_text("{", "utf-8")
            self.assertIsNone(self.read(root, "wanted"))
            self._save(root, "conversation_3.json", {
                **conversation_metadata("wanted"),
                **resumable_state(), "turns": "not a list",
            })
            self.assertIsNone(self.read(root, "wanted"))


if __name__ == "__main__":
    unittest.main()
