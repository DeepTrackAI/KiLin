"""Verify the data that the page gets about the outline of a chat.

The outline itself is covered by the tests of the core. Real saved turns and
project folders tell here that the event has everything the page draws, and
that a chat can be shown without its outline.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.gui import _outline
from kilin.gui._outline import saved_outline
from kilin.project import initialize_project
from tests.kilin._conversation_support import saved_turn


def _turn(number: int, question: str, answer: str, **parameters):
    """Build one saved turn whose identity shows its number."""

    return saved_turn(
        question, answer, turn_uuid=f"{number:012x}40008000000000000000",
        parameters={"intent": "question_answering",
                    "intent_history_policy": "relevant",
                    "intent_retrieval_mode": "search", **parameters})


class TestSavedOutline(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = initialize_project(
            Path(temporary.name).resolve() / "project", "literature").root
        self.turns = [
            _turn(1, "Which laser?", "The 532 nm laser is used [1]."),
            _turn(2, "How many samples?", "There are twelve samples."),
            _turn(3, "At which temperature?",
                  "The documents do not state the temperature.",
                  related_turn_ids=[1]),
        ]

    def test_data_of_the_event(self) -> None:
        data = json.loads(json.dumps(saved_outline(self.root, self.turns)))
        self.assertEqual(set(data), {
            "topics", "not_found", "questions", "markdown"})
        self.assertEqual(data["questions"], 3)
        self.assertEqual(
            [[(entry["number"], entry["question"], entry["status"])
              for entry in topic] for topic in data["topics"]],
            [[(1, "Which laser?", "answered"),
              (3, "At which temperature?", "not_found")],
             [(2, "How many samples?", "answered")]])
        first, missing = data["topics"][0]
        self.assertEqual(
            first["turn_uuid"], self.turns[0]["conversation_turn_uuid"])
        self.assertIn("532 nm", first["outcome"])
        self.assertEqual(missing["outcome"], "Not found in the documents")
        self.assertEqual(data["not_found"], [missing])
        self.assertTrue(data["markdown"].startswith("- **Which laser?**"))

    def test_chat_can_be_shown_without_its_outline(self) -> None:
        self.assertIsNone(saved_outline(self.root, None))
        self.assertIsNone(saved_outline(self.root / "other", self.turns))
        (self.root / "memory" / "feedback.json").write_text(
            "{", encoding="utf-8")
        self.assertIsNone(saved_outline(self.root, self.turns))
        with patch.object(_outline, "outline_conversation",
                          side_effect=KeyError("question")):
            self.assertIsNone(saved_outline(self.root, [{}]))


class TestViewedConversation(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.window = importlib.import_module("kilin.gui.window")
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("PySide6"):
                raise unittest.SkipTest("PySide6 is not installed") from error
            raise

    def _view(self, root, turns, outline):
        bridge = self.window.ChatBridge()
        bridge.project_root = root
        events = []
        bridge.event.connect(lambda raw: events.append(json.loads(raw)))
        with patch.object(self.window, "saved_conversation_turns",
                          return_value=turns), \
                patch.object(self.window, "saved_outline",
                             return_value=outline) as made:
            bridge.viewConversation("other")
        self.assertEqual([event["event"] for event in events],
                         ["conversation_viewed"])
        return events[0], made

    def test_outline_comes_with_the_turns(self) -> None:
        root, turns = Path("/project"), [_turn(1, "Question", "Answer")]
        event, made = self._view(root, turns, {"questions": 1})
        self.assertEqual((event["turns"], event["outline"]),
                         (turns, {"questions": 1}))
        made.assert_called_once_with(root, turns)

    def test_without_a_project(self) -> None:
        event, made = self._view(None, None, {"questions": 1})
        self.assertEqual((event["turns"], event["outline"]), (None, None))
        made.assert_not_called()

    def test_request_goes_to_the_engine(self) -> None:
        bridge, commands = self.window.ChatBridge(), []
        bridge.commandRequested.connect(commands.append)
        request = {"project": "/project", "conversation_id": "chat",
                   "request_id": 4}
        bridge.requestOutline(json.dumps(request))
        self.assertEqual(commands, [{"action": "outline",
                                     "request": request}])


if __name__ == "__main__":
    unittest.main()
