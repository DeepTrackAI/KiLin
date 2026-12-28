"""Verify that the desktop engine sends the outline of the open chat."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from unittest.mock import patch

from kilin import rag
from kilin.conversation_format import conversation_state
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.gui import engine
from kilin.gui._outline import saved_outline
from tests.kilin.gui._engine_support import EngineRecordingFixture, _nodes


class TestEngineOutline(EngineRecordingFixture):

    def _outline(self, **request):
        self.engine.outline({
            "project": str(self.workspace), "request_id": 7,
            "conversation_id":
                self.engine.active_conversation.conversation_id, **request})
        event = json.loads(json.dumps(self.events[-1]))
        self.assertEqual((event["event"], event["request_id"]),
                         ("outline", 7))
        return event

    def test_outline_of_the_open_chat(self) -> None:
        self.assertEqual(self._outline()["topics"], [])
        self._ask("What is measured?")
        self._ask("Which laser is used?")
        store = self.engine.conversation_store
        path = store.state_path(self.engine.active_conversation)
        before = path.read_bytes()
        with patch.object(rag.RAGSession, "_router_chat",
                          side_effect=AssertionError("No model")):
            event = self._outline()
        self.assertEqual(
            [topic[0]["question"] for topic in event["topics"]],
            ["What is measured?", "Which laser is used?"])
        self.assertEqual(event["questions"], 2)
        self.assertEqual(
            (event["project"], event["conversation_id"]),
            (str(self.workspace),
             self.engine.active_conversation.conversation_id))
        # Nothing is saved or recorded for it.
        self.assertEqual(path.read_bytes(), before)
        self.engine.close()
        self.assertFalse([node for node in _nodes(path)
                          if "outline" in node["event"]["event_type"]])

    def test_same_as_the_outline_of_the_saved_turns(self) -> None:
        """The window outlines a chat that is only read by itself."""

        self._ask("What is measured?")
        self._ask("And how?")
        disliked = self._ask("Which laser is used?")
        FeedbackStore(self.workspace).update(
            self.engine.active_conversation.conversation_id,
            disliked.conversation_turn_uuid, "assistant",
            saved=False, reaction="disliked")
        event = self._outline()
        self.assertEqual(
            [[entry["number"] for entry in topic]
             for topic in event["topics"]], [[1, 2]])
        state = conversation_state(json.loads(
            self.engine.conversation_store.state_path(
                self.engine.active_conversation).read_text("utf-8")))
        saved = saved_outline(self.workspace, state["turns"])
        self.assertEqual({key: event[key] for key in saved}, saved)

    def test_late_or_invalid_requests_get_an_error(self) -> None:
        for request in ({"project": "/other"}, {"conversation_id": "other"}):
            with self.subTest(request=request):
                event = self._outline(**request)
                self.assertEqual(event["error"], "The chat is not open.")
                self.assertNotIn("topics", event)
        self.engine.outline(None)
        self.assertTrue(self.events[-1]["error"])
        with patch.object(engine, "outline_data",
                          side_effect=ValueError("Damaged ratings")):
            self.assertEqual(self._outline()["error"], "Damaged ratings")
        self.engine.close()
        self.engine.outline({"project": str(self.workspace)})
        self.assertTrue(self.events[-1]["error"])
