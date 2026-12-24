"""Verify how the desktop engine keeps a chat out of the project overview."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json

from kilin.conversation_memory.remembered import RememberedStore
from kilin.project_overview import outline_project
from tests.kilin.gui._engine_support import EngineRecordingFixture


class TestEngineRemembered(EngineRecordingFixture):

    def setUp(self) -> None:
        super().setUp()
        self._ask("What is measured?")
        self.chat = self.engine.active_conversation.conversation_id
        self.store = RememberedStore(self.workspace)

    def _change(self, operation="keep_out", **request):
        self.engine.change_remembered({
            "project": str(self.workspace), "conversation_id": self.chat,
            "operation": operation, "request_id": 3,
            "revision": self.store.load().revision, **request})
        event = json.loads(json.dumps(self.events[-1]))
        self.assertEqual((event["event"], event["request_id"]),
                         ("remembered", request.get("request_id", 3)))
        return event

    def test_chat_is_kept_out_and_taken_back_in(self) -> None:
        event = self._change()
        self.assertEqual(event, {
            "event": "remembered", "project": str(self.workspace),
            "conversation_id": self.chat, "request_id": 3,
            "revision": self.store.load().revision, "kept_out": [self.chat]})
        self.assertEqual(outline_project(self.workspace).chats, ())
        self.assertEqual(self._change("include")["kept_out"], [])
        self.assertEqual(len(outline_project(self.workspace).chats), 1)
        self.engine.close()
        started = self.project_details("gui.conversation.remembered.started")
        saved = self.project_details("gui.conversation.remembered.saved")
        self.assertEqual([(details["operation"], details["conversation_id"])
                          for details in started],
                         [("keep_out", self.chat), ("include", self.chat)])
        self.assertEqual([details["kept_out"] for details in saved],
                         [[self.chat], []])
        self.assertEqual(saved[0]["revision"], started[1]["expected_revision"])

    def test_refused_requests_change_nothing(self) -> None:
        for request, message in (
            ({"operation": "delete"}, "Invalid request"),
            ({"more": 1}, "Invalid request"),
            ({"project": "/other"}, "active project has changed"),
            ({"conversation_id": "conversation_other"}, "belong to"),
            ({"revision": None}, "SHA-256"),
            ({"revision": "0" * 64}, "changed since"),
        ):
            with self.subTest(request=request):
                self.assertIn(message, self._change(**request)["error"])
        self.engine._answering = True
        self.assertIn("Finish the current answer", self._change()["error"])
        self.engine._answering = False
        self.engine.change_remembered(None)
        self.assertIn("Invalid request", self.events[-1]["error"])
        self.assertFalse(self.store.path.exists())
        self.engine.close()
        self.assertIn("Open the requested project", self._change()["error"])
