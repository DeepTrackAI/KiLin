"""Verify how the desktop engine changes what KíLín remembers."""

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
            "conversation_id": self.chat, "operation": "keep_out",
            "request_id": 3, "revision": self.store.load().revision,
            "kept_out": [self.chat]})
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

    def _entries(self):
        return [(entry.text, entry.role, entry.project)
                for entry in self.store.load().entries]

    def test_chat_is_named_after_its_first_question(self) -> None:
        settings = {"effort": {"model": 1, "search_depth": 0}}
        self.engine.create_conversation()
        name = self.engine.active_conversation.name
        self.assertTrue(name.startswith("Conversation "))
        for message in ("From now on, use metres.", "Remember that."):
            self._ask(message, **settings)
            self.assertEqual(self.engine.active_conversation.name, name)
        self._ask("What is measured?", **settings)
        self.assertEqual(
            self.engine.active_conversation.name, "Generated title")

    def test_message_is_remembered_extended_and_forgotten(self) -> None:
        turn = self._ask("Use metres from now on. We agreed on two lasers.")
        self.assertEqual([entry[0] for entry in self._entries()], [
            "Use metres from now on.", "We agreed on two lasers."])
        answered = next(event for event in reversed(self.events)
                        if event["event"] == "answered")
        # The page can show the entries before the next outline arrives.
        self.assertEqual(
            [(entry["text"], entry["question"], entry["number"])
             for entry in answered["remembered"]],
            [("Use metres from now on.", 2, 1),
             ("We agreed on two lasers.", 2, 2)])
        self.assertEqual(answered["revision"], self.store.load().revision)
        message = {"turn_uuid": turn.conversation_turn_uuid, "role": "user"}
        event = self._change("for_project", **message, number=1)
        self.assertEqual(self._entries(), [
            ("We agreed on two lasers.", "user", False),
            ("Use metres from now on.", "user", True)])
        self.assertEqual(
            [(entry["text"], entry["project"])
             for entry in event["remembered"]],
            [("We agreed on two lasers.", False),
             ("Use metres from now on.", True)])
        event = self._change("forget", **message, number=None)
        self.assertEqual((event["remembered"], event["forgotten"]), ([], [2]))
        self._change("remember", **message, number=None)
        self.assertEqual(len(self._entries()), 2)
        first = self.engine.session.turns[0]
        self._change("remember", turn_uuid=first.conversation_turn_uuid,
                     role="assistant", number=None)
        self.assertEqual(self._entries()[-1], (
            first.parameters["representation"]["summary"], "assistant",
            False))
        self.engine.close()
        started = self.project_details("gui.conversation.remembered.started")
        saved = self.project_details("gui.conversation.remembered.saved")
        self.assertEqual(
            [(details["operation"], details["role"], details["number"])
             for details in started],
            [("for_project", "user", 1), ("forget", "user", None),
             ("remember", "user", None), ("remember", "assistant", None)])
        self.assertEqual(
            [details["revision"] for details in saved[:-1]],
            [details["expected_revision"] for details in started[1:]])
        # The words stand in the chat, not in the trace.
        self.assertNotIn("metres", json.dumps([started, saved]))

    def test_refused_requests_change_nothing(self) -> None:
        message = {"turn_uuid": "0" * 32, "role": "user", "number": None}
        for request, reason in (
            ({"operation": "forget", **message}, "not remember this"),
            ({"operation": "for_project", **message}, "not remember this"),
            ({"operation": "remember", **message}, "belong to"),
            ({"operation": "remember", **message, "number": 1},
             "Invalid request"),
            ({"operation": "keep_out", **message}, "Invalid request"),
            ({"operation": "forget"}, "Invalid request"),
            ({"operation": "forget", "role": "user"}, "Invalid request"),
        ):
            with self.subTest(request=request):
                self.assertIn(reason, self._change(**request)["error"])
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
