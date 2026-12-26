"""Name chats, delete them, and count the tokens that they used."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest
from unittest.mock import patch

from kilin.conversations import ConversationStore
from tests.kilin._conversation_support import save_turns, saved_turn
from tests.kilin.gui._engine_support import EngineRecordingFixture


class TestChats(EngineRecordingFixture):

    def test_title_comes_from_the_model_or_else_the_question(self) -> None:
        reply = self.engine.session.router_reply
        for question, answered, title in (
            ("What is RFE?", "Recursive feature elimination",
             "Recursive feature elimination"),
            ("What is RFE?", 'Title: "Feature elimination"\nMore text',
             "Feature elimination"),
            ("What is RFE?", "[1, 2] Feature  elimination",
             "Feature elimination"),
            ("What is RFE?", "Help me understand RFE", "Understanding RFE"),
            # A sentence is no title. The question gives a better one.
            ("What are optical tweezers?",
             "This chat is about how optical tweezers work",
             "Understanding optical tweezers"),
            ("Compare the two force models of the paper with the data.",
             "", "Compare the two force models of"),
            ("Help me understand RFE", "Understanding me and RFE",
             "Understanding RFE"),
        ):
            with self.subTest(question=question, reply=answered):
                self.engine.create_conversation()
                reply.return_value = answered
                self._ask(question, effort="light")
                self.assertEqual(self.engine.active_conversation.name, title)
                names = [item["name"] for item in
                         self.events[-1]["conversations"]]
                self.assertIn(title, names)

    def test_only_the_first_answer_names_a_chat(self) -> None:
        self._ask("What is RFE?", effort="light")
        name = self.engine.active_conversation.name
        self.engine.session.router_reply.return_value = "Another"
        self._ask("And why?", effort="light")
        self.assertEqual(self.engine.active_conversation.name, name)

    def test_answer_stays_when_the_title_fails(self) -> None:
        name = self.engine.active_conversation.name
        self.engine.session.router_reply.side_effect = RuntimeError("model")
        turn = self._ask("What is RFE?", effort="light")
        self.assertEqual(self.engine.active_conversation.name, name)
        self.assertEqual(self.engine.session.turns, [turn])

    def test_failed_deletion_shows_the_chats_that_are_left(self) -> None:
        chat = self.engine.active_conversation.conversation_id
        self.events.clear()
        with patch.object(self.engine.conversation_store, "archive",
                          side_effect=OSError("disk error")):
            self.engine.delete_conversation(chat)
        self.assertEqual(
            [event["event"] for event in self.events],
            ["conversation_delete_started", "conversations", "error"])
        self.assertEqual(
            [item["conversation_id"] for item in
             self.events[1]["conversations"]], [chat])
        self.assertEqual(self.events[2]["message"], "disk error")
        self.assertEqual(
            self.engine.active_conversation.conversation_id, chat)

    def test_tokens_of_the_chat_and_of_the_project(self) -> None:
        def turn(read: object, written: object) -> dict:
            return saved_turn(parameters={"usage": {
                "input_tokens": read, "output_tokens": written}})

        self.engine.close()
        store = ConversationStore(self.workspace)
        first = store.create()
        shared = turn(100, 10)
        # A turn without a valid count is no part of the total.
        save_turns(store, first, [shared, turn(20, 2), turn(None, 5),
                                  turn(-1, 5), saved_turn()])
        branch = store.create()
        save_turns(store, branch, [shared, turn(3, 4)])
        damaged = store.create()
        store.state_path(damaged).write_text("{", encoding="utf-8")
        self.events.clear()
        with self.assertLogs("kilin.conversations", "WARNING"):
            self.engine.resume_project(
                str(self.workspace), first.conversation_id)
        self.assertEqual(self.events[-1]["usage"], {
            "chat": {"input_tokens": 120, "output_tokens": 12, "answers": 2},
            "project": {
                "input_tokens": 123, "output_tokens": 16, "answers": 3}})


if __name__ == "__main__":
    unittest.main()
