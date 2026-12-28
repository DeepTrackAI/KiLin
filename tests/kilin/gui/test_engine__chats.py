"""Name chats, delete them, and count the tokens that they used."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import os
import unittest
from unittest.mock import patch

from kilin import _conversation_values
from kilin.conversation_format import read_conversation_json
from kilin.conversations import ConversationInfo, ConversationStore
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

    def test_only_changed_chats_are_read_for_the_tokens(self) -> None:
        """Do not read the whole project after every answer."""
        store = self.engine.conversation_store
        chats = [store.create() for _ in range(3)]

        def save(chat: ConversationInfo, answers: int) -> None:
            """Give a chat new answers, a long time ago."""
            save_turns(store, chat, [
                saved_turn(parameters={"usage": {
                    "input_tokens": 100, "output_tokens": 10}})
                for _ in range(answers)])
            os.utime(store.state_path(chat), ns=(0, 0))

        for chat in chats:
            save(chat, 1)
        read = []

        def note(text: str) -> dict[str, object]:
            """Count the files that are read."""
            read.append(text)
            return read_conversation_json(text)

        with patch.object(_conversation_values, "read_conversation_json",
                          side_effect=note):
            self._ask("What is RFE?")
            answered = [event for event in self.events
                        if event["event"] == "answered"][-1]
            self.assertEqual(answered["usage"]["project"]["answers"], 4)
            # The open chat is not read: the session has its turns.
            self.assertEqual(len(read), 3)
            self._ask("And why?")
            self.assertEqual(len(read), 3)
            save(chats[1], 2)
            store.state_path(chats[0]).unlink()
            totals = self.engine._usage_totals()
            self.assertEqual(len(read), 4)
        self.assertEqual(totals["chat"]["answers"], 2)
        self.assertEqual(totals["project"]["answers"], 5)
        # Nothing is kept of a file that is gone.
        self.assertEqual(len(self.engine._saved_tokens._values), 2)


if __name__ == "__main__":
    unittest.main()
