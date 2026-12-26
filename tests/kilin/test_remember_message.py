"""Remember a message by a click, from complete saved turns."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from kilin.answering import turn_representation
from kilin.conversation_format import new_conversation_session
from kilin.conversation_memory.remembered import (
    RememberedConflictError, RememberedStore,
)
from kilin.project import initialize_project
from kilin.remember_message import remember_message, words_to_remember
from tests.kilin._conversation_support import (
    conversation_metadata, resumable_state, saved_turn,
)

_UUID = "00000000000140008000000000000000"


def _turn(question, answer="It is 25 ms [1]. More.", summary=None,
          **parameters):
    """Build one saved turn, by default of a direct answer."""
    turn = SimpleNamespace(question=question, answer=answer, evidence=())
    return SimpleNamespace(
        question=question, answer=answer, evidence=[], parameters={
            "intent": "question_answering", "representation":
            turn_representation(turn, 1, summary=summary), **parameters})


class TestWordsToRemember(unittest.TestCase):

    def test_message_of_the_user(self) -> None:
        for message, words in (
            # What the message asks to remember, as if it were said again.
            ("Hi. From now on, use metres. Which laser is it?",
             [("From now on, use metres.", False)]),
            ("In this project, a pass means three calls.",
             [("In this project, a pass means three calls.", True)]),
            # All of any other message, without its attached files.
            ("The lamp is broken.\nIt was new.",
             [("The lamp is broken.\nIt was new.", False)]),
            ("Which lamp is it?\n\nAttached files:\n- sources/a.md\n"
             "- sources/b.md", [("Which lamp is it?", False)]),
        ):
            with self.subTest(message=message):
                self.assertEqual(
                    [tuple(entry) for entry in words_to_remember(
                        _turn(message), "user")], words)

    def test_sentence_of_an_answer(self) -> None:
        long = "The exposure is 25 ms " + "for this dye " * 20 + "."
        for summary, words in (
            (None, "It is 25 ms."),
            ("The exposure is 25 ms.", "The exposure is 25 ms."),
            # In full, although later routing sees only the beginning.
            (long, " ".join(long.split())),
        ):
            with self.subTest(summary=summary):
                self.assertEqual(
                    words_to_remember(_turn("How long?", summary=summary),
                                      "assistant"), ((words, False),))

    def test_answers_without_a_sentence(self) -> None:
        for turn in (
            _turn("What have we discussed?", about_chat={"kind": "covered"}),
            _turn("Always use metres.", intent="remembering"),
            _turn("It is 25 ms.", "It is 25 ms."),
        ):
            with self.subTest(question=turn.question):
                with self.assertRaisesRegex(ValueError, "no sentence to rem"):
                    words_to_remember(turn, "assistant")
        with self.assertRaises(ValueError):
            words_to_remember(_turn("Which?"), "router")


class TestRememberMessage(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = initialize_project(
            Path(temporary.name).resolve() / "study", "literature").root
        folder = self.root / "logs" / "traces"
        folder.mkdir(parents=True, exist_ok=True)
        turn = saved_turn("The lamp is broken.", "It is noted.",
                          turn_uuid=_UUID, parameters={
                              "intent": "question_answering"})
        (folder / "conversation_a.json").write_text(json.dumps({
            "sessions": {"05_conversations": new_conversation_session({
                **conversation_metadata("conversation_a", "a"),
                **resumable_state([turn])})}}), encoding="utf-8")
        self.store = RememberedStore(self.root)

    def test_both_messages_of_a_turn(self) -> None:
        for role in ("assistant", "user", "user"):
            saved = remember_message(self.root, "conversation_a", _UUID, role)
        self.assertEqual(
            [(entry.role, entry.text) for entry in saved.entries],
            [("assistant", "It is noted."), ("user", "The lamp is broken.")])
        self.assertEqual(self.store.load(), saved)

    def test_nothing_is_saved_for_a_wrong_request(self) -> None:
        for chat, turn in (("conversation_b", _UUID),
                           ("conversation_a", "0" * 32)):
            with self.assertRaisesRegex(ValueError, "does not belong"):
                remember_message(self.root, chat, turn, "user")
        with self.assertRaises(RememberedConflictError):
            remember_message(self.root, "conversation_a", _UUID, "user",
                             expected_revision="0" * 64)
        self.assertFalse(self.store.path.exists())


if __name__ == "__main__":
    unittest.main()
