"""Confirm what the user asked to remember, and find what no longer holds."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.chat_answers import ABOUT_THE_CHAT
from kilin.conversation_memory.remembered import RememberedEntry
from kilin.regeneration import REPLACES_FIELD, compare_answer_settings
from kilin.remembering import (
    REMEMBERING, Confirmation, forgotten_turns, not_remembered,
)
from kilin.to_remember import Entry

_GERMAN = Entry("Always answer in German.")
_BLOOM = Entry("Never use the word 'bloom'.")
_METRES = Entry("In this project, depths are in metres.", True)


def _uuid(number):
    """Return a valid turn identity that shows its number."""
    return f"{number:012x}40008000000000000000"


class TestConfirmation(unittest.TestCase):

    def test_words_and_where_they_hold(self) -> None:
        for entries, text, summary in (
            ((_BLOOM,), "I'll remember this for this chat: \u201cNever use "
             "the word 'bloom'.\u201d", "for this chat."),
            ((_METRES,), "I'll remember this for the whole project: \u201cIn "
             "this project, depths are in metres.\u201d",
             "for the whole project."),
            ((_GERMAN, _BLOOM), "I'll remember this for this chat:\n\n"
             "- \u201cAlways answer in German.\u201d\n"
             "- \u201cNever use the word 'bloom'.\u201d", "for this chat."),
            ((_METRES, _GERMAN), "I'll remember this for this chat: "
             "\u201cAlways answer in German.\u201d\n\nI'll remember this for "
             "the whole project: \u201cIn this project, depths are in "
             "metres.\u201d", "for this chat."),
        ):
            with self.subTest(entries=entries):
                confirmation = Confirmation(entries)
                self.assertEqual(confirmation.text, text)
                self.assertEqual(confirmation.summary,
                                 f"KíLín remembers it {summary}")

    def test_no_place_for_more(self) -> None:
        confirmation = Confirmation((_GERMAN, _BLOOM), refused=True)
        self.assertEqual(confirmation.text, not_remembered((_GERMAN, _BLOOM)))
        self.assertTrue(confirmation.text.startswith(
            "This is not remembered: \u201cAlways answer in German.\u201d, "
            "\u201cNever"))
        self.assertIn("Remove one of them first.", confirmation.text)
        self.assertEqual(confirmation.summary,
                         "KíLín does not remember it.")

    def test_same_answer_with_any_settings(self) -> None:
        for intent in (REMEMBERING, ABOUT_THE_CHAT):
            state = compare_answer_settings(
                _uuid(1), {"intent": intent.intent_id, "temperature": 0.1},
                {"temperature": 0.9})
            self.assertEqual(state.reason, "same_answer")


class TestForgottenTurns(unittest.TestCase):

    def _forgotten(self, turns, *remembered):
        """Give the kinds of all turns, and those that have an entry."""
        return forgotten_turns(
            [(_uuid(number), {"intent": intent, **(
                {REPLACES_FIELD: _uuid(replaced)} if replaced else {})})
             for number, (intent, replaced) in enumerate(turns, 1)],
            [RememberedEntry(_uuid(number), "user", 1, "Text.")
             for number in remembered])

    def test_confirmations_without_an_entry(self) -> None:
        turns = [("remembering", 0), ("question_answering", 0),
                 ("remembering", 0)]
        self.assertEqual(self._forgotten(turns), {1, 3})
        self.assertEqual(self._forgotten(turns, 1), {3})
        self.assertEqual(self._forgotten(turns, 1, 3), frozenset())

    def test_regenerated_confirmation_has_the_entry_of_the_first(self):
        turns = [("remembering", 0), ("remembering", 1), ("remembering", 2)]
        self.assertEqual(self._forgotten(turns, 1), frozenset())
        self.assertEqual(self._forgotten(turns), {1, 2, 3})


if __name__ == "__main__":
    unittest.main()
