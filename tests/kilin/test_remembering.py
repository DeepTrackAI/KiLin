"""Confirm what the user asked to remember, and choose what an answer gets."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.chat_answers import ABOUT_THE_CHAT
from kilin.conversation_memory.remembered import RememberedEntry
from kilin.regeneration import REPLACES_FIELD, compare_answer_settings
from kilin.project_type import project_type
from kilin.remembering import (
    REMEMBERING, Confirmation, PromptList, concerning, forgotten_turns,
    in_words, not_remembered,
)
from kilin.statements import intent_of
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

    def test_nothing_said_about_what_to_remember(self) -> None:
        self.assertRegex(Confirmation((), refused=True).text,
                         "^Nothing is remembered yet, because")

    def test_it_can_stand_for_an_answer_about_the_chat(self) -> None:
        confirmation = Confirmation((_GERMAN,))
        self.assertIs(confirmation.intent, REMEMBERING)
        self.assertEqual(
            (confirmation.shortcut, confirmation.activity,
             confirmation.asks, confirmation.numbers, confirmation.related,
             confirmation.parameters()),
            ("to_remember", "Saving what to remember", False, (), (), {}))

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


class TestPromptList(unittest.TestCase):

    ENTRIES = ("We decided to survey twelve sites.",
               "Always answer in German.")

    def _list(self, intent, entries=ENTRIES):
        return PromptList.for_intent(
            entries, intent_of(project_type("literature"), intent))

    def test_words_of_the_whole_list(self) -> None:
        """They were tested with five models; a change needs a new test."""

        self.assertEqual(self._list("question_answering").question, (
            "The user asked you to remember this, in these words:\n"
            "- We decided to survey twelve sites.\n"
            "- Always answer in German.\n\n"
            "Use it like this:\n"
            "- What it says about your answers (language, length, units, "
            "format, words) applies to this answer, unless the question "
            "itself asks for something else.\n"
            "- Everything else is settled by the user and counts more than "
            "the documents. If the documents say something else, give what "
            "the user settled first and then what the documents say. Only if "
            "the question asks what a document says, answer from the "
            "document.\n"
            "- It does not come from the documents: give it no citation "
            "number, and never write that a document, a file, the notes or "
            'the material says it. Write "you decided" or "as you told '
            'me".\n'
            "- If two of these contradict each other, the later one "
            "counts.\n"
            "- Leave out everything here that the question does not ask "
            "about."))

    def test_words_of_the_wishes(self) -> None:
        self.assertEqual(self._list("technical_summary").instructions, (
            "The user asked you to remember this, in these words:\n"
            "- Always answer in German.\n\n"
            "Use it like this:\n"
            "- What it says about your answers (language, length, units, "
            "format, words) applies to this answer, unless the question "
            "itself asks for something else.\n"
            "- If two of these contradict each other, the later one "
            "counts."))

    def test_what_each_kind_of_answer_gets(self) -> None:
        both, wish = self.ENTRIES, self.ENTRIES[1:]
        for intent, given, place in (
            ("question_answering", both, "both"),
            ("report_generation", both, "both"),
            ("rephrase_previous", both, "both"),
            ("fact_finding", both, "question"),
            ("document_reading", both, "question"),
            ("paper_overview", both, "question"),
            ("source_context", wish, "question"),
            ("technical_summary", wish, "instructions"),
            ("templated_project_report", wish, "instructions"),
            ("writing_check", wish, "instructions"),
            ("small_talk", wish, "instructions"),
            ("statement", wish, "instructions"),
            ("mention_listing", (), ""),
            ("assistant_help", (), ""),
        ):
            with self.subTest(intent=intent):
                chosen = self._list(intent)
                self.assertEqual(chosen.given, given)
                places = ("question", "instructions")
                self.assertEqual(
                    [name for name in places if getattr(chosen, name)],
                    [name for name in places if place in (name, "both")])
                if place == "both":
                    self.assertEqual(chosen.question, chosen.instructions)
                self.assertEqual(chosen.settled, both[:1]
                                 if given == both else ())
                self.assertEqual(chosen.wishes,
                                 self._list("small_talk").instructions)
        self.assertEqual(self._list("question_answering", ()), PromptList())

    def test_said_twice(self) -> None:
        self.assertEqual(
            in_words((_GERMAN, _METRES, Entry("always answer in german."))),
            (_METRES.text, "always answer in german."))


class TestConcerning(unittest.TestCase):
    """Entries and answers of the Remember test."""

    SITES = "We decided to survey twelve sites, six of each kind."
    POLES = "Remember that the poles are in the garage of the forester now."
    NIGHTS = "We agreed to record every site on five nights."
    WISH = "Never write 'passes', always say 'flights'."

    def _shown(self, question, answer):
        return concerning(
            (self.SITES, self.POLES, self.NIGHTS, self.WISH), question,
            answer)

    def test_entry_that_the_answer_repeats(self) -> None:
        self.assertEqual(self._shown(
            "How big is the survey?",
            "Rain matters [1]. The survey has 12 sites, six of each kind."),
            (self.SITES,))

    def test_entry_that_the_question_is_about(self) -> None:
        # The answer has only what the document says.
        self.assertEqual(self._shown(
            "Where are the poles?", "In the storage room [2]."),
            (self.POLES,))

    def test_share_of_the_words(self) -> None:
        # In the answer a number counts like two words.
        entry = "The boat stays at pier 7 in Motala."
        for question, answer, shown in (
            ("And then?", "The boat is at pier 7 in Motala [1].", True),
            ("And then?", "The boat stays at a pier in Motala.", False),
            ("And then?", "The boat stays. Pier 7 is in Motala.", False),
            ("And then?", "\"The boat stays.\" Pier 7 is in Motala.", False),
            ("Boat, pier, stay, lake, lamp?", "No idea.", True),
            ("Boat, pier, lake, lamp?", "No idea.", False),
        ):
            with self.subTest(question=question, answer=answer):
                self.assertEqual(concerning((entry,), question, answer),
                                 (entry,) if shown else ())

    def test_entry_that_the_answer_overlooks(self) -> None:
        march = "The survey begins in March, not in April."
        question = "From when to when does the survey run?"
        answer = "The survey runs from April to October [1]."
        self.assertEqual(
            concerning((march, self.POLES), question, answer), (march,))
        # It has to say something else, and one common word is not enough.
        for other in ("The survey runs until April [1].",
                      "The survey runs from May to October [1]."):
            with self.subTest(other=other):
                self.assertEqual(concerning((march,), question, other), ())

    def test_what_counts_as_overlooked(self) -> None:
        survey = ("The survey begins in March at the harbour, before the "
                  "first boat leaves the old pier.")
        boat = "The boat has 12 seats and a lamp."
        asked = "What about the survey, the boat, the wind and the sun?"
        for entry, question, answer, shown in (
            (survey, asked, "The survey begins in June at the harbour, "
             "before all else.", False),
            (survey, asked, "The survey begins in June at the harbour, "
             "before the boat.", True),
            (survey, asked, "The survey begins in March or June at the "
             "harbour, before the boat.", False),
            (survey, asked, "The survey begins at the harbour, before the "
             "boat.", False),
            (boat, asked, "The boat has 14 seats.", True),
            (boat, asked, "The boat has seats.", False),
            (boat, asked, "The boat is 14 years old.", False),
            (boat, "What about the sun?", "The boat has 14 seats.", False),
            (boat, "How do boat, seats, wind and sun fit?",
             "The boat has 14 seats.", False),
        ):
            with self.subTest(question=question, answer=answer):
                self.assertEqual(concerning((entry,), question, answer),
                                 (entry,) if shown else ())

    def test_entry_without_words_of_its_own(self) -> None:
        for entry in ("Remember this always.", self.WISH):
            with self.subTest(entry=entry):
                self.assertEqual(concerning((entry,), entry, entry), ())

    def test_other_entries(self) -> None:
        self.assertEqual(self._shown(
            "What was found in 2023?",
            "There were 21 flights per night at hedges [1]. Eight sites were "
            "recorded, and the poles were new [2]."), ())
        self.assertEqual(self._shown("Why?", ""), ())


if __name__ == "__main__":
    unittest.main()
