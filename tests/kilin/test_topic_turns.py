"""Choose the earlier turns that concern a topic.

The chats are short versions of those with which the choice was measured: the
user decides, changes a decision, and goes on without naming the topic again.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.about_chat import OTHER_CHATS, PROJECT
from kilin.topic_turns import (
    SavedChat, SavedTurn, choose_turns, is_about, passage_about, says,
)


def _chat(name, *turns, day=1):
    """Build a chat from questions, answers and related positions."""
    return SavedChat(name, name, tuple(
        SavedTurn(number, f"{name}-{number}", question, answer,
                    related=tuple(related),
                    timestamp=f"2026-12-{day:02d}T12:{number:02d}:00Z")
        for number, (question, answer, *related) in enumerate(turns, 1)))


def _others(*chats):
    return lambda: chats


def _not_read():
    raise AssertionError("The other chats are not needed.")


class TestWordsOfATopic(unittest.TestCase):

    def test_ending_of_a_word_does_not_matter(self) -> None:
        for text, topic in (
            ("Two studies are planned.", "study"),
            ("One study is planned.", "studies"),
            ("We take the lenses.", "lens"),
            ("Three buses came.", "bus"),
            ("The phase is new.", "phases"),
            ("The calibrations are done.", "calibration"),
            ("Weigh the mass.", "mass"),
            ("One series is missing.", "series"),
            ("Take one GPU.", "GPUs"), ("The movie is short.", "movies"),
            ("It dries slowly.", "dry"), ("Tie it.", "ties"),
            ("Take the box.", "boxes"), ("Take the dish.", "dishes"),
            ("An arch of stone", "arches"), ("The echo is loud.", "echoes"),
            ("A note, please.", "notes"), ("She is a chemist.", "chemistry"),
            ("The lampshade is new.", "lamp"),
        ):
            with self.subTest(text=text, topic=topic):
                self.assertTrue(is_about(text, topic))
        for text, topic in (
            ("Read the label.", "lab"), ("Take the map.", "sea ice"),
            ("Anything", ""), ("It takes time.", "Tim"),
            ("The same again.", "Sam"), ("It is not here.", "notes"),
            ("The plan is new.", "planes"), ("A linear scale.", "lines"),
            ("Two experiments", "experiences"), ("Up to now", "toe"),
        ):
            with self.subTest(text=text, topic=topic):
                self.assertFalse(is_about(text, topic))

    def test_other_forms_of_a_word(self) -> None:
        for one, other in (
            ("We heat the room.", "heating"), ("Mix the powder.", "mixing"),
            ("Cut the wire.", "cutting"), ("Who calls?", "calling"),
            ("We measure twice.", "measurements"),
            ("They observe the bees.", "observation"),
            ("The balance is calibrated.", "calibration"),
            ("How thick is it?", "thickness"), ("It is humid.", "humidity"),
            ("We pay in May.", "payment"), ("Is it dry?", "dryness"),
            ("Copy the file.", "copied"), ("It has dried.", "drying"),
            ("The water is pure.", "purity"), ("Wire the lamp.", "wiring"),
            ("Code it in R.", "coding"), ("Close the door.", "closing"),
            ("Place the lamp.", "placing"), ("Take a sample.", "sampling"),
        ):
            with self.subTest(one=one, other=other):
                self.assertTrue(is_about(one, other))
        self.assertTrue(is_about("It was heated.", "heating"))
        # Other words, although they begin in the same way.
        for text, topic in (
            ("Even so.", "evening"), ("Set it to 3.", "settings"),
            ("It was found.", "foundation"), ("The plan is new.", "plants"),
            ("Come in.", "comments"), ("It is based on two.", "base"),
            ("Our project is new.", "projection"),
            ("The state is new.", "station"), ("There it is.", "thermos"),
            ("She is an expert.", "experiment"),
        ):
            with self.subTest(text=text, topic=topic):
                self.assertFalse(is_about(text, topic))

    def test_name_of_one_letter(self) -> None:
        for text, topic, named in (
            ("The statistics are done in R.", "R", True),
            ("We write C++.", "C++", True), ("We write C++.", "C#", False),
            ("We write C#.", "C#", True), ("Is C faster?", "C", True),
            ("Is C faster?", "C#", False), ("We have 7.", "7", True),
            ("At 20 \u00b0C", "C", False), ("Take a red one.", "R", False),
            ("Cs is heavy.", "C", False),
            ("r is 3.", "R", False),
        ):
            with self.subTest(text=text, topic=topic):
                self.assertIs(is_about(text, topic), named)

    def test_words_as_the_question_has_them(self) -> None:
        for question, answer, stands in (
            ("The black and  White\npaint is dry.", "", True),
            ("Which paint is dry?", "Black and white paints are.", True),
            ("The white and black paint is dry.", "", False),
            ("A blackened pan", "and white paint", False),
            ("Is pitchblack and white paint cheap?", "", False),
        ):
            with self.subTest(question=question, answer=answer):
                self.assertIs(says(SavedTurn(1, "", question, answer),
                                   "black and white paint"), stands)

    def test_enough_words_of_a_longer_topic(self) -> None:
        # One of two words, but two of three or four.
        for text, topic, enough in (
            ("The red one.", "red laser", True),
            ("The red one.", "new red laser", False),
            ("A new red one.", "new red laser", True),
            ("The red one.", "big new red laser", False),
            ("A new red one.", "big new red laser", True),
            ("Site 7 is new.", "site 7", True),
            # A digit alone says nothing, unless it is the whole topic.
            ("We have 7 of them.", "site 7", False),
            ("It has 7 mm.", "7 mm", True), ("It has 5 mm.", "7 mm", False),
            ("It has 532 nm.", "532 nm laser", True),
        ):
            with self.subTest(text=text, topic=topic):
                self.assertIs(is_about(text, topic), enough)


class TestTurnsOfOneChat(unittest.TestCase):

    def setUp(self) -> None:
        self.chat = _chat(
            "Study",
            ("Which lasers are available?", "488 nm, 532 nm and 561 nm."),
            ("We will use the 532 nm laser.", "The dye absorbs at 529 nm."),
            ("How long can the exposure be?", "At most 25 ms."),
            ("With 25 ms, how many frames do we get?", "4,000 frames."),
            ("How many samples are planned?", "Twelve samples."),
            ("Let's make it fifteen.", "The plan has twelve.", 5),
            ("And why fifteen?", "For the statistics.", 6),
        )

    def _numbers(self, topic):
        return [turn.number for _, turn in choose_turns(
            self.chat, _not_read, topic)]

    def test_words_of_the_topic(self) -> None:
        self.assertEqual(self._numbers("laser"), [1, 2])
        # Another ending, and a word that only the user has.
        self.assertEqual(self._numbers("lasers"), [1, 2])
        self.assertEqual(self._numbers("frame"), [4])

    def test_words_of_the_saved_sentence(self) -> None:
        """It can name what the answer only means."""
        chat = SavedChat("", "", (SavedTurn(
            1, "a", "Is it new?", "Yes.", "The laser is new."),))
        self.assertTrue(choose_turns(chat, _others(), "laser"))

    def test_statement_that_goes_on_with_a_turn(self) -> None:
        self.assertEqual(self._numbers("samples"), [5, 6])

    def test_value_that_the_user_goes_on_with(self) -> None:
        self.assertEqual(self._numbers("exposure"), [3, 4])

    def test_only_the_same_value_after_the_topic_counts(self) -> None:
        def numbers(*turns):
            return [turn.number for _, turn in choose_turns(
                _chat("Values", *turns), _not_read, "laser")]

        laser = ("We take the laser.", "It has 25ms and 10 kHz.")
        self.assertEqual(numbers(
            laser, ("Is 25 ms enough?", "Yes."), ("And 10 KHZ?", "Yes."),
            ("Is 30 ms enough?", "No.")), [1, 2, 3])
        self.assertEqual(numbers(("Is 25 ms enough?", "Yes."), laser), [2])

    def test_only_values_that_stand_with_the_topic_count(self) -> None:
        chat = _chat(
            "Dye", ("When does the dye bleach?", "It takes 3 s. Then it "
                    "bleaches by 8 %\n- at an exposure of 25 ms"),
            ("With 25 ms, how long is it?", "100 s."),
            ("Is 8% too much?", "No."), ("Is 3 s enough?", "Yes."))
        for topic, numbers in (("bleaching", [1, 3]), ("exposure", [1])):
            with self.subTest(topic=topic):
                self.assertEqual([turn.number for _, turn in choose_turns(
                    chat, _others(), topic)], numbers)

    def test_only_a_statement_goes_on_with_what_the_user_named(self) -> None:
        for question, turns, expected in (
            ("We take the laser.", ("Make it two.", "Noted.", 1), [1, 2]),
            ("We take the laser.", ("Is it new? ", "Yes.", 1), [1]),
            ("What is new?", ("Make it two.", "Noted.", 1), [1]),
        ):
            with self.subTest(question=question, next=turns[0]):
                chat = _chat("Next", (question, "The laser."), turns)
                self.assertEqual([turn.number for _, turn in choose_turns(
                    chat, _others(), "laser")], expected)

    def test_units_and_small_words_do_not_count(self) -> None:
        self.assertEqual(self._numbers("561 nm laser"), [1, 2])
        self.assertEqual(self._numbers("532 nm"), [1, 2])

    def test_question_with_a_part_of_the_topic(self) -> None:
        """Half of the words is enough only if no turn has them all."""
        part = ("Test the pump of the boat.", "It works.")
        for turns, expected in (
            ([("Suggest two paint tests.", "Take a board."), part],
             [1]),
            ([part, ("What else can we do?", "Tests of the paint.")],
             [2]),
            ([part, ("Is the lamp new?", "Yes.")], [1]),
            # It is no reason to leave out what goes on with the topic.
            ([("Suggest two paint tests.", "Take 30 ml."), part,
              ("Is 30 ml enough?", "Yes.")], [1, 3]),
        ):
            with self.subTest(expected=expected, turns=turns):
                self.assertEqual(
                    [turn.number for _, turn in choose_turns(
                        _chat("Boat", *turns), _others(),
                        "paint tests")], expected)

    def test_what_the_user_told_about_a_part_of_the_topic(self) -> None:
        chat = SavedChat("", "Boat", (
            SavedTurn(1, "a", "Suggest two paint tests.", "A board."),
            SavedTurn(2, "b", "Test the pump.", "It works."),
            SavedTurn(3, "c", "We leave out the second test.", "Noted.",
                      told=True)))
        self.assertEqual([turn.number for _, turn in choose_turns(
            chat, _others(), "paint tests")], [1, 3])

    def test_at_most_the_best_ones(self) -> None:
        weaker = [(f"Laser {number}?", "Yes.") for number in range(1, 10)]
        for turns, best in (
            (weaker, [4, 5, 6, 7, 8, 9]),
            ([("We take the laser.", "The laser is new."), *weaker],
             [1, 6, 7, 8, 9, 10]),
        ):
            with self.subTest(best=best):
                self.assertEqual(
                    [turn.number for _, turn in choose_turns(
                        _chat("Long", *turns), _not_read, "laser")], best)

    def test_topic_that_does_not_come_up(self) -> None:
        self.assertEqual(
            choose_turns(self.chat, _others(), "coffee machine"), ())
        self.assertEqual(choose_turns(self.chat, _others(), ""), ())


class TestTurnsOfAProject(unittest.TestCase):

    def setUp(self) -> None:
        self.first = _chat(
            "First", ("We use an exposure of 25 ms.", "Noted."),
            ("Which camera?", "It is not stated."), day=1)
        self.second = _chat(
            "Second", ("We use an exposure of 10 ms.", "Noted."), day=2)
        self.mentioned = _chat(
            "Mentioned", ("What is planned?", "An exposure of 50 ms."),
            day=3)

    def _found(self, chat, topic, *others, **options):
        return [(origin.name, turn.number) for origin, turn in choose_turns(
            chat, _others(*others), topic, **options)]

    def test_other_chats_only_if_this_one_does_not_mention_it(self) -> None:
        self.assertEqual(
            self._found(self.second, "exposure", self.first),
            [("Second", 1)])
        empty = _chat("New")
        self.assertEqual(
            self._found(empty, "exposure", self.first, self.second),
            [("First", 1), ("Second", 1)])

    def test_words_of_the_user_go_before_those_of_kilin(self) -> None:
        self.assertEqual(
            self._found(self.mentioned, "exposure", self.first,
                        self.second),
            [("First", 1), ("Second", 1)])
        self.assertEqual(self._found(self.mentioned, "exposure"),
                         [("Mentioned", 1)])
        self.assertEqual(
            self._found(_chat("New"), "exposure", self.mentioned),
            [("Mentioned", 1)])

    def test_answers_of_this_chat_go_before_those_of_others(self) -> None:
        self.assertEqual(
            self._found(_chat("Here", ("And now?", "An exposure of 5 ms.")),
                        "exposure", self.mentioned),
            [("Here", 1)])

    def test_turn_of_this_chat_is_not_quoted_from_another(self) -> None:
        longer = SavedChat("Longer", "Longer", (
            *self.mentioned.turns,
            SavedTurn(2, "later", "We use an exposure of 10 ms.",
                      timestamp="2026-12-03T13:00:00Z")))
        self.assertEqual(
            self._found(self.mentioned, "exposure", longer),
            [("Longer", 2)])

    def test_question_that_names_the_project(self) -> None:
        self.assertEqual(
            self._found(self.second, "exposure", self.first, where=PROJECT),
            [("First", 1), ("Second", 1)])
        self.assertEqual(
            self._found(self.second, "exposure", self.first,
                        where=OTHER_CHATS), [("First", 1)])
        self.assertEqual(
            self._found(self.second, "exposure", where=OTHER_CHATS), [])

    def test_part_of_a_topic_that_another_chat_has(self) -> None:
        boat = _chat("Boat", ("Test the pump.", "It works."))
        bench = _chat("Bench", ("Suggest two paint tests.", "One."),
                      day=2)
        for where, chats in ((PROJECT, ["Bench"]), (OTHER_CHATS, ["Bench"])):
            with self.subTest(where=where):
                self.assertEqual([chat.name for chat, _ in choose_turns(
                    boat, _others(bench), "paint tests",
                    where=where)], chats)
        # This chat has a part of it, so the others are not read.
        self.assertEqual([chat.name for chat, _ in choose_turns(
            boat, _not_read, "paint tests")], ["Boat"])
        # A turn that this chat shares is not quoted from the other one, so
        # it leaves nothing out there.
        shared = SavedTurn(1, "x", "Is it done?", "The paint tests.")
        here = SavedChat("here", "Here", (shared,))
        there = SavedChat("there", "There", (
            shared, SavedTurn(2, "y", "Test the pump.", "It works.")))
        self.assertEqual([turn.number for _, turn in choose_turns(
            here, _others(there), "paint tests")], [2])

    def test_shared_turn_counts_once(self) -> None:
        branch = SavedChat("Branch", "Branch", (
            *self.first.turns,
            SavedTurn(3, "own", "Then we take 30 ms.", related=(1,),
                        timestamp="2026-12-04T12:00:00Z")))
        self.assertEqual(
            self._found(_chat("New"), "exposure", self.first, branch),
            [("First", 1), ("Branch", 3)])
        self.assertEqual(
            self._found(self.first, "exposure", branch, where=PROJECT),
            [("First", 1), ("Branch", 3)])
        # It is in the other chat, too.
        self.assertEqual(
            self._found(self.first, "exposure", branch, where=OTHER_CHATS),
            [("Branch", 1), ("Branch", 3)])

    def test_best_ones_of_all_chats(self) -> None:
        long = _chat("Long", *(
            (f"Exposure {number}?", "Yes.") for number in range(1, 7)),
            day=5)
        found = self._found(_chat("New"), "exposure", self.first, long)
        self.assertEqual(len(found), 6)
        self.assertEqual(found, sorted(found, key=lambda item: item[1]))


class TestLongMessage(unittest.TestCase):

    def test_message_that_fits_stays_as_it_is(self) -> None:
        text = "We take the\n561 nm laser."
        self.assertEqual(passage_about(f" {text} ", "laser"), text)
        self.assertEqual(passage_about("a" * 600, "laser"), "a" * 600)

    def test_beginning_and_what_concerns_the_topic(self) -> None:
        before, after = "Nothing special here. " * 60, " More remarks." * 60
        found = passage_about(
            f"{before}We take the 561 nm laser.{after}", "laser")
        self.assertLessEqual(len(found), 610)
        self.assertTrue(found.startswith("Nothing special here. "))
        self.assertIn(" \u2026 ", found)
        self.assertIn("We take the 561 nm laser.", found)
        self.assertTrue(found.endswith(" \u2026"))

    def test_beginning_is_enough(self) -> None:
        found = passage_about("The laser is new. " + "Remarks. " * 100,
                              "laser")
        self.assertEqual(found.count("\u2026"), 1)
        self.assertLessEqual(len(found), 602)
        # Also without the topic, which KíLín's answer names.
        self.assertEqual(
            passage_about("Remarks. " * 100, "laser").count("\u2026"), 1)

    def test_topic_at_the_very_end(self) -> None:
        found = passage_about("Remarks. " * 100 + "We take the laser.",
                              "laser")
        self.assertTrue(found.endswith("We take the laser."))
        # Another form of the word.
        found = passage_about("Remarks. " * 100 + "We heated the room.",
                              "heating")
        self.assertTrue(found.endswith("heated the room."))


if __name__ == "__main__":
    unittest.main()
