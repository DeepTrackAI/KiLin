"""Recognize what a message asks KíLín to remember.

The messages are in ``tests/fixtures/messages``. They were written to measure
the rule, most of them before it was extended. What it takes by mistake or
misses is listed here, so that every change of the rule shows.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.conversation_memory.remembered import LONGEST_ENTRY
from kilin.to_remember import Entry, is_wish, only_points, to_remember

_MESSAGES = Path(__file__).parents[1] / "fixtures" / "messages"
_MISSED = (
    "For now and later: we only use data that Lena has checked.",
    "Until then, treat the results as preliminary.",
)
_TAKEN_BY_MISTAKE = (
    "We decided on the wrong lens last year, I'm afraid.",
    "In this project we have three data sets. Which one is the largest?",
    "From now on the text describes the second experiment.",
    "Describe the protocol that is used from now on.",
    "Remember to breathe!",
    "Let's always hope so.",
)


def _messages(name):
    """Read the messages of one file, without its comments."""
    return [line for line in (_MESSAGES / name).read_text(
        encoding="utf-8").splitlines() if line and line[0] != "#"]


class TestToRemember(unittest.TestCase):

    def _entries(self, message):
        """Return the words of the entries, which must exist."""
        found = to_remember(message)
        self.assertIsNotNone(found, message)
        return [entry.text for entry in found.entries]

    def test_messages_that_ask_for_it(self) -> None:
        messages = _messages("to_remember.txt")
        self.assertEqual(len(messages), 218)
        self.assertEqual(
            [text for text in messages if to_remember(text) is None], [])
        for message in _MISSED:
            self.assertIsNone(to_remember(message), message)

    def test_message_that_does_not_say_what(self) -> None:
        for message in (
            "Remember that.", "Please remember this!", "Don't forget that.",
            "Great, thanks! Keep this in mind, please.", "Remember it",
            "Could you remember that?", "Don\u2019t forget that.",
        ):
            self.assertTrue(only_points(message), message)
            self.assertIsNone(to_remember(message), message)
        for message in (
            "Always do it.", "The boat is in Motala. Remember that.",
            "Do you remember that?", "Remember that the boat is in Motala.",
            "Remember that. Which laser is it?", "Thanks!", "",
            "Remember that. " * 60, "Thanks! " * 62 + "Remember that.",
        ):
            self.assertFalse(only_points(message), message)

    def test_other_messages(self) -> None:
        messages = _messages("not_to_remember.txt")
        self.assertEqual(len(messages), 318)
        self.assertEqual(
            [text for text in messages if to_remember(text)], [])
        for message in _TAKEN_BY_MISTAKE:
            self.assertIsNotNone(to_remember(message), message)

    def test_whether_it_also_asks_for_something(self) -> None:
        for message, asks in (
            ("From now on, please answer in Swedish.", False),
            ("Always answer in German. What is the aim?", True),
            ("What is the aim? From now on, answer in German.", True),
            ("From now on, answer in German. Summarize paper_a.pdf.", True),
            # An explanation, or thanks, is no request.
            ("We've decided against it. It takes too long.", False),
            ("From now on, no headings. Otherwise it gets too long.", False),
            ("Thanks! From now on a bit shorter, please.", False),
            ("Could you please always answer in English?", False),
            # What "that" means is not in the message.
            ("Remember that. From now on we use metres.", True),
            ("From now on we use metres. (Is that fine?)", True),
        ):
            with self.subTest(message=message):
                self.assertIs(to_remember(message).asks, asks)

    def test_words_are_kept_with_what_explains_them(self) -> None:
        for message, entries in (
            ("OK, we agreed to submit in May. From now on call that the "
             "deadline.", ["OK, we agreed to submit in May.",
                           "From now on call that the deadline."]),
            ("We've decided against it. It takes too long.",
             ["We've decided against it. It takes too long."]),
            ("The laser is broken. From now on we use the red one.",
             ["The laser is broken. From now on we use the red one."]),
            # Next to a question, what stands in front can belong to it.
            ("The laser is broken. From now on we use the red one. Which "
             "filter fits it?", ["From now on we use the red one."]),
            ("Hi! From now on we use the red one. It is stronger. Which "
             "filter fits it?",
             ["From now on we use the red one. It is stronger."]),
            ("Our camera is the Zyla. Remember that. Which lens fits it?",
             ["Our camera is the Zyla. Remember that."]),
            ("From now on we use the red one. Please remember that.",
             ["From now on we use the red one. Please remember that."]),
            ("Always answer in German. From now on we use metres. They are "
             "shorter.", ["Always answer in German.",
                          "From now on we use metres. They are shorter."]),
            ("Always answer in German. From now on we use metres. Remember "
             "that.", ["Always answer in German.",
                       "From now on we use metres. Remember that."]),
            ("From now on we use metres. Note that the table has two parts. "
             "Compare them.",
             ["From now on we use metres. Note that the table has two "
              "parts."]),
            ("From now on use metres.\nHow deep is the lake?",
             ["From now on use metres."]),
            ("From now on:\n- use metres\n- answer in German",
             ["From now on: - use metres - answer in German"]),
            ("From now on we write to Dr. Smith. Is he at the lake?",
             ["From now on we write to Dr. Smith."]),
            ("Don\u2019t forget that the boat is in Motala.",
             ["Don\u2019t forget that the boat is in Motala."]),
        ):
            with self.subTest(message=message):
                self.assertEqual(self._entries(message), entries)

    def test_part_of_a_request_is_not_remembered(self) -> None:
        for message in (
            "Write the abstract. Don't forget to name the funding.",
            "Note that the table has two parts. Compare them.",
            "Remember that.",
            "Never do that.",
            "Translate this: From now on we use metres.",
            "Correct my text:\n\nWe decided to use a green laser.",
            "What does 'from now on' mean in the plan?",
        ):
            with self.subTest(message=message):
                self.assertIsNone(to_remember(message))
        # Alone they are meant for later.
        for message in ("Don't forget to name the funding.",
                        "Note that the table has two parts."):
            self.assertEqual(self._entries(message), [message])

    def test_project_or_chat(self) -> None:
        for message, project in (
            ("In this project, all depths are in metres.", True),
            ("From now on we use metres. This holds for the whole project.",
             True),
            ("From now on, all depths are in metres.", False),
            ("In this chat, all depths are in metres.", False),
            ("Remember that 'project' means the hedge study.", False),
        ):
            with self.subTest(message=message):
                self.assertEqual(to_remember(message).entries,
                                 (Entry(message, project),))
        self.assertEqual(
            [entry.project for entry in to_remember(
                "In this project, depths are in metres. Always answer in "
                "German.").entries], [True, False])

    def test_long_message_is_a_text_to_work_on(self) -> None:
        message = "From now on we use metres. "
        message += "x" * (LONGEST_ENTRY - len(message))
        self.assertIsNotNone(to_remember(message))
        self.assertIsNone(to_remember(message + "x"))


class TestWishes(unittest.TestCase):

    def test_wishes_about_the_answers(self) -> None:
        for entry in (
            "Always answer in German.", "From now on, use British spelling.",
            "Never use the word 'bloom', say 'algal peak' instead.",
            "Keep every answer below 40 words.",
            "In all answers, write N/mm\u00b2 instead of MPa.",
            "I want short answers in this project, at most two sentences.",
            "Please remember to give all distances in kilometres.",
            "Whenever I ask for a table, give me LaTeX.",
            "Could you please always answer in English?",
            "From now on, no answer longer than one sentence.",
            "I\u2019d like you to name the file that a number comes from.",
        ):
            with self.subTest(entry=entry):
                self.assertTrue(is_wish(entry))

    def test_what_the_user_has_settled(self) -> None:
        for entry in (
            "We decided to survey twelve sites, six of each kind.",
            "Remember that the poles are in the garage of the forester now.",
            "From now on, the sites are called H1 to H6.",
            "In this project, all depths are given in metres.",
            "In this project we call the big vessel 'tank 1'.",
            "Make a note: the lamp has to be replaced in May.",
            "For the whole project: distances in micrometres.",
            "Just so you remember it: the old files are in archive_2.",
            "Decision: no animals.",
            # Another language is not read.
            "Skriv alltid datum som 2027-03-01.",
        ):
            with self.subTest(entry=entry):
                self.assertFalse(is_wish(entry))


if __name__ == "__main__":
    unittest.main()
