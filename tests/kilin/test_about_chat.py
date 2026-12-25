"""Recognize questions about the conversation by their wording.

Most messages are those of the system tests, so that a change of the rule shows
which of their questions it concerns.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.about_chat import (
    COVERED, DECIDED, OPEN, OTHER_CHATS, PROJECT, REMEMBERED, SUMMARY,
    THIS_CHAT, TOPIC, about_chat, topic_words,
)


class TestQuestionsAboutTheChat(unittest.TestCase):

    def _check(self, kind, messages):
        for message, where in messages.items():
            with self.subTest(message=message):
                found = about_chat(message)
                self.assertIsNotNone(found)
                self.assertEqual((found.kind, found.where, found.topic),
                                 (kind, where, ""))

    def test_everything_that_was_discussed(self) -> None:
        self._check(COVERED, {
            "What have we discussed?": THIS_CHAT,
            "What have we covered in this chat?": THIS_CHAT,
            "What were the topics of this chat?": THIS_CHAT,
            "Where were we?": THIS_CHAT,
            "Thanks. What have we talked about so far?": THIS_CHAT,
            "What have we discussed so far in this project?": PROJECT,
            "What have we discussed in all chats?": PROJECT,
            "What have we discussed in the other chats?": OTHER_CHATS,
        })

    def test_what_is_open(self) -> None:
        self._check(OPEN, {
            "What is still open?": THIS_CHAT,
            "What's still unanswered?": THIS_CHAT,
            "Is anything still open?": THIS_CHAT,
            "Which questions are still open in this project?": PROJECT,
            "What haven't we discussed yet?": THIS_CHAT,
        })

    def test_summary(self) -> None:
        self._check(SUMMARY, {
            "Summarize this conversation.": THIS_CHAT,
            "Can you please summarize our discussion?": THIS_CHAT,
            "Give me an overview of this chat": THIS_CHAT,
            "Summarize our conversations in this project.": PROJECT,
        })

    def test_decisions_and_what_to_remember(self) -> None:
        self._check(DECIDED, {
            "What have we decided so far?": THIS_CHAT,
            "Which decisions have we made in this project?": PROJECT,
        })
        self._check(REMEMBERED, {
            "What did I ask you to remember?": THIS_CHAT,
            "Which rules do you follow?": THIS_CHAT,
        })
        # The second group can also be about something else.
        for remembers, messages in (
            (True, ("What did I ask you to remember?",
                    "What do you remember?", "What is in your memory?",
                    "What have I told you to keep in mind?")),
            (False, ("Which rules do you follow?", "What should you avoid?",
                     "Which instructions should you follow?")),
        ):
            for message in messages:
                with self.subTest(message=message):
                    found = about_chat(message)
                    self.assertEqual((found.kind, found.remembers),
                                     (REMEMBERED, remembers))

    def test_topic(self) -> None:
        for message, topic, phrase in (
            ("Which exposure did we choose, and why?", "exposure",
             "exposure"),
            ("What did we discuss about the bleaching?", "bleaching",
             "bleaching"),
            ("Which laser did we choose?", "laser", "laser"),
            ("What calibration checks did we discuss?", "calibration checks",
             "calibration checks"),
            ("Did we discuss ORCHID-17?", "ORCHID-17", "ORCHID-17"),
            ("What did we specify about IRIS-29? Distinguish our earlier "
             "conversation from scientific source evidence.", "IRIS-29",
             "IRIS-29"),
            ("Did we talk about the temperature of the samples?",
             "temperature samples", "temperature of the samples"),
            ("Which laser did we choose for the calibration?",
             "laser calibration", "laser, calibration"),
            ("Remind me: why did we rule out the 20x lens?", "20x lens",
             "20x lens"),
            ("What did we decide about Smith's method?", "Smith method",
             "Smith's method"),
            ("Do you remember whether we discussed optical tweezers?",
             "optical tweezers", "optical tweezers"),
        ):
            with self.subTest(message=message):
                found = about_chat(message)
                self.assertEqual(
                    (found.kind, found.where, found.topic, found.phrase),
                    (TOPIC, THIS_CHAT, topic, phrase))

    def test_what_kilin_remembers_about_a_topic(self) -> None:
        for message, phrase in (
            ("What do you remember about ORCHID-17?", "ORCHID-17"),
            ("What do you still remember about the laser?", "laser"),
            ("What have you remembered about the poles?", "poles"),
            ("Do you remember anything about the laser?", "laser"),
            ("Tell me everything you remember about the laser.", "laser"),
            ("What is in your memory about the camera?", "camera"),
            ("What did I ask you to remember about the samples?", "samples"),
            ("Do you remember what we decided about the laser?", "laser"),
            ('What do you remember about "drift"?', "drift"),
        ):
            with self.subTest(message=message):
                found = about_chat(message)
                self.assertEqual((found.kind, found.phrase, found.remembers),
                                 (TOPIC, phrase, True))
        self.assertFalse(about_chat(
            "What did we decide about the laser?").remembers)
        # A text, other people, and another request next to it.
        for message in (
            "What do you remember of the paper?",
            "What do people remember about the laser?",
            "What must one keep in mind about the laser?",
            "What do you remember about the laser? What does the paper say?",
        ):
            with self.subTest(message=message):
                self.assertIsNone(about_chat(message))

    def test_topic_in_other_chats(self) -> None:
        for message, where in {
            "Which titles for the talk did we discuss in the other chats?":
            OTHER_CHATS,
            "What did we propose about ORCHID-17 in the saved discussion? "
            "Treat memory as prior ideas, not measurements.": PROJECT,
            "What did we decide about the laser in this project?": PROJECT,
        }.items():
            with self.subTest(message=message):
                found = about_chat(message)
                self.assertEqual((found.kind, found.where), (TOPIC, where))

    def test_topic_in_quotation_marks(self) -> None:
        for message in ('What did we say about "drift"?',
                        "What did we say about 'drift'?",
                        "What did we say about \u201cdrift\u201d?"):
            with self.subTest(message=message):
                found = about_chat(message)
                self.assertEqual((found.kind, found.topic, found.phrase),
                                 (TOPIC, "drift", "drift"))
        # Here the quotation is a text, not a topic.
        for message in ('Improve this: "What did we decide on the laser?"',
                        'Summarize this chat under the title "Plan".'):
            with self.subTest(message=message):
                self.assertIsNone(about_chat(message))

    def test_wanted_length_or_form(self) -> None:
        for message in (
            "Summarize the original discussion in two sentences.",
            "What did we decide about the laser? Answer in one sentence.",
            "Summarize this chat as a table.",
            "Did we discuss the laser in detail?",
        ):
            with self.subTest(message=message):
                self.assertTrue(about_chat(message).formatted)
        self.assertFalse(about_chat("Summarize this chat.").formatted)


class TestOtherQuestions(unittest.TestCase):

    def test_ordinary_questions(self) -> None:
        for message in (
            "What does the study want to find out?",
            "What did the authors decide about the sample size?",
            "What did we say about the laser in the introduction?",
            "What did we measure in the third run?",
            "What does the discussion section say about drift?",
            "Summarize the discussion of paper.pdf.",
            "What are the open questions in this field?",
            "We will use the 532 nm laser.",
            "Which laser should we choose?",
            "Is 25 ms too long? We chose it yesterday.",
            "Summarize the measurements needed next.",
            "Compare the exposure times we gave ORCHID-17 and IRIS-29 in "
            "earlier chats.",
            "",
        ):
            with self.subTest(message=message):
                self.assertIsNone(about_chat(message))

    def test_message_that_also_asks_for_something_else(self) -> None:
        for message in (
            "What did we decide about the laser? Does the paper use it too?",
            "Which exposure did we choose? Write one sentence about it.",
            "What have we discussed? How are the data stored?",
            "Compare the protocols. What did we decide about the first one?",
        ):
            with self.subTest(message=message):
                self.assertIsNone(about_chat(message))
        # A remark, or how to answer, is no further request.
        for message in (
            "The lens is new. What did we agree on for the exposure?",
            "What did we say about the buffer? Keep it apart from what the "
            "papers say.",
        ):
            with self.subTest(message=message):
                self.assertEqual(about_chat(message).kind, TOPIC)

    def test_long_message_is_a_text(self) -> None:
        question = "What did we decide about the laser?"
        self.assertIsNone(about_chat("A sentence. " * 3 + question))
        self.assertIsNone(about_chat("word " * 100 + question))

    def test_words_of_a_topic(self) -> None:
        self.assertEqual(topic_words("what we said about the 561 nm laser"),
                         ["561", "nm", "laser"])
        self.assertEqual(topic_words("what have we discussed so far"), [])


if __name__ == "__main__":
    unittest.main()
