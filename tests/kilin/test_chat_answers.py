"""Answer questions about the chat and the project with their saved turns.

The chats are real conversation files of a small project. The tests check what
an answer quotes or lists, where it says that it comes from, and that every
line has a reference to its turn.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.about_chat import about_chat
from kilin.chat_answers import ChatReference, answer_from_chats
from kilin.conversation_format import new_conversation_session
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.remembered import RememberedStore
from kilin.conversation_outline import outline_conversation
from kilin.conversations import ConversationStore
from kilin.project import initialize_project
from tests.kilin._conversation_support import (
    conversation_metadata, resumable_state, saved_turn,
)

_NOT_SEARCHED = "The documents were not searched."


def _uuid(number):
    """Return a valid turn identity that shows its number."""
    return f"{number:012x}40008000000000000000"


def _turn(number, question, answer="An answer.", sentence=None, **values):
    """Build a turn; its number in the project is its identity and day."""
    parameters = {
        "intent": "question_answering", "intent_history_policy": "relevant",
        "intent_retrieval_mode": "search", "intent_tool_used": False,
        **values}
    if sentence is not None:
        parameters["representation"] = {
            "question": question, "sources": [], "summary": sentence}
    return saved_turn(question, answer, turn_uuid=_uuid(number),
                      timestamp=f"2026-12-{number % 28:02d}T12:00:00+00:00",
                      parameters=parameters)


class ChatAnswerFixture(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = initialize_project(
            Path(temporary.name).resolve() / "study", "literature").root
        self.traces = self.root / "logs" / "traces"
        self.traces.mkdir(parents=True, exist_ok=True)
        self.laser = [
            _turn(1, "Which lasers are there?", "488 nm and 532 nm.",
                  "There are two lasers."),
            _turn(2, "We use the 532 nm laser with 25 ms.", "Noted.",
                  "We use the 532 nm laser with 25 ms.",
                  related_turn_ids=[1]),
            _turn(3, "At which temperature do we measure?",
                  "The documents do not state the temperature.",
                  "The documents do not state it."),
            _turn(4, "How many samples are planned?", "It was",
                  "It was", completion={"status": "incomplete"}),
        ]

    def _save(self, name, turns, *, created=1, updated=1):
        """Write the file of one chat; its identity is its name."""
        state = {
            **conversation_metadata(
                f"conversation_{name}", name,
                created_at_utc=f"2026-12-01T{created:02d}:00:00Z",
                updated_at_utc=f"2026-12-02T{updated:02d}:00:00Z"),
            **resumable_state(turns)}
        (self.traces / f"conversation_{name}.json").write_text(json.dumps({
            "sessions": {"05_conversations": new_conversation_session(state)}
        }), encoding="utf-8")

    @staticmethod
    def _told(number, text, found=""):
        """Build the turn of something that the user only told."""
        return _turn(number, text, f"Noted: \u201c{text}\u201d {found}",
                     f"Noted. {found}".strip(), intent="statement")

    def _answer(self, message, name="New", **options):
        """Ask in one of the saved chats, or in one that is not saved."""
        turns, identity = [], ""
        for info, saved in ConversationStore(self.root).saved_turns():
            if info.name == name:
                turns, identity = saved, info.conversation_id
        return answer_from_chats(
            about_chat(message), self.root, turns, conversation_id=identity,
            **options)


class TestQuotes(ChatAnswerFixture):

    def test_words_of_the_user_and_what_came_out(self) -> None:
        self._save("Laser", self.laser)
        answer = self._answer("Which laser did we choose?", "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "**What was said about \u201claser\u201d**",
            "**Question 1**", "> Which lasers are there?",
            "488 nm and 532 nm.",
            # The sentence of the second one only repeats the user's words.
            "**Question 2**", "> We use the 532 nm laser with 25 ms.",
            f"*These are quotes from this chat. {_NOT_SEARCHED}*")))
        self.assertEqual(answer.references, (
            ChatReference("conversation_Laser", _uuid(1), 1,
                          "2026-12-01T12:00:00+00:00"),
            ChatReference("conversation_Laser", _uuid(2), 2,
                          "2026-12-02T12:00:00+00:00")))
        self.assertEqual((answer.where, answer.numbers), ("chat", (1, 2)))
        self.assertEqual(answer.record(), {
            "kind": "topic", "where": "chat", "topic": "laser"})
        self.assertEqual(answer.activity, "Quoting 2 questions")
        self.assertIn("\u201claser\u201d", answer.summary)

    def test_what_the_documents_do_not_state(self) -> None:
        self._save("Laser", self.laser)
        for topic, said in (
                ("temperature", "The documents do not state the temperature."),
                ("samples", "No complete answer.")):
            with self.subTest(topic=topic):
                answer = self._answer(f"What did we say about the {topic}?",
                                      "Laser")
                self.assertIn(f"\n\n{said}\n\n*These", answer.text)

    def test_statement_without_a_complete_answer(self) -> None:
        self._save("Laser", [self.laser[0], _turn(
            2, "We use the 532 nm laser with 25 ms.", "The statement is",
            "The statement is", completion={"status": "partial"})])
        answer = self._answer("Which laser did we choose?", "Laser")
        self.assertIn("> We use the 532 nm laser with 25 ms.\n\n*These",
                      answer.text)
        self.assertIn("Every question in this chat was answered.",
                      self._answer("What is still open?", "Laser").text)

    def test_what_kilin_confirmed(self) -> None:
        told = "We decided to use the 532 nm laser."
        self._save("Laser", [self.laser[0], _turn(
            2, told, f"I'll remember this for this chat: \u201c{told}\u201d",
            "KíLín remembers it for this chat.", intent="remembering")])
        question = "Which laser did we decide to use?"
        store = RememberedStore(self.root)
        for name in ("Laser", "New"):
            # Without an entry it is not quoted.
            self.assertNotIn(told, self._answer(question, name).text)
        store.remember("conversation_Laser", _uuid(2), "user",
                       [(told, False)])
        for name in ("Laser", "New"):
            with self.subTest(chat=name):
                self.assertIn(f"> {told}\n\n*Th",
                              self._answer(question, name).text)
        # It is no topic of its own, and nothing that is still open.
        answer = self._answer("What have we discussed?", "Laser")
        self.assertEqual(answer.numbers, (1,))
        store.forget(_uuid(2), "user")
        self.assertNotIn(told, self._answer(question, "Laser").text)

    def test_other_chats(self) -> None:
        self._save("Laser", self.laser)
        self._save("Plan", [
            _turn(5, "We use an exposure of 10 ms.\n\n- Laser: 561 nm",
                  "The laser is changed.", "The laser is changed."),
            _turn(6, "What is planned?")], created=2)
        answer = self._answer("Which laser did we choose?", "New")
        self.assertEqual(answer.where, "other_chats")
        self.assertIn("**Laser, question 1**\n\n> Which lasers", answer.text)
        self.assertIn(
            "**Plan, question 1**\n\n> We use an exposure of 10 ms.\n>\n"
            "> - Laser: 561 nm\n\nThe laser is changed.\n\n*This chat does "
            "not mention it, so these are quotes from other chats of this "
            f"project. {_NOT_SEARCHED}*", answer.text)
        self.assertEqual(answer.numbers, ())
        self.assertEqual(
            [(item.conversation_id, item.number)
             for item in answer.references],
            [("conversation_Laser", 1), ("conversation_Laser", 2),
             ("conversation_Plan", 1)])
        # Asked in a chat that mentions it, but about the whole project.
        answer = self._answer(
            "Which laser did we choose in this project?", "Plan")
        self.assertEqual((answer.where, answer.numbers), ("project", (1,)))
        self.assertIn("**This chat, question 1**", answer.text)
        self.assertIn("*These are quotes from the chats of this project. ",
                      answer.text)
        answer = self._answer(
            "Which laser did we choose in the other chats?", "Plan")
        self.assertNotIn("561 nm", answer.text)
        self.assertIn("*These are quotes from other chats of this project. ",
                      answer.text)

    def test_what_the_user_rejected_or_keeps_out(self) -> None:
        self._save("Laser", self.laser)
        question = "Which laser did we choose?"
        FeedbackStore(self.root).update(
            "conversation_Laser", _uuid(2), "assistant", saved=False,
            reaction="disliked")
        self.assertNotIn("25 ms", self._answer(question, "Laser").text)
        # Nothing else is about the exposure.
        answer = self._answer("Did we talk about 25 ms or about a lens?",
                              "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "\u201clens\u201d did not come up in the chats of this project. "
            "\u201c25 ms\u201d only came up in messages that are not quoted "
            "here, such as those that you disliked.", f"*{_NOT_SEARCHED}*")))
        RememberedStore(self.root).keep_out("conversation_Laser")
        answer = self._answer(question, "New")
        self.assertEqual(answer.text, "\n\n".join((
            "\u201claser\u201d did not come up in the chats of this project.",
            "*Neither the documents nor 1 chat that you keep out of the "
            "overview were searched.*")))
        # The chat itself still answers.
        answer = self._answer(question, "Laser")
        self.assertIn("> Which lasers are there?", answer.text)
        self.assertIn(f"from this chat. {_NOT_SEARCHED}*", answer.text)

    def test_questions_about_the_chat_are_not_quoted(self) -> None:
        self._save("Laser", [*self.laser[:2], *(
            _turn(number, text, "The laser.") for number, text in enumerate((
                "What did we say about the laser?",
                "Did we discuss the laser?",
                "What do you remember about the laser?"), 5))])
        self.assertEqual(
            self._answer("Which laser did we choose?", "Laser").numbers,
            (1, 2))

    def test_long_message_is_shortened(self) -> None:
        text = "Some remarks. " * 100
        self._save("Long", [_turn(1, text + "We take the laser.")])
        answer = self._answer("Which laser did we choose?", "Long")
        self.assertLess(len(answer.text), 900)
        self.assertIn("We take the laser.", answer.text)

    def test_nothing_was_said(self) -> None:
        self._save("Laser", [*self.laser, _turn(
            5, "Did we talk about a tea kitchen?", "No.")])
        for name, where, place in (
            ("Laser", "", "the chats"), ("New", "", "the chats"),
            ("Laser", " in this project", "the chats"),
            ("Laser", " in the other chats", "the other chats"),
        ):
            with self.subTest(chat=name, where=where):
                answer = self._answer(
                    f"What did we decide about the tea kitchen{where}?",
                    name)
                self.assertEqual(
                    answer.text, "\u201ctea kitchen\u201d did not come up "
                    f"in {place} of this project.\n\n*{_NOT_SEARCHED}*")
                self.assertEqual((answer.references, answer.numbers,
                                  answer.related), ((), (), ()))
                self.assertEqual(answer.activity, "Searching the chats")
                self.assertEqual(answer.record(), {
                    "kind": "topic", "topic": "tea kitchen", "where":
                    "other_chats" if "other" in where else "project"})
                self.assertEqual(answer.summary, "Nothing about \u201ctea "
                                 "kitchen\u201d was found in the chats.")

    def test_topics_one_by_one(self) -> None:
        """Name the topics that did not come up, and quote the others."""
        self._save("Laser", self.laser)
        self._save("Plan", [_turn(
            5, "We buy a tripod.", "Noted.")], created=2)
        answer = self._answer(
            "Did we talk about the temperature, a mirror or a tripod?",
            "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "\u201cmirror\u201d did not come up in the chats of this project.",
            "**What was said about \u201ctemperature\u201d and "
            "\u201ctripod\u201d**",
            "**This chat, question 3**",
            "> At which temperature do we measure?",
            "The documents do not state the temperature.",
            "**Plan, question 1**", "> We buy a tripod.", "Noted.",
            "*These are quotes from the chats of this project. "
            f"{_NOT_SEARCHED}*")))
        self.assertEqual((answer.where, answer.numbers), ("project", (3,)))
        self.assertEqual(answer.record()["topic"],
                         "temperature, mirror or a tripod")
        self.assertEqual(answer.summary, "Earlier questions about "
                         "\u201ctemperature\u201d and \u201ctripod\u201d were "
                         "quoted.")
        # None of them, and a turn that is about both.
        self.assertIn(
            "\u201cmirror\u201d, \u201clens\u201d and \u201cfilter\u201d did "
            "not", self._answer("Did we discuss the mirror, the lens or the "
                                "filter?", "Laser").text)
        answer = self._answer("What did we say about the laser and the 25 ms?",
                              "Laser")
        self.assertEqual(answer.numbers, (1, 2))
        self.assertEqual(answer.text.count("> We use the 532"), 1)

    def test_words_of_an_incomplete_answer(self) -> None:
        """Do not quote a question for what stands only there."""
        report = _turn(5, "Write a report on the plan.", "The laser and the "
                       "tea kitchen", "The", completion={"status": "partial"})
        self._save("Laser", [*self.laser, report])
        self.assertEqual(
            self._answer("Which laser did we choose?", "Laser").numbers,
            (1, 2))
        self.assertTrue(self._answer(
            "What did we say about the tea kitchen?", "Laser",
        ).text.startswith("\u201ctea kitchen\u201d only came up in messages "
                          "that are not quoted here"))
        # The question itself counts.
        self.assertEqual(
            self._answer("What did we say about a report?", "Laser").numbers,
            (5,))

    def test_numbers_and_names_of_code(self) -> None:
        """Find them as they are written; nobody must hear they are not."""
        self._save("Code", [
            _turn(1, "We use 2.5 mm screws.", "Noted."),
            _turn(2, "What does load_constants read?", "A file [1]."),
            _turn(3, "Count the rest.", "Two of five, one of three.")])
        for topic, number in (("2.5 mm screws", 1), ("load_constants", 2)):
            with self.subTest(topic=topic):
                answer = self._answer(f"Did we talk about {topic}?", "Code")
                self.assertEqual(answer.numbers, (number,))
                self.assertIn(f"about \u201c{topic}\u201d**", answer.text)
        # A small word between those of a topic says nothing about it.
        self.assertEqual(self._answer(
            "Did we discuss the size of the field of view or the cost?",
            "Code").references, ())

    def test_other_forms_of_a_word_and_names_of_one_letter(self) -> None:
        """Nobody must hear that a topic did not come up if it did."""
        self._save("Work", [
            _turn(1, "We don't heat in winter.", "Noted."),
            _turn(2, "We do the statistics in R, the rest in C++.", "Noted."),
            _turn(3, "How warm is it?", "It has 5 \u00b0C at noon [2]."),
            _turn(4, "Is it dry?", "Yes [2]."),
            _turn(5, "Is it cold?", "No [2].")])
        FeedbackStore(self.root).update(
            "conversation_Work", _uuid(4), "assistant", saved=False,
            reaction="disliked")
        for topic, numbers, missing in (
            ("heating", (1,), ""), ("R", (2,), ""), ("C++", (2,), ""),
            ("C# or R", (2,), "C#"), ("C", (), "C"),
            ("5 \u00b0C", (3,), ""), ("8 \u00b0C", (), "8 \u00b0C"),
            # The number of a citation is no word of an answer.
            ("option 2", (), "option 2"),
        ):
            with self.subTest(topic=topic):
                answer = self._answer(f"Did we talk about {topic}?", "Work")
                self.assertEqual(answer.numbers, numbers)
                self.assertEqual(
                    f"\u201c{missing}\u201d did not" in answer.text,
                    bool(missing))

    def test_one_topic_with_and(self) -> None:
        """Do not divide what stands like this in the chat."""
        self._save("Paint", [
            _turn(1, "The black and  White paint is dry.", "Good."),
            _turn(2, "Which paint is cheap?", "The white one [1].")])
        for question, title in (
            ("black and white paint", "\u201cblack and white paint\u201d"),
            ("white or the black paint",
             "\u201cwhite\u201d and \u201cblack paint\u201d"),
        ):
            with self.subTest(question=question):
                self.assertTrue(self._answer(
                    f"What did we say about the {question}?", "Paint",
                ).text.startswith(f"**What was said about {title}**"))


class TestBelowTheQuotes(ChatAnswerFixture):

    def _below(self, answer, sentence="A sentence."):
        """Return what stands below the quote of a question."""
        self._save("Laser", [_turn(
            1, "Which lasers are there?", answer, sentence)])
        text = self._answer("What did we say about the laser?", "Laser").text
        return text.split("> Which lasers are there?\n\n")[1].split(
            "*These are quotes")[0].removesuffix("\n\n")

    def test_short_answer_in_full(self) -> None:
        for answer, below in (
            ("488 nm and 532 nm [1]. Both are new [2].",
             "488 nm and 532 nm. Both are new."),
            ("There are two:\n\n- 488 nm [1]\n- **532 nm** [1]",
             "There are two:\n\n- 488 nm\n- **532 nm**"),
            ("<think>Two?</think>[1] Two of them.", "Two of them."),
            ("a" * 600, "a" * 600), ("a" * 601, "A sentence."),
            # Only what stands in the answer without its citations counts.
            ("a" * 599 + " [1].", "a" * 599 + "."),
            # It would be taken for a message of the user, or for a title.
            ("The paper says:\n\n> Two lasers.", "A sentence."),
            ("# Lasers\n\nTwo.", "A sentence."),
            ("| Laser |\n| --- |\n| 488 nm |", "A sentence."),
            ("Run it:\n\n```\npython two.py\n```", "A sentence."),
        ):
            with self.subTest(answer=answer[:40]):
                self.assertEqual(self._below(answer), below)
        # The saved sentence says no more than the question.
        self.assertEqual(
            self._below("Two of them.", "Which lasers are there?"), "")

    def test_only_what_a_file_says_about_a_statement(self) -> None:
        self._save("Laser", [
            self._told(1, "We use the 532 nm laser.",
                       "plan.md says that it is broken."),
            self._told(2, "The laser is new.")])
        text = self._answer("What did we say about the laser?", "Laser").text
        self.assertIn("> We use the 532 nm laser.\n\nplan.md says that it is "
                      "broken.\n\n**Question 2**", text)
        self.assertNotIn("Noted", text)

    def test_what_the_user_told_later(self) -> None:
        self._save("Laser", [
            self._told(9, "We measure in May."), self.laser[0],
            self._told(12, "We use the *532 nm* laser."), self.laser[2],
            self._told(13, "No, we take\n**the other** after all."),
            self._told(14, "The laser is in room 3."),
            _turn(15, "Is the lab free?", "Yes."),
            self._told(16, "Then we begin on Monday.")])
        answer = self._answer("Which laser did we choose?", "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "**What was said about \u201claser\u201d**",
            "**Question 2**", "> Which lasers are there?",
            "488 nm and 532 nm.",
            "**Question 3**", "> We use the *532 nm* laser.",
            "**Question 6**", "> The laser is in room 3.",
            "**What you told me after that**",
            "- No, we take the other after all. (question 5)\n"
            "- Then we begin on Monday. (question 8)",
            f"*These are quotes from this chat. {_NOT_SEARCHED}*")))
        self.assertEqual(
            [(item.number, item.told) for item in answer.references],
            [(2, False), (3, False), (6, False), (5, True), (8, True)])
        # Only the quoted ones are about the laser.
        self.assertEqual((answer.numbers, answer.related),
                         ((2, 3, 5, 6, 8), (2, 3, 6)))
        # A question alone settles nothing that could change.
        self.assertNotIn("after that", self._answer(
            "What did we say about the temperature?", "Laser").text)

    def test_last_ones_of_many(self) -> None:
        self._save("Laser", [
            self._told(1, "We use the 532 nm laser."),
            *(self._told(number, f"Box {number} is empty.")
              for number in range(2, 10))])
        answer = self._answer("Which laser did we choose?", "Laser")
        self.assertIn(
            "**What you told me after that**\n\n- Box 4 is empty. "
            "(question 4)\n", answer.text)
        self.assertIn("- Box 9 is empty. (question 9)\n\n2 more not listed "
                      "here.\n\n*These", answer.text)
        self.assertEqual([item.number for item in answer.references],
                         [1, 4, 5, 6, 7, 8, 9])

    def test_what_was_told_later_in_other_chats(self) -> None:
        """Only in chats from which something told is quoted, in order."""
        self._save("Laser", [
            self._told(1, "We use the 532 nm laser."),
            self._told(6, "No, the other one.")])
        self._save("Plan", [
            self._told(3, "The laser is in May."),
            self._told(5, "No, June is fine.")], created=2)
        self._save("Rest", [
            _turn(4, "Is the laser new?", "Yes."),
            self._told(7, "Then we wait.")], created=3)
        answer = self._answer("Which laser did we choose in this project?",
                              "Plan")
        self.assertIn("**Rest, question 1**\n\n> Is the laser new?",
                      answer.text)
        self.assertIn("\n\n".join((
            "**What you told me after that**",
            "- No, June is fine. (This chat, question 2)\n"
            "- No, the other one. (Laser, question 2)", "*These")),
            answer.text)
        self.assertEqual((answer.numbers, answer.related), ((1, 2), (1,)))

    def test_what_is_remembered_since(self) -> None:
        """It counts, unless it is a wish about the answers."""
        words = ("We use the 532 nm laser.", "From now on, we take 488 nm.",
                 "Always answer in one sentence.")
        self._save("Laser", [self._told(1, words[0]), *(
            _turn(number, text, "Noted.", intent="remembering")
            for number, text in enumerate(words[1:], 2))])
        store = RememberedStore(self.root)
        for number, text in enumerate(words[1:], 2):
            store.remember("conversation_Laser", _uuid(number), "user",
                           [(text, False)])
        answer = self._answer("Which laser did we choose?", "Laser")
        self.assertIn(f"after that**\n\n- {words[1]} (question 2)\n\n*These",
                      answer.text)
        store.forget(_uuid(2), "user")
        self.assertNotIn("after that", self._answer(
            "Which laser did we choose?", "Laser").text)


class TestLists(ChatAnswerFixture):

    def test_topics_of_the_chat(self) -> None:
        self._save("Laser", self.laser)
        answer = self._answer("What have we discussed?", "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "**Topics in this chat**", "\n".join((
                "- **Which lasers are there?** \u2192 There are two lasers. "
                "(and 1 more question)",
                "- **At which temperature do we measure?** \u2192 Not found "
                "in the documents",
                "- **How many samples are planned?** \u2192 No complete "
                "answer")),
            f"*This comes from the outline of this chat. {_NOT_SEARCHED}*")))
        self.assertEqual([item.number for item in answer.references],
                         [1, 3, 4])
        self.assertEqual(answer.references[0].record(), {
            "conversation_id": "conversation_Laser", "turn_uuid": _uuid(1),
            "number": 1})
        self.assertEqual(answer.numbers, (1, 3, 4))
        self.assertEqual(answer.activity, "Reading the outline of this chat")

    def test_what_the_user_told_follows_the_topics(self) -> None:
        self._save("Laser", [
            self._told(1, "We measure in May."),
            _turn(2, "Which lasers are there?", "Two.", "Two lasers."),
            _turn(3, "We take the new one.", "Noted.", "Noted.",
                  intent="statement", related_turn_ids=[2]),
            _turn(4, "Is it strong?", "Yes.", "It is.",
                  related_turn_ids=[3]),
            _turn(5, "Is the lab free in May?", "Yes.", "It is free.",
                  related_turn_ids=[1])])
        answer = self._answer("What have we discussed?", "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "**Topics in this chat**",
            # A topic that begins with a statement has its first question.
            "- **Is the lab free in May?** \u2192 It is free.\n"
            "- **Which lasers are there?** \u2192 Two lasers. "
            "(and 1 more question)",
            "**What you told me in this chat**",
            "- We measure in May. (question 1)\n"
            "- We take the new one. (question 3)",
            f"*This comes from the outline of this chat. {_NOT_SEARCHED}*")))
        self.assertEqual([item.number for item in answer.references],
                         [5, 2, 1, 3])
        self.assertEqual(answer.numbers, (1, 2, 3, 5))
        # The outline keeps everything in its place.
        outline = self._answer("Summarize this conversation.", "Laser").text
        self.assertIn("  - We take the new one. \u2192 Noted.", outline)
        for text in (outline, self._answer(
                "What is still open?", "Laser").text):
            self.assertNotIn("What you told me", text)
        # Nothing but statements.
        self._save("Plan", [self._told(6, "We begin in June.")], created=2,
                   updated=2)
        self.assertTrue(self._answer(
            "What have we discussed?", "Plan").text.startswith(
                "**What you told me in this chat**\n\n- We begin"))
        answer = self._answer("What have we discussed in this project?")
        self.assertIn("\n\n".join((
            "**Topics in this project**", "**Laser**", "- **Is the lab")),
            answer.text)
        self.assertIn("\n\n".join((
            "**What you told me in this project**", "**Laser**",
            "- We measure in May. (question 1)\n"
            "- We take the new one. (question 3)", "**Plan**",
            "- We begin in June. (question 1)")), answer.text)
        self.assertEqual(
            [(item.conversation_id[13:], item.number)
             for item in answer.references],
            [("Laser", 5), ("Laser", 2), ("Laser", 1), ("Laser", 3),
             ("Plan", 1)])

    def test_open_questions(self) -> None:
        self._save("Laser", self.laser)
        answer = self._answer("What is still open?", "Laser")
        self.assertIn("**Not answered in this chat**\n\n- At which",
                      answer.text)
        self.assertEqual([item.number for item in answer.references], [3, 4])
        self._save("Fine", [*self.laser[:2], _turn(
            5, "Which camera did we choose?",
            "The documents do not state the camera.")])
        answer = self._answer("What is still open?", "Fine")
        self.assertIn("Every question in this chat was answered.",
                      answer.text)
        self.assertEqual(answer.references, ())

    def test_summary_is_the_outline(self) -> None:
        self._save("Laser", self.laser)
        answer = self._answer("Summarize this conversation.", "Laser")
        outline = outline_conversation(
            self.laser, FeedbackStore(self.root).load())
        self.assertIn(f"**Outline of this chat**\n\n{outline.markdown()}\n\n",
                      answer.text)
        # The question that the documents do not answer is listed twice.
        self.assertEqual([item.number for item in answer.references],
                         [1, 2, 3, 4, 3])
        self.assertEqual(
            sum(line.lstrip().startswith("- ")
                for line in answer.text.splitlines()), 5)

    def test_project(self) -> None:
        self._save("Laser", self.laser)
        self._save("Branch", [*self.laser[:2],
                              _turn(5, "And the camera?", "New.", "New.")],
                   created=2, updated=2)
        self._save("Titles", [_turn(6, "Suggest a title.", "T.", "T.")],
                   created=3, updated=3)
        answer = self._answer("What have we discussed in this project?",
                              "Laser")
        self.assertTrue(answer.text.startswith(
            "**Topics in this project**\n\n**Titles**\n\n- **Suggest a "
            "title.** \u2192 T.\n\n**Branch** (continues *Laser* after "
            "question 2)\n\n- **And the camera?** \u2192 New.\n\n**Laser**"
            "\n\n- **Which"))
        self.assertEqual(
            [(item.conversation_id[13:], item.number)
             for item in answer.references],
            [("Titles", 1), ("Branch", 3), ("Laser", 1), ("Laser", 3),
             ("Laser", 4)])
        self.assertEqual((answer.where, answer.numbers), ("project", ()))
        self.assertIn("*This comes from the overview of the project. ",
                      answer.text)
        others = self._answer("What have we discussed in the other chats?",
                              "Laser")
        self.assertNotIn("**Laser**", others.text)
        self.assertIn("**Topics in the other chats**", others.text)
        # Only chats with an open question are named.
        still_open = self._answer("What is still open in this project?")
        self.assertNotIn("Titles", still_open.text)
        self.assertIn("**Laser**\n\n- At which", still_open.text)
        RememberedStore(self.root).keep_out("conversation_Titles")
        answer = self._answer("What have we discussed in this project?")
        self.assertNotIn("Suggest a title.", answer.text)
        self.assertIn("without 1 chat that you keep out of it.", answer.text)

    def test_chat_without_questions_shows_the_project(self) -> None:
        self.assertIsNone(self._answer("What have we discussed?"))
        self._save("Laser", self.laser)
        answer = self._answer("What have we discussed?")
        self.assertEqual(answer.where, "project")
        self.assertIn("*This chat has no questions yet, so this comes from "
                      "the overview of the project. ", answer.text)

    def test_long_list_ends_with_the_latest(self) -> None:
        self._save("Old", [_turn(1, "An old question?")])
        self._save("Long", [
            _turn(number, f"What is known about subject {number}?")
            for number in range(29, 99) if number % 28], updated=2)
        chat = self._answer("What have we discussed?", "Long")
        self.assertEqual(len(chat.references), 60)
        self.assertIn("\n\nThis list begins with question 9.\n\n- **What "
                      "is known about subject 37?**", chat.text)
        project = self._answer("What have we discussed in this project?")
        self.assertIn("1 more chat not listed here.", project.text)
        self.assertNotIn("An old question?", project.text)

    def test_wanted_length_or_form(self) -> None:
        self._save("Laser", self.laser)
        for message in ("Summarize this chat in two sentences.",
                        "What have we decided? Answer in one sentence.",
                        "What did we say about the laser in a few words?"):
            with self.subTest(message=message):
                self.assertIsNone(self._answer(message, "Laser"))


class TestDecisions(ChatAnswerFixture):

    def setUp(self) -> None:
        super().setUp()
        self._save("Laser", [
            self.laser[0], self._told(2, "We use the *532 nm*\nlaser."),
            self.laser[2], self._told(4, "No, we take the other one.",
                                      "plan.md has 532 nm."),
            self._told(5, "Keep the answers short.")])

    def test_what_the_user_told(self) -> None:
        answer = self._answer("What have we decided so far?", "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "**What you told me in this chat**",
            "- We use the 532 nm laser. (question 2)\n"
            "- No, we take the other one. (question 4)\n"
            # A wish cannot be told from a decision for sure.
            "- Keep the answers short. (question 5)",
            "*These are your words, not remembered as decisions. If two of "
            f"them disagree, the later one counts. {_NOT_SEARCHED}*")))
        self.assertEqual(
            [item.record() for item in answer.references],
            [{"conversation_id": "conversation_Laser",
              "turn_uuid": _uuid(number), "number": number, "told": True}
             for number in (2, 4, 5)])
        self.assertEqual((answer.where, answer.numbers, answer.related),
                         ("chat", (2, 4, 5), ()))
        self.assertEqual(answer.record(), {
            "kind": "decided", "where": "chat", "topic": ""})
        self.assertEqual(answer.activity, "Looking for decisions")
        self.assertEqual(answer.summary, "What you told me in this chat: "
                         "listed in the user's words.")

    def test_what_is_remembered_comes_first(self) -> None:
        words = "We decided to measure in May."
        self._save("Plan", [
            _turn(6, words, "Noted.", intent="remembering"),
            self._told(7, "Then June is fine.")], created=2)
        RememberedStore(self.root).remember(
            "conversation_Plan", _uuid(6), "user", [(words, False)])
        answer = self._answer("What have we decided?", "Plan")
        self.assertEqual(answer.text, "\n\n".join((
            "**Always remembered in this chat**", f"- {words}",
            "**What you told me in this chat**",
            "- Then June is fine. (question 2)",
            "*These are your words, not remembered as decisions. If two of "
            f"them disagree, the later one counts. {_NOT_SEARCHED}*")))
        self.assertEqual(
            [(item.number, item.remembered) for item in answer.references],
            [(1, True), (2, False)])

    def test_project(self) -> None:
        """The oldest chat comes first; a branch has only what is its own."""
        self._save("Branch", [
            self.laser[0], self._told(2, "We use the *532 nm*\nlaser."),
            self._told(8, "We begin in May.")], created=2, updated=2)
        self._save("Quiet", [_turn(9, "Is it new?")], created=3, updated=3)
        question = "What have we decided in this project?"
        answer = self._answer(question, "Quiet")
        self.assertTrue(answer.text.startswith("\n\n".join((
            "**What you told me in this project**",
            "**Laser**", "- We use the 532 nm laser. (question 2)\n"
            "- No, we take the other one. (question 4)\n"
            "- Keep the answers short. (question 5)",
            "**Branch**", "- We begin in May. (question 3)", "*These"))),
            answer.text)
        # The links in the app go by the order of the lines.
        self.assertEqual(
            [(item.conversation_id[13:], item.number)
             for item in answer.references],
            [("Laser", 2), ("Laser", 4), ("Laser", 5), ("Branch", 3)])
        self.assertEqual((answer.where, answer.numbers), ("project", ()))
        # A chat with questions has nothing decided, a new one is no chat yet.
        self.assertIn("I have not noted a decision in this chat yet.",
                      self._answer("What have we decided?", "Quiet").text)
        self.assertEqual(self._answer("What have we decided?").text,
                         answer.text)
        others = self._answer("What did we decide in the other chats?",
                              "Laser")
        self.assertIn("**What you told me in the other chats**", others.text)
        self.assertNotIn("532 nm", others.text)
        RememberedStore(self.root).keep_out("conversation_Laser")
        answer = self._answer(question, "Quiet")
        self.assertNotIn("the other one", answer.text)
        self.assertIn("the later one counts. Neither the documents nor 1 "
                      "chat that you keep out of the overview were searched.*",
                      answer.text)

    def test_nothing_is_noted(self) -> None:
        self._save("Quiet", [_turn(9, "Is it new?")], created=3)
        for message, where, place in (
            ("What have we decided?", "chat", "this chat"),
            ("What did we agree on in the other chats?", "other_chats",
             "the other chats"),
        ):
            with self.subTest(message=message):
                answer = self._answer(
                    message, "Quiet" if where == "chat" else "Laser")
                self.assertEqual(
                    answer.text, f"I have not noted a decision in {place} "
                    f"yet.\n\n*{_NOT_SEARCHED}*")
                self.assertEqual(
                    (answer.where, answer.references, answer.numbers),
                    (where, (), ()))
                self.assertEqual(answer.summary,
                                 f"No decision is noted in {place} yet.")
        # KíLín cannot know it where it takes no notes.
        self.assertIsNone(self._answer(
            "What have we decided?", "Quiet", notes=False))
        self.assertIsNotNone(self._answer(
            "What have we decided?", "Laser", notes=False))

    def test_long_list_ends_with_the_latest(self) -> None:
        self._save("Many", [self._told(number, f"Box {number} is empty.")
                            for number in range(29, 99) if number % 28],
                   created=2, updated=2)
        text = self._answer("What have we decided?", "Many").text
        self.assertEqual(sum(line.startswith("- ")
                             for line in text.splitlines()), 60)
        self.assertIn("**What you told me in this chat**\n\n- Box 37 is",
                      text)
        self.assertIn("(question 68)\n\n8 more not listed here.\n\n*These",
                      text)
        # The latest chat keeps all its lines, and the older one the rest.
        self._save("New", [self._told(number, f"Bag {number} is empty.")
                           for number in range(101, 106)], created=3,
                   updated=3)
        text = self._answer("What have we decided in this project?").text
        self.assertEqual(sum(line.startswith("- ")
                             for line in text.splitlines()), 60)
        self.assertNotIn("**Laser**", text)
        self.assertIn("**Many**\n\n- Box 42 is", text)
        self.assertIn("(question 68)\n\n**New**\n\n- Bag 101 is", text)
        self.assertIn("(question 5)\n\n16 more not listed here.\n\n*These",
                      text)


class TestAlwaysRemembered(ChatAnswerFixture):

    GREEN = "We decided to use the 532 nm laser."
    SHORT = "Always answer in one sentence."
    PROJECT = "In this project, a pass means three calls."

    def setUp(self) -> None:
        super().setUp()
        quiet = {"intent": "remembering", "intent_retrieval_mode": "none"}
        self._save("Laser", [
            self.laser[0], _turn(2, self.GREEN, "Noted.", "Noted.", **quiet)])
        self._save("Bats", [
            _turn(5, self.PROJECT, "Noted.", "Noted.", **quiet),
            _turn(6, f"{self.SHORT} Which laser scares them?", "None.",
                  "No laser does.")], created=2, updated=2)
        self.store = RememberedStore(self.root)
        self._remember("Laser", 2, self.GREEN)
        self._remember("Bats", 5, self.PROJECT, project=True)

    def _remember(self, chat, number, text, *, project=False):
        self.store.remember(f"conversation_{chat}", _uuid(number), "user",
                            [(text, project)])

    @staticmethod
    def _places(answer):
        return [(item.conversation_id[13:], item.number, item.remembered)
                for item in answer.references]

    def test_what_was_decided(self) -> None:
        answer = self._answer("What have we decided so far?", "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "**Always remembered in this chat**",
            f"- {self.GREEN}\n- {self.PROJECT} *(whole project)*",
            "*This is what you asked KíLín to remember. "
            f"{_NOT_SEARCHED}*")))
        self.assertEqual(self._places(answer),
                         [("Laser", 2, True), ("Bats", 1, True)])
        self.assertEqual((answer.where, answer.numbers), ("chat", (2,)))
        self.assertEqual(answer.references[0].record(), {
            "conversation_id": "conversation_Laser", "turn_uuid": _uuid(2),
            "number": 2, "remembered": True})
        self.assertEqual(answer.record()["kind"], "decided")
        # What holds in the whole project also holds in a new chat.
        answer = self._answer("What have we decided?")
        self.assertEqual(self._places(answer), [("Bats", 1, True)])
        self.store.forget(_uuid(5), "user")
        answer = self._answer("What have we decided?")
        self.assertEqual((answer.where, self._places(answer)),
                         ("project", [("Laser", 2, True)]))

    def test_wishes_are_no_decisions(self) -> None:
        for number in (2, 5):
            self.store.forget(_uuid(number), "user")
        self._remember("Bats", 6, self.SHORT)
        self.assertIn("I have not noted a decision in this chat yet.",
                      self._answer("What have we decided?", "Bats").text)
        answer = self._answer("What did I ask you to remember?", "Bats")
        self.assertIn(f"\n\n- {self.SHORT}\n\n*This", answer.text)
        self.assertEqual(answer.activity, "Reading what to remember")
        self._remember("Bats", 5, self.PROJECT)
        self.assertIn(self.SHORT, self._answer(
            "What have we decided?", "Bats").text)

    def test_nothing_is_remembered_yet(self) -> None:
        for number in (2, 5):
            self.store.forget(_uuid(number), "user")
        for question, place in (
            ("What did I ask you to remember?", "this chat"),
            ("What did I ask you to remember in this project?",
             "this project"),
        ):
            answer = self._answer(question, "Laser")
            self.assertTrue(answer.text.startswith(
                "You have not asked me to remember anything in "
                f"{place} yet."), answer.text)
            self.assertEqual((answer.references, answer.numbers), ((), ()))
        # These can be about something else.
        for question in ("What should you avoid?",
                         "Which rules do you follow?"):
            with self.subTest(question=question):
                self.assertIsNone(self._answer(question, "Laser"))

    def test_decisions_of_the_project(self) -> None:
        question = "Which decisions have we made in this project?"
        self._remember("Bats", 6, self.SHORT)
        answer = self._answer(question, "Laser")
        self.assertTrue(answer.text.startswith("\n\n".join((
            "**Always remembered in this project**", f"- {self.PROJECT}",
            "**Laser**", f"- {self.GREEN}", "**Bats**",
            f"- {self.SHORT}", "*This is"))))
        self.assertEqual((answer.where, answer.numbers), ("project", ()))
        others = self._answer("What have we decided in the other chats?",
                              "Laser")
        self.assertNotIn(self.GREEN, others.text)
        self.assertIn(self.PROJECT, others.text)
        # A chat that is kept out only keeps what holds everywhere.
        self.store.keep_out("conversation_Bats")
        answer = self._answer(question)
        self.assertNotIn(self.SHORT, answer.text)
        self.assertEqual(self._places(answer),
                         [("", 0, True), ("Laser", 2, True)])

    def test_what_is_remembered_about_a_topic(self) -> None:
        answer = self._answer("What do you remember about the laser?",
                              "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "**Always remembered about \u201claser\u201d**",
            f"- {self.GREEN}", "**What was said about \u201claser\u201d**",
            # The confirmation would only repeat the entry.
            "**Question 1**", "> Which lasers are there?",
            "488 nm and 532 nm.",
            f"*These are quotes from this chat. {_NOT_SEARCHED}*")))
        self.assertEqual(self._places(answer),
                         [("Laser", 2, True), ("Laser", 1, False)])
        self.assertEqual(answer.numbers, (1, 2))
        self.assertEqual(answer.activity, "Quoting 1 question")
        # Only an entry: the chat says nothing else about it.
        answer = self._answer("What do you remember about a pass?", "Laser")
        self.assertEqual(answer.text, "\n\n".join((
            "**Always remembered about \u201cpass\u201d**",
            f"- {self.PROJECT} *(whole project)*",
            f"*This is what you asked KíLín to remember. {_NOT_SEARCHED}*")))
        self.assertEqual((answer.where, answer.numbers), ("chat", ()))
        # Only quotes, here from the other chats.
        answer = self._answer("What do you remember about the laser?")
        self.assertNotIn("Always remembered", answer.text)
        self.assertIn(f"> {self.GREEN}", answer.text)
        self.assertEqual(answer.where, "other_chats")
        # Each topic can have one or the other, or nothing.
        answer = self._answer(
            "What do you remember about a pass, the laser or the tea?",
            "Bats")
        self.assertEqual(answer.text, "\n\n".join((
            "\u201ctea\u201d did not come up in the chats of this project.",
            "**Always remembered about \u201cpass\u201d**",
            f"- {self.PROJECT} *(whole project)*",
            "**What was said about \u201claser\u201d**", "**Question 2**",
            f"> {self.SHORT} Which laser scares them?", "None.",
            f"*These are quotes from this chat. {_NOT_SEARCHED}*")))
        self.assertEqual(self._places(answer),
                         [("Bats", 1, True), ("Bats", 2, False)])
        self.assertTrue(self._answer(
            "What do you remember about the tea kitchen?", "Laser",
        ).text.startswith("\u201ctea kitchen\u201d did not come up"))
        # An entry stays when its chat is kept out.
        self.store.keep_out("conversation_Bats")
        answer = self._answer("What do you remember about a pass?", "Laser")
        self.assertTrue(answer.text.startswith("**Always remembered about"))
        # Asked for what was said, a confirmation is quoted as before.
        answer = self._answer("Which laser did we choose?", "Laser")
        self.assertNotIn("Always remembered", answer.text)
        self.assertIn(f"> {self.GREEN}", answer.text)

    def test_summary_begins_with_it(self) -> None:
        answer = self._answer("Summarize this chat.", "Laser")
        self.assertTrue(answer.text.startswith("\n\n".join((
            "**Outline of this chat**", "**Always remembered**",
            f"- {self.GREEN}\n- {self.PROJECT} *(whole project)*",
            "**Topics**", "- **Which lasers are there?**"))))
        self.assertEqual(self._places(answer), [
            ("Laser", 2, True), ("Bats", 1, True), ("Laser", 1, False)])
        self.assertEqual(answer.numbers, (1, 2))
        answer = self._answer("Summarize all chats of this project.")
        self.assertTrue(answer.text.startswith("\n\n".join((
            "**Outline of this project**", "**Always remembered**",
            f"- {self.PROJECT}", "**Bats**", f"- **{self.SHORT}"))))
        self.assertIn("\n\n".join((
            "**Laser**", "Always remembered:", f"- {self.GREEN}",
            "Topics:", "- **Which lasers")), answer.text)
        self.assertEqual(
            sum(line.lstrip().startswith("- ")
                for line in answer.text.splitlines()),
            len(answer.references))
        # Other lists stay as they are.
        self.assertNotIn(self.PROJECT, self._answer(
            "What have we discussed?", "Laser").text)

    def test_summary_of_a_chat_with_nothing_else(self) -> None:
        self._save("Only", [_turn(8, self.SHORT, "Noted.",
                                  intent="remembering")])
        self._remember("Only", 8, self.SHORT)
        answer = self._answer("Summarize this chat.", "Only")
        self.assertEqual(answer.where, "chat")
        self.assertIn(f"- {self.SHORT}\n\n*This comes from the outline",
                      answer.text)
        self.assertNotIn("Topics", answer.text)
        # An empty chat has nothing of its own.
        self.assertEqual(self._answer("Summarize this chat.").where,
                         "project")

    def test_long_list_ends_with_the_latest(self) -> None:
        self._save("Many", [_turn(number, "Noted.")
                            for number in range(30, 90) if number % 28])
        for number in range(30, 65):
            if number % 28:
                self._remember("Many", number, f"We decided on {number}.")
        self._save("More", [_turn(number, "Noted.")
                            for number in range(90, 140) if number % 28])
        for number in range(90, 120):
            if number % 28:
                self._remember("More", number, f"We decided on {number}.")
        text = self._answer("What have we decided in this project?").text
        self.assertEqual(sum(line.startswith("- ")
                             for line in text.splitlines()), 60)
        self.assertRegex(text, r"\n\n\d more not listed here\.\n\n\*This")


if __name__ == "__main__":
    unittest.main()
