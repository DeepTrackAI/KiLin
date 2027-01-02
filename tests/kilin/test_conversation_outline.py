"""Outline saved conversations without a model.

Small saved turns tell which questions belong to one topic, which turns are
left out, and what is quoted for each question. Wordings of answers that did
not find something are those of real recorded answers.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kilin.answering import _router_prompt, turn_representation
from kilin.conversation_memory.feedback import FeedbackSnapshot, FeedbackStore
from kilin.conversation_memory.models import MessageFeedback
from kilin.conversation_memory.remembered import (
    RememberedEntry, RememberedSnapshot,
)
from kilin.conversation_outline import (
    ANSWERED, NOT_FOUND, UNANSWERED, outline_conversation,
)
from kilin.project_type import project_type
from kilin.rag import ConversationTurn, RAGSession
from kilin.regeneration import REPLACES_FIELD


def _uuid(number):
    """Return a valid turn identity that shows its number."""
    return f"{number:012x}40008000000000000000"


def _turn(number, question, answer="An answer. It goes on.", *, related=(),
          summary=None, **parameters):
    """Build one saved turn, by default of a direct answer from documents."""
    turn = SimpleNamespace(question=question, answer=answer, evidence=())
    representation = turn_representation(turn, number, summary=summary)
    if summary is not None:
        representation["summary_model"] = "router"
    return {
        "timestamp": f"2026-12-24T10:{number:02d}:00+00:00",
        "question": question, "answer": answer, "evidence": [],
        "conversation_turn_uuid": _uuid(number), "parameters": {
            "intent": "question_answering", "intent_history_policy":
            "relevant", "intent_retrieval_mode": "search",
            "related_turn_ids": list(related),
            "representation": representation, **parameters}}


class TestConversationOutline(unittest.TestCase):

    def _outline(self, turns, marks=None, entries=()):
        return outline_conversation(turns, FeedbackSnapshot(
            "", {_uuid(number): {role: MessageFeedback(**mark)}
                 for (number, role), mark in (marks or {}).items()}),
            RememberedSnapshot("revision", entries=tuple(
                RememberedEntry(_uuid(number), role, 1, text, project)
                for number, role, text, project in entries)))

    def _numbers(self, turns, marks=None):
        """Return the topics as numbers of turns, and the turns left out."""
        outline = self._outline(turns, marks)
        return ([[entry.number for entry in topic.entries]
                 for topic in outline.topics], list(outline.left_out))

    def test_topics_follow_the_saved_relations(self) -> None:
        turns = [
            _turn(1, "Which lasers are there?"),
            _turn(2, "How many samples are planned?"),
            _turn(3, "Which laser fits the dye?", related=[1]),
            # Points back without a relation: the question before.
            _turn(4, "And with 25 ms?"),
            # The latest of several relations counts.
            _turn(5, "Compare the lasers and the samples.", related=[1, 2]),
            _turn(6, "Where are the data stored?"),
        ]
        self.assertEqual(self._numbers(turns),
                         ([[1, 3, 4], [2, 5], [6]], []))
        topic = self._outline(turns).topics[0]
        self.assertEqual(topic.title, "Which lasers are there?")
        entry = topic.entries[1]
        self.assertEqual((entry.turn_uuid, entry.question, entry.result,
                          entry.status),
                         (_uuid(3), "Which laser fits the dye?",
                          "An answer.", ANSWERED))

    def test_what_the_user_only_told(self) -> None:
        outline = self._outline([
            _turn(1, "We use the 532 nm laser.", intent="statement"),
            _turn(2, "Is it strong?", related=[1]),
            _turn(3, "The lab is closed.", intent="statement"),
            _turn(4, "No, the 488 nm one.", intent="statement",
                  related=[1])])
        self.assertEqual(
            [[entry.told for entry in topic.entries]
             for topic in outline.topics], [[True, False, True], [True]])
        # In their order, over all topics.
        self.assertEqual([entry.number for entry in outline.told], [1, 3, 4])

    def test_empty_conversation(self) -> None:
        outline = self._outline([])
        self.assertEqual((outline.topics, outline.left_out), ((), ()))
        self.assertEqual(outline.with_status(ANSWERED), ())

    def test_rejected_turns_are_left_out_but_still_connect(self) -> None:
        turns = [
            _turn(1, "Which lasers are there?"),
            _turn(2, "Which laser fits the dye?", related=[1]),
            _turn(3, "And the camera?"),
        ]
        for mark in ({"reaction": "disliked"}, {"excluded": True}):
            for role in ("user", "assistant"):
                with self.subTest(mark=mark, role=role):
                    # The next question gives the topic its title.
                    self.assertEqual(
                        self._numbers(turns, {(1, role): mark}),
                        ([[2, 3]], [1]))
                    self.assertEqual(
                        self._numbers(turns, {(2, role): mark}),
                        ([[1, 3]], [2]))
        self.assertEqual(self._numbers(turns, {
            (1, "assistant"): {"saved": True, "reaction": "liked"}}),
            ([[1, 2, 3]], []))

    def test_replaced_answer_counts_in_a_branch_before_it(self) -> None:
        turns = [
            _turn(1, "Which lasers are there?"),
            _turn(2, "Which one fits?", related=[1]),
            _turn(3, "Which one fits?", related=[1], **{
                REPLACES_FIELD: _uuid(2)}),
        ]
        self.assertEqual(self._numbers(turns), ([[1, 3]], [2]))
        self.assertEqual(self._numbers(turns[:2]), ([[1, 2]], []))

    def test_small_talk_and_questions_about_kilin(self) -> None:
        quiet = {"intent": "small_talk", "intent_history_policy": "none",
                 "intent_retrieval_mode": "none", "intent_tool_used": False}
        turns = [
            _turn(1, "Hello!", **quiet),
            _turn(2, "What can you do?", tool={"name": "assistant_guide"},
                  **{**quiet, "intent": "assistant_help",
                     "intent_tool_used": True}),
            _turn(3, "Which lasers are there?"),
            _turn(4, "Thanks!", **quiet),
            # It goes on with the question, not with the thanks.
            _turn(5, "And for the camera?"),
        ]
        self.assertEqual(self._numbers(turns), ([[3, 5]], [1, 2, 4]))

    def test_confirmations_belong_to_no_topic(self) -> None:
        quiet = {"intent": "remembering", "intent_retrieval_mode": "none"}
        turns = [
            _turn(1, "Which lasers are there?"),
            _turn(2, "Remember that we use 25 ms.", "I'll remember this for "
                  "this chat: \u201cRemember that we use 25 ms.\u201d",
                  **quiet),
            # It goes on with the question before.
            _turn(3, "And for the camera?"),
            _turn(4, "Always answer in German.", **quiet),
            _turn(5, "Always answer in German.", **quiet, **{
                REPLACES_FIELD: _uuid(4)}),
        ]
        self.assertEqual(self._numbers(turns), ([[1, 3]], [2, 4, 5]))
        entries = [(2, "user", "Remember that we use 25 ms.", False),
                   (4, "user", "Always answer in German.", False)]
        outline = self._outline(turns, entries=entries)
        self.assertEqual(
            [(entry.number, entry.line()) for entry in outline.confirmed],
            [(2, "Remember that we use 25 ms."),
             (5, "Always answer in German.")])
        self.assertEqual(outline.forgotten, ())
        for role in ("user", "assistant"):
            outline = self._outline(
                turns, {(2, role): {"reaction": "disliked"}}, entries)
            self.assertEqual([entry.number for entry in outline.confirmed],
                             [5])
        # The user removed one, or both.
        outline = self._outline(turns, entries=entries[1:])
        self.assertEqual([entry.number for entry in outline.confirmed], [5])
        self.assertEqual(outline.forgotten, (2,))
        outline = self._outline(turns)
        self.assertEqual((outline.confirmed, outline.forgotten),
                         ((), (2, 4, 5)))
        self.assertNotIn("25 ms", outline.markdown())

    def test_what_is_remembered_stands_before_the_topics(self) -> None:
        turns = [
            _turn(1, "Which lasers are there?"),
            _turn(2, "We use 25 ms. And the camera?"),
            _turn(3, "We use 25 ms. And the camera?", **{
                REPLACES_FIELD: _uuid(2)}),
        ]
        outline = self._outline(turns, entries=[
            (9, "user", "Use metres.", True),
            (2, "user", "We use 25 ms.", False),
            (8, "user", "Only in another chat.", False),
            (3, "assistant", "There are two lasers.", True)])
        self.assertEqual(
            [(item.entry.text, item.number) for item in outline.remembered],
            # A question that was asked again has the place of the last turn.
            [("Use metres.", 0), ("We use 25 ms.", 3),
             ("There are two lasers.", 3)])
        self.assertEqual(outline.revision, "revision")
        self.assertTrue(outline.markdown().startswith(
            "**Always remembered**\n\n"
            "- Use metres. *(whole project)*\n- We use 25 ms.\n"
            "- There are two lasers. *(whole project)*\n\n"
            "**Topics**\n\n- **Which lasers are there?**"))
        alone = self._outline([], entries=[(9, "user", "Use metres.", True)])
        self.assertEqual(
            alone.markdown(), "**Always remembered**\n\n"
            "- Use metres. *(whole project)*")

    def test_questions_that_the_documents_do_not_answer(self) -> None:
        question = "At which temperature are the samples measured?"
        for answer in (
            "The examined material does not state at which temperature the "
            "samples are measured.",
            "calibration.txt doesn\u2019t mention a temperature.",
            "The temperature is not explicitly specified in the documents.",
            "There is no information about the temperature in the paper.",
            "<think>Let me see.</think>The notes do not say it. Ask the lab.",
        ):
            with self.subTest(answer=answer):
                outline = self._outline([_turn(1, question, answer)])
                self.assertEqual(
                    [e.number for e in outline.with_status(NOT_FOUND)], [1])
        # The saved sentence can say it when the answer begins with more.
        outline = self._outline([_turn(
            1, question, "We need the logs for this. They are missing.",
            summary="The material does not specify the temperature.")])
        self.assertEqual(outline.topics[0].entries[0].status, NOT_FOUND)

    def test_other_answers_are_answers(self) -> None:
        missing = "The examined material does not state it."
        for changes in (
            # No question, but a decision of the user.
            {"question": "We take a 40x objective."},
            # A list or a report says something else with these words.
            {"tool": {"name": "scan_and_list"}},
            {"answer": "The samples are measured at 20 degrees [1]."},
            {"answer": "The paper does not establish biological use."},
            {"answer": "At 20 degrees. The paper does not state why."},
            {"answer": "It does not depend on the temperature."},
        ):
            with self.subTest(changes=changes):
                turn = _turn(**{"number": 1, "question": "How warm is it?",
                                "answer": missing, **changes})
                entry = self._outline([turn]).topics[0].entries[0]
                self.assertEqual(entry.status, ANSWERED)
        for tool in ("find_fact", "batch_review"):
            turn = _turn(1, "How warm is it?", missing, tool={"name": tool})
            self.assertEqual(self._outline([turn]).topics[0].entries[0].status,
                             NOT_FOUND)

    def test_incomplete_answers_are_unanswered(self) -> None:
        turns = [
            _turn(1, "Summarize all papers.", completion={
                "status": "partial"}),
            _turn(2, "Which lasers are there?"),
            _turn(3, "Why?", completion={"status": "incomplete"}),
        ]
        outline = self._outline(turns)
        self.assertEqual([e.number for e in outline.with_status(UNANSWERED)],
                         [1, 3])

    def test_statements_leave_nothing_open(self) -> None:
        answers = {"completion": {"status": "partial"},
                   "summary": "The statement is supported by"}
        for message in (
            # 290 Q2, and other decisions and remarks of a user.
            "We use the 532 nm laser with an exposure of 25 ms.",
            "The 532 nm laser is broken, so we take the 561 nm one.",
            "We've decided against it. It takes too long.",
            "OK, I have not read the paper yet.",
            "Our control and the second sample were mixed up.",
        ):
            with self.subTest(message=message):
                outline = self._outline([_turn(1, message, **answers)])
                entry = outline.topics[0].entries[0]
                self.assertEqual((entry.status, entry.result, entry.line()),
                                 (ANSWERED, "", message))
        # A complete answer still tells what came out.
        entry = self._outline([_turn(
            1, "We take a 40x objective.", summary="It resolves more.")
        ]).topics[0].entries[0]
        self.assertEqual((entry.status, entry.result),
                         (ANSWERED, "It resolves more."))
        for message in (
            "We need a table of the lasers.",
            "I'd like a summary.",
            "I have a question about the dye.",
            "I always forget how to cite a thesis.",
            "We should compare both papers.",
            "The same for calibration.txt.",
            "The lasers that are used with 25 ms.",
            "The laser is broken. Which one do we take?",
            "The laser is broken. Write that into the plan.",
            "Correct my text: The laser is broken.",
            "The laser is broken. " * 30,
        ):
            with self.subTest(message=message[:60]):
                outline = self._outline([_turn(1, message, **answers)])
                self.assertEqual(outline.topics[0].entries[0].status,
                                 UNANSWERED)

    def test_results_are_quoted_as_far_as_they_were_saved(self) -> None:
        long = "The first laser " + "is very bright and " * 20 + "red."
        self.assertGreater(len(long), 200)
        turn = _turn(1, "Which laser?", summary=long)
        self.assertEqual(self._outline([turn]).topics[0].entries[0].result,
                         long)
        # As saved by earlier versions, and as cut from an answer.
        del turn["parameters"]["representation"]["full_summary"]
        for saved in (turn, _turn(1, "Which laser?", long)):
            result = self._outline([saved]).topics[0].entries[0].result
            self.assertEqual(result, long[:200] + "\u2026")
        turn = _turn(1, "Which laser?", summary="The red one fits [1].")
        self.assertEqual(self._outline([turn]).topics[0].entries[0].result,
                         "The red one fits.")
        # Nothing came out of a statement that the answer only repeats.
        turn = _turn(1, "We use the red laser.", "We use the red laser!")
        self.assertEqual(self._outline([turn]).topics[0].entries[0].result, "")

    def test_results_have_no_markdown(self) -> None:
        for saved, expected in (
            # 260 Q3: the beginning of an answer, without a sentence.
            ("**calibration.txt**\n- The 532 nm laser is one of three.",
             "calibration.txt The 532 nm laser is one of three."),
            ("## Result\n> The *red* laser, `laser_2`, fits.",
             "Result The red laser, laser_2, fits."),
            ("See [the plan](trial_plan.md) for 2 * 3 * 4 samples.",
             "See the plan for 2 * 3 * 4 samples."),
            ("__init__ reads trial_plan.md; **open", "__init__ reads "
             "trial_plan.md; **open"),
        ):
            with self.subTest(saved=saved):
                turn = _turn(1, "Which laser?")
                representation = turn["parameters"]["representation"]
                for name in ("summary", "full_summary"):
                    representation[name] = saved
                    entry = self._outline([turn]).topics[0].entries[0]
                    self.assertEqual(entry.result, expected)

    def test_outline_as_a_text_to_copy(self) -> None:
        pasted = "Correct my text:\n\n" + "Lasers are **very** bright. " * 20
        turns = [
            _turn(1, "Which lasers are there?", summary="There are three."),
            _turn(2, "Which one fits the *dye*?", related=[1],
                  summary="The red one."),
            _turn(3, "Which dye is used?", "The paper does not state it."),
            _turn(4, "We use the red laser.", "We use the red laser."),
            _turn(5, pasted, completion={"status": "incomplete"}),
        ]
        outline = self._outline(turns)
        text = outline.markdown()
        beginning = "Correct my text: " + "Lasers are very bright. " * 20
        self.assertEqual(text.splitlines(), [
            "- **Which lasers are there?** \u2192 There are three.",
            "  - Which one fits the dye? \u2192 The red one.",
            "- **Which dye is used?** \u2192 Not found in the documents",
            "- **We use the red laser.**",
            f"- **{beginning[:200].rsplit(' ', 1)[0]}\u2026** "
            "\u2192 No complete answer",
            "",
            "**Not found in the documents**",
            "",
            "- Which dye is used?",
        ])
        self.assertEqual(outline.questions, 5)
        self.assertEqual(self._outline(turns[:2]).markdown().count("\n"), 1)
        self.assertEqual(self._outline([]).markdown(), "")
        self.assertEqual(self._outline([]).questions, 0)

    def test_loaded_turns_and_records_are_alike_and_unchanged(self) -> None:
        records = [_turn(1, "Which lasers are there?"),
                   _turn(2, "Which one fits?")]
        before = deepcopy(records)
        loaded = [ConversationTurn(**{
            **record, "evidence": tuple(record["evidence"])})
            for record in records]
        self.assertEqual(self._outline(records), self._outline(loaded))
        self.assertEqual(records, before)


class TestSavedSentence(unittest.TestCase):
    """The complete sentence is saved and never reaches the router."""

    def test_only_a_long_sentence_of_the_model_is_kept_twice(self) -> None:
        turn = SimpleNamespace(question="Which laser?", evidence=(),
                               answer="A long answer " * 40)
        long = "The laser " + "is bright and " * 20 + "red."
        self.assertEqual(turn_representation(turn, 1, summary=long)[
            "full_summary"], long)
        for summary in (None, "The red laser fits."):
            self.assertNotIn("full_summary", turn_representation(
                turn, 1, summary=summary))

    def test_routing_prompt_is_unchanged(self) -> None:
        turn = SimpleNamespace(question="Which laser?", evidence=(),
                               answer="The red one. It is bright.")
        long = "The laser " + "is bright and " * 20 + "red."
        saved = {**turn_representation(turn, 1, summary=long), "skip": False}
        plain = {k: v for k, v in saved.items() if k != "full_summary"}
        project = project_type("literature")
        self.assertEqual(
            _router_prompt(project, [saved], "And blue?", frozenset()),
            _router_prompt(project, [plain], "And blue?", frozenset()))


class TestSessionOutline(unittest.TestCase):

    def test_session_uses_the_marks_of_its_project(self) -> None:
        session = object.__new__(RAGSession)
        records = [_turn(1, "Which lasers are there?"),
                   _turn(2, "How many samples are planned?")]
        session.turns = [ConversationTurn(**{
            **record, "evidence": ()}) for record in records]
        session.project = SimpleNamespace(root=Path("project"))
        marks = FeedbackSnapshot("", {_uuid(1): {
            "assistant": MessageFeedback(reaction="disliked")}})
        with patch.object(FeedbackStore, "load", return_value=marks):
            outline = session.outline()
        self.assertEqual([topic.title for topic in outline.topics],
                         ["How many samples are planned?"])
        self.assertEqual(outline.left_out, (1,))


if __name__ == "__main__":
    unittest.main()
