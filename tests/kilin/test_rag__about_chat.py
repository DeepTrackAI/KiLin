"""Answer questions about the chat in the real answer state machine.

A chat is saved and read as in the app; only the models, the routing and the
document search are replaced, so that the tests can tell whether they were
used. What the answers say is covered by the tests of ``chat_answers``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from kilin import rag
from kilin.answering import RouteDecision
from kilin.conversation_format import conversation_state
from kilin.conversations import ConversationStore
from kilin.regeneration import RegenerationRefused
from kilin.trace_logging import NullTraceLogger
from tests.kilin._rag_support import _answer_patches, _intent, _session

_QUESTION = "What have we discussed?"
_STATEMENT = "We use the 532 nm laser [1]. It is stronger 【2】."


class _Trace(NullTraceLogger):
    """Collect emitted events without files."""

    include_content = False

    def __init__(self):
        super().__init__()
        self.events = {}

    def emit(self, event_type, **values):
        self.events.setdefault(event_type, []).append(values.get("data"))


class TestQuestionsAboutTheChat(unittest.TestCase):

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.store = ConversationStore(self.root)
        self.chat = self.store.create()
        self.session = session = _session(self.root)
        session.conversation_path = self.store.state_path(self.chat)
        session.trace = _Trace()
        session.project.profile.seed = 42
        self.intent = _intent()
        self.model = session.chat_session.reply

    def _call(self, method, *arguments, decision=None, **options):
        """Run one question, up to the saved conversation file."""
        with _answer_patches(self.session, self.intent, decision) as mocks:
            mocks.save.side_effect = lambda **values: (
                rag.RAGSession._save_conversation(self.session, **values))
            self.mocks = mocks
            method(*arguments, **options)
        return self.session.turns[-1]

    def _ask(self, question=_QUESTION, **options):
        return self._call(self.session.ask, question, **options)

    def _saved(self):
        """Return the turns as the conversation file has them."""
        return conversation_state(json.loads(
            self.session.conversation_path.read_text(encoding="utf-8")
        ))["turns"]

    def test_saved_turns_answer_without_a_model(self):
        self._ask(_STATEMENT)
        calls, pieces = self.model.call_count, []
        turn = self._ask(token_callback=pieces.append)
        self.mocks.route.assert_not_called()
        self.mocks.retrieve.assert_not_called()
        self.assertEqual(self.model.call_count, calls)
        # Citations in the user's words stay as they are.
        self.assertIn(f"- **{_STATEMENT}**", turn.answer)
        self.assertEqual("".join(pieces).split()[:3],
                         turn.answer.split()[:3])
        values = turn.parameters
        self.assertEqual(
            (values["intent"], values["retrieval_mode"], turn.evidence),
            ("about_the_chat", "none", ()))
        self.assertEqual(
            (values["related_turn_ids"], values["history_turn_ids"]),
            ([], [1]))
        self.assertEqual(values["about_chat"], {
            "kind": "covered", "where": "chat"})
        self.assertEqual(values["chat_references"], [{
            "conversation_id": self.chat.conversation_id, "number": 1,
            "turn_uuid": self.session.turns[0].conversation_turn_uuid}])
        self.assertNotIn("invalid_citations", values)
        self.assertNotIn("summary_model", values["representation"])
        self.assertEqual(values["representation"]["summary"],
                         "Topics in this chat: listed from the saved "
                         "questions.")
        self.assertEqual(self._saved()[-1]["answer"], turn.answer)
        labels = [step.label for step in turn.timeline.steps]
        self.assertEqual(labels[:2], [
            "About the chat identified (about_the_chat)",
            "Reading the outline of this chat"])

    def test_trace_tells_why_no_model_was_used(self):
        self._ask(_STATEMENT)
        self._ask()
        events = self.session.trace.events
        self.assertEqual(events["turn.about_chat.recognized"], [{
            "kind": "covered", "where": "chat", "formatted": False,
            "answered": True, "references": 1}])
        decided = events["intent.classification.decided"][-1]
        self.assertEqual(decided["shortcut"], "about_chat:covered")
        self.assertEqual(decided["classification"], {
            "intent": "about_the_chat", "standalone": True,
            "related_turn_ids": [], "refers_back": False})

    def test_question_that_the_outline_does_not_answer(self):
        self._ask(_STATEMENT)
        turn = self._ask("Summarize this chat in two sentences.")
        self.mocks.route.assert_called_once()
        self.mocks.retrieve.assert_called_once()
        self.assertNotIn("about_chat", turn.parameters)
        self.assertEqual(turn.answer, "model answer")
        self.assertFalse(self.session.trace.events[
            "turn.about_chat.recognized"][-1]["answered"])

    def test_regenerating(self):
        self._ask(_STATEMENT)
        self._ask()
        for settings in (None, {"temperature": 0.9}):
            with self.subTest(settings=settings), self.assertRaises(
                    RegenerationRefused) as caught:
                self._call(self.session.regenerate,
                           generation_settings=settings)
            self.assertEqual(caught.exception.reason, "same_answer")

    def test_other_evidence_is_wanted(self):
        self._ask(_STATEMENT)
        for options in ({"retrieval_query": "laser"},
                        {"reuse_evidence": True}):
            with self.subTest(options=options):
                self.assertNotIn(
                    "about_chat", self._ask(**options).parameters)

    def test_next_question_sees_the_answer(self):
        self._ask(_STATEMENT)
        self._ask("Which camera is used?")
        self._ask()
        self._ask("And why that one?", decision=RouteDecision(
            self.intent.intent_id, False, refers_back=True))
        history = self.session.chat_session.restore_history.call_args.args[0]
        self.assertEqual(history[-2]["content"], _QUESTION)
        self.assertIn("- **Which camera is used?**", history[-1]["content"])
        # In the outline, it belongs to the question before the list.
        outline = self.session.outline()
        self.assertEqual(
            [[entry.number for entry in topic.entries]
             for topic in outline.topics], [[1], [2, 4]])
        self.assertEqual(outline.left_out, (3,))

    def test_project_type_that_recognizes_the_question(self):
        """In minutes of meetings, "we" are not the user and KíLín."""

        self._ask(_STATEMENT)
        for field, pattern in (("cues", r"\bhave we discussed\b"),
                               ("shortcuts", r"what have .+")):
            self.intent = replace(
                _intent(), **{field: (re.compile(pattern, re.I),)})
            with self.subTest(field=field):
                self.assertNotIn("about_chat", self._ask().parameters)

    def test_session_without_a_router(self):
        self._ask(_STATEMENT, use_router=False)
        turn = self._ask(use_router=False)
        self.assertEqual(turn.parameters["intent"], "about_the_chat")


if __name__ == "__main__":
    unittest.main()
