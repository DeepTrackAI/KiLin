"""Validate, replay, compare and repeat questions about the chat.

Such a question is answered with quotes of the saved turns, and on request once
more from the documents. A replay has to quote the corresponding turns of its
own, and to ask for the documents where the recording did.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from unittest.mock import patch

from kilin import rag
from kilin.conversation_format import conversation_state
from kilin.system_testing.transcripts import render_transcript
from tests.kilin.system_testing._replay_support import ReplayFixture

_STATEMENT = "We use the 532 nm laser."
_QUESTION = "Which laser did we choose?"


class TestQuestionsAboutTheChatReplay(ReplayFixture):

    def _record(self):
        """Record quotes, the answer from the documents, and another one."""
        self.fixture._ask(_STATEMENT)
        self.fixture._ask(_QUESTION)
        self.engine.session.chat_session.sampled_calls = 1
        self.fixture._ask(_QUESTION, from_documents=True)
        self.fixture._regenerate()
        self.fixture._ask("What have we discussed?")
        self.engine.close()

    def _turns(self, root):
        """Return the turns of the only chat of a workspace."""
        path, = (root / "logs/traces").glob("conversation_*.json")
        return conversation_state(json.loads(
            path.read_text(encoding="utf-8")))["turns"]

    def _activated(self):
        """Let the replayed answers be random, like the recorded ones."""
        activate = self.fixture._activate

        def random(*args, **kwargs):
            session = activate(*args, **kwargs)
            session.chat_session.sampled_calls = 1
            return session

        return patch("kilin.gui.engine.RAGSession", random)

    def test_recording_is_a_reference(self):
        self._record()
        report = self.experiment.validate()
        self.assertTrue(report.valid, report.issues)
        self.assertEqual([op.kind for op in report.operations], [
            "create_project", "ask", "ask", "ask", "regenerate", "ask",
            "close_project"])
        self.assertEqual(
            [op.request.get("from_documents") for op in report.operations],
            [None, None, None, True, None, None, None])
        self.assertEqual(
            [("about_chat" in turn["parameters"],
              turn["parameters"].get("from_documents"))
             for turn in self._turns(self.experiment.workspace)],
            [(False, None), (True, None), (False, True), (False, True),
             (True, None)])

    def test_replay_quotes_its_own_turns(self):
        self._record()
        with self._model(), self._activated():
            result = self.experiment.replay(self.target)
        self.assertTrue(result.validation.valid, result.validation.issues)
        old = self._turns(self.experiment.workspace)
        new = self._turns(self.target)
        # The models of the replay write another sentence for each answer.
        self.assertEqual(
            [turn["answer"].replace("New", "Summary") for turn in new],
            [turn["answer"] for turn in old])
        self.assertIn(f"> {_STATEMENT}", new[1]["answer"])
        mapped = [turn["conversation_turn_uuid"] for turn in new]
        for number, quoted in ((1, [0]), (4, [0, 3])):
            self.assertEqual(
                [item["turn_uuid"] for item in new[number]["parameters"][
                    "chat_references"]], [mapped[item] for item in quoted])
        self.assertEqual(
            [turn["parameters"].get("from_documents") for turn in new],
            [None, None, True, True, None])

    def test_every_question_can_be_repeated_by_itself(self):
        self._record()
        seen = []
        with self._model():
            model = rag.RAGSession.ask

            def ask(session, question, **options):
                seen.append((question, options.get("from_documents", False)))
                return model(session, question, **options)

            with patch.object(rag.RAGSession, "ask", ask):
                outcomes = self.experiment.repeat_questions()
        self.assertEqual({item.status for item in outcomes}, {"same"})
        self.assertEqual(seen, [
            (_STATEMENT, False), (_QUESTION, False), (_QUESTION, True),
            (_QUESTION, True), ("What have we discussed?", False)])

    def test_records_that_disagree_are_no_reference(self):
        self._record()
        path, = (self.experiment.workspace / "logs/traces").glob(
            "conversation_*.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        for turn in conversation_state(payload)["turns"]:
            turn["parameters"].pop("from_documents", None)
        path.write_text(json.dumps(payload), encoding="utf-8")
        report = self.experiment.validate()
        self.assertFalse(report.valid)

    def test_transcript_tells_where_an_answer_comes_from(self):
        self._record()
        page = render_transcript(self.experiment.workspace)
        sections = page.split("\n### ")[1:]
        self.assertIn("answered from the chat itself", sections[1])
        self.assertIn("Questions quoted or listed", sections[1])
        self.assertIn("from the documents, not from the chat", sections[2])
        self.assertNotIn("Questions quoted or listed", sections[2])
