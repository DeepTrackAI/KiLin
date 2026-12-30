"""Answer what the user only tells in a session, without models.

A real workspace and its metadata are used. The answering model is replaced
by fixed replies, and its prompts are kept.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import kilin
from kilin import answering, rag
from kilin.conversation_memory.feedback import FeedbackSnapshot
from kilin.conversation_memory.index import _SavedMessage, _eligible
from kilin.conversation_memory.remembered import (
    RememberedEntry, RememberedSnapshot,
)
from kilin.repository import build_repository_manifest
from kilin.retrievals import build_lexical_index
from kilin.retrievals.code_graph import CodeGraph
from kilin.tools import ToolRequest
from tests.kilin._rag_support import _session
from tests.kilin.retrievals._support import chunk

TIMETABLE = "The first ferry leaves at 7:40. The way takes 25 minutes."
CREW = "Two sailors work on each ferry. The harbour office opens at 7:15."
TOLD = "The first ferry leaves at 7:10 now."


class TestStatementsInSession(unittest.TestCase):

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _open(self, type_id: str = "literature") -> rag.RAGSession:
        """Open a project of two documents without models."""

        project = kilin.initialize_project(self.root / type_id, type_id)
        texts = {Path("timetable.md"): TIMETABLE, Path("crew.md"): CREW}
        for path, text in texts.items():
            (project.source / path).write_text(text, encoding="utf-8")
        if type_id == "literature":
            kilin.apply_source_manifest(
                project, kilin.preview_source_manifest(project, [
                    kilin.RoleEdit(path.as_posix(), "paper")
                    for path in texts]))
        session = _session(project.root)
        session.project = project
        session.chunks = [
            chunk(str(number), text, path=path.as_posix(),
                  kind="markdown_text")
            for number, (path, text) in enumerate(texts.items())]
        session.indexes = SimpleNamespace(
            fingerprint="test-index", embedding_model_identity=None,
            semantic=rag.SemanticIndex(
                tuple(session.chunks), ((1.0, 0.0), (0.5, 0.5))),
            lexical=build_lexical_index(session.chunks),
            code_graph=CodeGraph((), ()))
        session.embedding_session.embed_query.return_value = [1.0, 0.0]
        session.source_card_vectors = None
        session._prepared_index_metadata = {"test": "configuration"}
        session._prepared_source_root = project.source.resolve()
        session._current_index_source_state = build_repository_manifest({
            "repository": str(project.source), "complete": True,
            "selected_files": [path.as_posix() for path in texts]})
        session.chat_session.last_finish_reason = "stop"
        session._save_conversation = lambda pending_turn, **_: (
            session.turns.append(pending_turn))
        self.side: list[str] = []
        return session

    def _tell(
        self, session: rag.RAGSession, message: str, note: str,
        judged: str = "1", **options,
    ) -> rag.ConversationTurn:
        """Send a message to a session; return its saved turn."""

        def side(_chat, _system, prompt, **_):
            """Reply to KíLín's own questions, and keep them."""
            self.side.append(prompt)
            return judged if "What is this message?" in prompt else (
                f'{{"intent": "{self.default}", "standalone": true}}')

        config = kilin.project_type(session.project.profile.type_id)
        self.default = config.default_intent
        self.side.clear()
        session.chat_session.reply.return_value = note
        with patch.object(answering, "side_reply", side_effect=side), \
                patch.object(rag, "side_reply", side_effect=side):
            session.ask(message, **options)
        return session.turns[-1]

    def _prompts(self, session: rag.RAGSession) -> tuple[str, str]:
        """Return the instructions and the message of the last answer."""

        history = session.chat_session.restore_history.call_args_list
        given = [call.args[0] for call in history
                 if call.args[0][0]["role"] == "system"][-1]
        return (given[0]["content"],
                session.chat_session.reply.call_args.args[0])

    def test_note_takes_the_place_of_an_answer(self) -> None:
        session = self._open()
        turn = self._tell(
            session, TOLD, "Noted: the first ferry leaves at 7:10 now [1]. "
            "The timetable still says 7:40 [1]. Should it be changed?")
        # Neither the router nor a summary: the message was judged once.
        self.assertEqual(len(self.side), 1)
        self.assertIn(TOLD, self.side[0])
        system, prompt = self._prompts(session)
        self.assertIn("is no question: it tells you something", system)
        self.assertNotIn("not found in the examined material", system)
        self.assertTrue(prompt.startswith(f"Message of the user:\n{TOLD}"))
        self.assertIn(TIMETABLE, prompt)
        self.assertNotIn("Answer using the evidence", prompt)
        # The user said the first sentence, and only one file is cited.
        self.assertEqual(turn.answer, (
            "Noted: the first ferry leaves at 7:10 now. The timetable still "
            "says 7:40 [1]. Should it be changed?"))
        self.assertEqual([(item.citation, item.path.name)
                          for item in turn.evidence], [(1, "timetable.md")])
        parameters = turn.parameters
        self.assertEqual(
            [parameters[name] for name in (
                "intent", "intent_history_policy", "retrieval_mode",
                "standalone", "related_turn_ids")],
            ["statement", "recent", "search", True, []])
        self.assertEqual(parameters["source_resolution"]["status"],
                         "project")
        self.assertEqual(parameters["representation"]["summary"],
                         "Noted: the first ferry leaves at 7:10 now.")
        self.assertNotIn("answer_guidance", parameters)

    def test_note_without_a_file_has_no_sources(self) -> None:
        session = self._open()
        turn = self._tell(session, "My aunt bakes the best cake.",
                          "Noted: your aunt bakes the best cake.")
        self.assertIn("Passages from the files", self._prompts(session)[1])
        self.assertEqual(turn.evidence, ())
        self.assertEqual(turn.answer, "Noted: your aunt bakes the best cake.")

    def test_what_the_user_says_gets_no_source_from_kilin(self) -> None:
        """Add no citation, although a file has the same words."""

        session = self._open()
        note = "Noted: two sailors work on each ferry."
        turn = self._tell(session, "Two sailors work on each ferry.", note)
        self.assertEqual((turn.answer, turn.evidence), (note, ()))
        # As an answer to a question, the same sentence gets one.
        with patch.object(rag, "summarize_answer", return_value=None):
            turn = self._tell(session, "Who works on a ferry?", note[7:])
        self.assertIn("[", turn.answer)

    def test_file_that_says_something_else_keeps_its_citation(self) -> None:
        """Only the first sentence of a note is from the user."""

        session = self._open()
        summer = "The ferry to the island starts in June, not in May."
        for told, note, kept in (
            (summer,
             f"Noted: {summer} [2] This contradicts [1], which states it "
             "starts on 4 May.",
             f"Noted: {summer} [2] This contradicts [1], which states it "
             "starts on 4 May."),
            (TOLD, "Noted: the first ferry leaves at 7:10 now. [2]",
             "Noted: the first ferry leaves at 7:10 now."),
            (TOLD,
             "Noted: the first ferry leaves at 7:10 now. [1] The first ferry "
             "leaves at 7:40.",
             "Noted: the first ferry leaves at 7:10 now. [1] The first ferry "
             "leaves at 7:40."),
        ):
            with self.subTest(note=note):
                self.assertEqual(
                    self._tell(session, told, note).answer, kept)

    def test_few_passages_are_enough(self) -> None:
        """Do not read all documents, also if the message names them all."""

        session = self._open()
        for most, options in ((1, {}), (5, {"retrieval_count": 1})):
            with self.subTest(most=most, options=options), \
                    patch.object(rag, "_MAX_NOTE_PASSAGES", most):
                turn = self._tell(session, "All documents are finished.",
                                  "Noted: they are finished.", **options)
                prompt = self._prompts(session)[1]
                self.assertEqual((TIMETABLE in prompt) + (CREW in prompt), 1)
                self.assertEqual(turn.answer, "Noted: they are finished.")

    def test_no_document_is_asked_for(self) -> None:
        """Take note also of what would need a document as a question."""

        session = self._open()
        for message, status in (
            ("That paper is out now.", "project"),
            ("The paper was accepted yesterday.", "project"),
            ("Both of them are wrong about the crew.", "project"),
            ("The letter in old_letter.pdf is lost.", "project"),
            ("All documents are finished.", "project"),
            ("I have corrected crew.md.", "restricted"),
        ):
            with self.subTest(message=message):
                session.turns.clear()
                turn = self._tell(session, message, "Noted: that is so.")
                self.assertEqual(turn.answer, "Noted: that is so.")
                self.assertEqual(
                    turn.parameters["source_resolution"]["status"], status)
                self.assertIn(TIMETABLE, self._prompts(session)[1])

    def test_note_when_nothing_is_found(self) -> None:
        session = self._open()
        with patch.object(session, "_retrieve", return_value=()):
            turn = self._tell(session, "All the papers are printed.",
                              "Noted: all papers are printed.")
        self.assertEqual(turn.answer, "Noted: all papers are printed.")
        self.assertNotIn("passage above", self._prompts(session)[1])

    def test_answer_goes_on_where_no_document_is_used(self) -> None:
        """Answer in creative brainstorming, instead of a mere note."""

        session = self._open("creative_brainstorming")
        with patch.object(rag, "summarize_answer", return_value=None):
            turn = self._tell(session, TOLD, "Then let us sing at sunrise.")
        self.assertEqual(turn.answer, "Then let us sing at sunrise.")
        self.assertEqual(turn.parameters["intent"], kilin.project_type(
            "creative_brainstorming").default_intent)

    def test_everything_else_is_answered_as_before(self) -> None:
        session = self._open()
        with patch.object(rag, "summarize_answer", return_value=None):
            for judged in ("2", "3", "4", "", "maybe"):
                with self.subTest(judged=judged):
                    turn = self._tell(session, "The times of the ferries.",
                                      "7:40 [1].", judged)
                    self.assertEqual(turn.parameters["intent"],
                                     "question_answering")
                    self.assertIn("Answer using the evidence",
                                  self._prompts(session)[1])

    def test_which_messages_can_be_statements(self) -> None:
        """Leave out what the caller or the wording has decided."""

        session = self._open()
        session.turns = [rag.ConversationTurn(
            "2026-01-01T00:00:00+00:00", "When does it leave?", "At 7:40 [1].",
            (), {})]
        for message, options, asked in (
            (TOLD, {}, True),
            (TOLD, {"from_documents": True}, True),
            (TOLD, {"reuse_evidence": True}, False),
            (TOLD, {"retrieval_query": "ferry"}, False),
            ("Make it shorter.", {}, False),
            ("From now on, use SI units. Write a report on the ferry.", {},
             False),
            ("Did we discuss the harbour office.", {}, False),
        ):
            with self.subTest(message=message, options=options):
                route = Mock(side_effect=RuntimeError("routed"))
                with patch.object(session, "_route", route), \
                        self.assertRaisesRegex(RuntimeError, "routed"):
                    session.ask(message, **options)
                self.assertIs(route.call_args.kwargs["statements"], asked)

    def test_yes_replies_to_the_question_of_a_note(self) -> None:
        """Name the question, and look up nothing: "yes" is in no file."""

        session = self._open()
        self._tell(session, TOLD, "Noted: 7:10. Should the timetable change?")
        with patch.object(session, "_retrieve") as search:
            turn = self._tell(session, "Yes, please.",
                              "Noted: the timetable needs the new time.")
        search.assert_not_called()
        self.assertEqual((self.side, turn.evidence), ([], ()))
        prompt = self._prompts(session)[1]
        self.assertIn(
            "You asked the user:\nShould the timetable change?\n\n"
            "Reply of the user:\nYes, please.", prompt)
        self.assertNotIn(TIMETABLE, prompt)
        self.assertEqual(
            [turn.parameters[name] for name in (
                "intent", "standalone", "related_turn_ids",
                "history_turn_ids")], ["statement", False, [1], [1]])

    def test_yes_after_an_ordinary_answer_is_searched(self) -> None:
        """What that question offered can need the files."""

        session = self._open()
        with patch.object(rag, "summarize_answer", return_value=None):
            self._tell(session, "When does the first ferry leave?",
                       "At 7:40 [1]. Do you want the way back too?")
            search = session._retrieve
            with patch.object(session, "_retrieve",
                              side_effect=search) as found:
                turn = self._tell(session, "Yes, please.", "At 18:00 [1].")
        found.assert_called_once()
        self.assertEqual(turn.parameters["intent"], self.default)
        self.assertIn(TIMETABLE, self._prompts(session)[1])

    def test_later_question_looks_past_the_note(self) -> None:
        """Keep the document that was discussed before the note."""

        session = self._open()
        with patch.object(rag, "summarize_answer", return_value=None):
            self._tell(session, "What does timetable.md say?",
                       "The first ferry leaves at 7:40 [1].")
            note = self._tell(session, "We only look at the summer.",
                              "Noted: only the summer.")
        self.assertEqual(note.parameters["related_turn_ids"], [1])
        view = session._ordinary_source_view(ToolRequest(
            "What are its limits?", "What are its limits?",
            earlier=session._earlier_turns(
                answering.RouteDecision("question_answering", False, (2,))),
        ), kilin.project_type("literature").intents["question_answering"])
        self.assertEqual(view.operation.scope.paths, (Path("timetable.md"),))
        self.assertEqual(view.operation.scope.mode, "restricted")

    def test_router_decides_only_what_a_question_is_about(self) -> None:
        """Ask it about a follow-up question, but not about a statement."""

        session = self._open()
        for message, judged, asked in (
            ("We only look at the summer.", "1", 0),
            ("Tell me more about the summer.", "2", 1),
        ):
            with self.subTest(message=message), patch.object(
                    rag, "summarize_answer", return_value=None):
                session.turns.clear()
                self._tell(session, "What does timetable.md say?",
                           "The first ferry leaves at 7:40 [1].")
                self._tell(session, message, "Only the summer.", judged)
                self.assertEqual(sum(
                    "The conversation was about timetable.md" in prompt
                    for prompt in self.side), asked)

    def test_note_can_be_regenerated(self) -> None:
        session = self._open()
        self._tell(session, TOLD, "Noted: at 7:10.")
        self.assertEqual(session.regeneration().reason, "same_answer")
        session.chat_session.temperature = 0.9
        self.assertIsNone(session.regeneration().reason)

    def test_only_wishes_about_the_text_count(self) -> None:
        """Leave out what the user settled: a file says something else."""

        session = self._open()
        wish = "Always write times as 7.10."
        settled = "We decided to take the second ferry."
        entries = tuple(
            RememberedEntry(uuid4().hex, "user", number, text, True)
            for number, text in enumerate((wish, settled), 1))
        self._tell(session, TOLD, "Noted: at 7:10.")
        with patch.object(rag.RememberedStore, "load",
                          return_value=RememberedSnapshot(entries=entries)):
            # A new wish can change the note.
            self.assertIsNone(session.regeneration().reason)
            turn = self._tell(session, TOLD, "Noted: at 7.10.")
        system, prompt = self._prompts(session)
        self.assertIn(wish, system)
        self.assertNotIn(settled, system + prompt)
        self.assertEqual(turn.parameters["remembered"]["given"], [wish])


class TestStatementsInMemory(unittest.TestCase):

    def test_what_the_user_told_is_kept(self) -> None:
        """Treat a statement in the memory like a question."""

        config = kilin.project_type("reviewing")
        for intent, kept in (("statement", True), ("remembering", False),
                             ("question_answering", True), (None, False)):
            with self.subTest(intent=intent):
                message = _SavedMessage(
                    turn_uuid=uuid4().hex, role="user", text=TOLD,
                    timestamp="", intent=intent, conversation_id="a",
                    conversation_name="", turn_number=1)
                self.assertEqual(
                    _eligible(message, config, FeedbackSnapshot("", {})),
                    (kept, 0))


if __name__ == "__main__":
    unittest.main()
