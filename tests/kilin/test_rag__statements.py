"""Answer what the user only tells in a session, without models.

A real workspace and its metadata are used. The models are replaced by fixed
replies, and what they are asked is kept.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import kilin
from kilin import answering, rag
from kilin._model_completion import (
    GenerationCancelled, IncompleteModelResponse,
)
from kilin.conversation_memory.feedback import FeedbackSnapshot
from kilin.conversation_memory.index import _SavedMessage, _eligible
from kilin.conversation_memory.remembered import (
    RememberedEntry, RememberedSnapshot,
)
from kilin.conversation_outline import saved_sentence
from kilin.repository import build_repository_manifest
from kilin.retrievals import build_lexical_index
from kilin.retrievals.code_graph import CodeGraph
from kilin.statements import STATEMENT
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

    def _open(
        self, type_id: str = "literature", *, documents: bool = True,
    ) -> rag.RAGSession:
        """Open a project of two documents, or of none, without models."""

        project = kilin.initialize_project(self.root / type_id, type_id)
        texts = {Path("timetable.md"): TIMETABLE,
                 Path("crew.md"): CREW} if documents else {}
        for path, text in texts.items():
            (project.source / path).write_text(text, encoding="utf-8")
        if texts and type_id == "literature":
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
                tuple(session.chunks), ((1.0, 0.0), (0.5, 0.5)),
            ) if texts else None,
            lexical=build_lexical_index(session.chunks) if texts else None,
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
        self.side: list[tuple] = []
        return session

    def _tell(
        self, session: rag.RAGSession, message: str,
        reply: str | BaseException = "NOTHING", judged: str = "1", **options,
    ) -> rag.ConversationTurn:
        """Send a message to a session; return its saved turn.

        ``reply`` is what a model says about the passages, or how its call
        ends, or the answer if the message is no statement.

        """

        def side(chat, system, prompt, **settings):
            """Reply to KíLín's own questions, and keep them."""
            self.side.append((chat, system, prompt, settings))
            if "What is this message?" in prompt:
                return judged
            if "This is new:" in prompt:
                if isinstance(reply, BaseException):
                    raise reply
                return reply
            return f'{{"intent": "{self.default}", "standalone": true}}'

        config = kilin.project_type(session.project.profile.type_id)
        self.default = config.default_intent
        self.side.clear()
        session.chat_session.reply.reset_mock()
        session.chat_session.reply.return_value = reply
        with patch.object(answering, "side_reply", side_effect=side), \
                patch.object(rag, "side_reply", side_effect=side):
            session.ask(message, **options)
        return session.turns[-1]

    def _asked(self) -> str:
        """Return what a model was asked about the passages, if it was."""

        asked = [prompt for _, _, prompt, _ in self.side
                 if "This is new:" in prompt]
        self.assertLessEqual(len(asked), 1)
        return asked[0] if asked else ""

    def test_note_takes_the_place_of_an_answer(self) -> None:
        session = self._open()
        said = "timetable.md says that it leaves at 7:40 [1]."
        turn = self._tell(session, TOLD, f"{said} Should it be changed?")
        # The message was judged, and the passages were read. The answering
        # model wrote nothing, and nobody was asked for a summary.
        self.assertEqual(len(self.side), 2)
        self.assertIn("What is this message?", self.side[0][2])
        session.chat_session.reply.assert_not_called()
        asked = self._asked()
        self.assertIn(f"[1] timetable.md\n{TIMETABLE}", asked)
        self.assertIn(f"This is new: \"{TOLD}\"", asked)
        self.assertNotIn("said before", asked)
        self.assertEqual(turn.answer, f"Noted: \u201c{TOLD}\u201d {said}")
        self.assertEqual([(item.citation, item.path.name)
                          for item in turn.evidence], [(1, "timetable.md")])
        parameters = turn.parameters
        self.assertEqual(
            [parameters[name] for name in (
                "intent", "intent_history_policy", "retrieval_mode",
                "standalone", "related_turn_ids", "history_turn_ids")],
            ["statement", "relevant", "search", True, [], []])
        self.assertEqual(parameters["source_resolution"]["status"],
                         "project")
        # The question stands next to it wherever it is shown.
        self.assertEqual(
            parameters["representation"]["summary"],
            "Noted. timetable.md says that it leaves at 7:40.")
        self.assertEqual(saved_sentence(turn),
                         parameters["representation"]["summary"])
        for name in ("answer_guidance", "invalid_citations", "completion"):
            self.assertNotIn(name, parameters)

    def test_note_writes_its_own_summary(self) -> None:
        """Ask no model for it, also if the note is long."""

        session = self._open()
        turn = self._tell(session, f"{TOLD} {'It is good news. ' * 12}",
                          "timetable.md has 7:40 [1].")
        self.assertGreater(len(turn.answer), 200)
        self.assertEqual(len(self.side), 2)
        self.assertEqual(turn.parameters["representation"]["summary"],
                         "Noted. timetable.md has 7:40.")
        self.assertNotIn("summary_model", turn.parameters["representation"])

    def test_quote_is_a_note_of_its_own(self) -> None:
        """Need nothing from a file, and no reply of a model."""

        session = self._open()
        for reply in ("NOTHING", "", "The plan has 7:40.", RuntimeError("no"),
                      IncompleteModelResponse("Cut off.", reason="length")):
            with self.subTest(reply=reply):
                turn = self._tell(session, TOLD, reply)
                self.assertEqual(turn.answer, f"Noted: \u201c{TOLD}\u201d")
                self.assertEqual(turn.evidence, ())
                self.assertNotIn("completion", turn.parameters)
        # Whoever stops it gets no note.
        with self.assertRaises(GenerationCancelled):
            self._tell(session, TOLD, GenerationCancelled("Stopped."))

    def test_nothing_to_read(self) -> None:
        """Ask no model if no passage was found, or without documents."""

        told = "All the papers are printed."
        for type_id, documents in (
            ("code", True), ("literature", False), ("reviewing", False),
        ):
            with self.subTest(type_id=type_id, documents=documents):
                session = self._open(type_id, documents=documents)
                with patch.object(
                    session, "_retrieve", return_value=(),
                ) if documents else nullcontext():
                    turn = self._tell(session, told)
                self.assertEqual(turn.answer, f"Noted: \u201c{told}\u201d")
                self.assertEqual(len(self.side), 1)

    def test_numbers_of_the_user_are_no_citations(self) -> None:
        session = self._open()
        said = "timetable.md says that the first ferry leaves at 7:40 [1]."
        turn = self._tell(
            session, "The first ferry in [2] is old, says [source 1].", said)
        self.assertEqual(turn.answer, (
            "Noted: \u201cThe first ferry in (2) is old, says [source 1]."
            f"\u201d {said}"))
        self.assertEqual([item.citation for item in turn.evidence], [1])
        self.assertNotIn("invalid_citations", turn.parameters)

    def test_worded_citation_becomes_a_number(self) -> None:
        session = self._open()
        turn = self._tell(session, TOLD, "The plan has 7:40 [source 1].")
        self.assertTrue(turn.answer.endswith(" The plan has 7:40 [1]."))

    def test_larger_model_is_asked(self) -> None:
        """Ask the model that has recognized the message."""

        session = self._open()
        router = Mock()
        for sizes, larger in ((("8B", "4B"), session.chat_session),
                              (("1.7B", "4B"), router)):
            with self.subTest(sizes=sizes), \
                    patch.object(session, "_router_chat",
                                 return_value=router):
                session.chat_session.model_id = f"Test-{sizes[0]}"
                session.router_model = f"Test-{sizes[1]}"
                self._tell(session, TOLD)
                self.assertEqual([chat for chat, *_ in self.side],
                                 [larger, larger])

    def test_short_call_in_the_language_of_the_user(self) -> None:
        session = self._open()
        told = "\u6e21\u8f6e\u4e03\u70b9\u5f00\u3002"
        self._tell(session, told)
        settings = self.side[-1][3]
        # Only with it, a model may write in Chinese.
        self.assertEqual(settings["language_context"], (told,))
        self.assertEqual(settings["max_new_tokens"], rag._NOTE_MAX_TOKENS)

    def test_note_is_shown_as_it_is_saved(self) -> None:
        session = self._open()
        shown: list[str] = []
        turn = self._tell(session, TOLD, "Yes. The plan has 7:40 [1]. And?",
                          token_callback=shown.append)
        self.assertEqual("".join(shown), turn.answer)

    def test_words_that_point_back(self) -> None:
        """Give the last question, and search with it, only if they do."""

        session = self._open()
        with patch.object(rag, "summarize_answer", return_value="At 7:40."):
            self._tell(session, "When does the first ferry leave?",
                       "It leaves at 7:40 [1]. Later ones are full.")
        before = ("This was said before: When does the first ferry leave?\n"
                  "The answer was: At 7:40.\n")
        for told, points in (("That is too late for us.", True),
                             ("We sleep in the old school.", False)):
            with self.subTest(told=told):
                del session.turns[1:]
                turn = self._tell(session, told)
                self.assertEqual(before in self._asked(), points)
                self.assertEqual(turn.parameters["history_turn_ids"],
                                 [1] if points else [])
                self.assertEqual(turn.parameters["related_turn_ids"], [1])
                self.assertEqual("retrieval_query" in turn.parameters, points)
        # A sentence can share its words with the question, too.
        said = "timetable.md says that the first ferry leaves at 7:40 [1]."
        for told, found in (("That is too late for us.", said),
                            ("We sleep in the old school.", "")):
            with self.subTest(told=told):
                del session.turns[1:]
                turn = self._tell(session, told, said)
                self.assertTrue(turn.answer.endswith(found or "\u201d"))

    def test_only_wishes_about_the_text_count(self) -> None:
        """Leave out what the user settled: a file says something else."""

        session = self._open()
        wish = "Always write times as 7.10."
        settled = "We decided to take the second ferry."
        entries = tuple(
            RememberedEntry(uuid4().hex, "user", number, text, True)
            for number, text in enumerate((wish, settled), 1))
        self._tell(session, TOLD)
        self.assertNotIn(wish, self.side[-1][1])
        self.assertEqual(session.regeneration().reason, "same_answer")
        with patch.object(rag.RememberedStore, "load",
                          return_value=RememberedSnapshot(entries=entries)):
            # A new wish can change the note.
            self.assertIsNone(session.regeneration().reason)
            turn = self._tell(session, TOLD)
            self.assertEqual(session.regeneration().reason, "same_answer")
        _, system, prompt, _ = self.side[-1]
        self.assertIn(wish, system)
        self.assertNotIn(settled, system + prompt)
        self.assertEqual(turn.parameters["remembered"]["given"], [wish])

    def test_few_passages_are_enough(self) -> None:
        """Do not read all documents, also if the message names them all."""

        session = self._open()
        for most, options in ((1, {}), (5, {"retrieval_count": 1})):
            with self.subTest(most=most, options=options), \
                    patch.object(rag, "_MAX_NOTE_PASSAGES", most):
                self._tell(session, "All documents are finished.", **options)
                asked = self._asked()
                self.assertEqual((TIMETABLE in asked) + (CREW in asked), 1)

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
                turn = self._tell(session, message)
                self.assertEqual(turn.answer,
                                 f"Noted: \u201c{message}\u201d")
                self.assertEqual(
                    turn.parameters["source_resolution"]["status"], status)
                self.assertIn(TIMETABLE, self._asked())

    def test_answer_goes_on_where_no_document_is_used(self) -> None:
        """Answer in creative brainstorming, instead of a mere note."""

        session = self._open("creative_brainstorming")
        turn = self._tell(session, TOLD, "Then let us sing at sunrise.")
        self.assertEqual(turn.answer, "Then let us sing at sunrise.")
        self.assertEqual(turn.parameters["intent"], self.default)
        self.assertFalse(any("What is this message?" in prompt
                             for _, _, prompt, _ in self.side))

    def test_everything_else_is_answered_as_before(self) -> None:
        session = self._open()
        with patch.object(rag, "summarize_answer", return_value=None):
            for judged in ("2", "3", "4", "", "maybe"):
                with self.subTest(judged=judged):
                    turn = self._tell(session, "The times of the ferries.",
                                      "7:40 [1].", judged)
                    self.assertEqual(turn.parameters["intent"],
                                     "question_answering")
                    self.assertEqual(turn.answer, "7:40 [1].")
                    self.assertEqual(self._asked(), "")

    def test_which_messages_can_be_statements(self) -> None:
        """Leave out what the caller or the wording has decided."""

        session = self._open()
        session.turns = [rag.ConversationTurn(
            "2026-01-01T00:00:00+00:00", "When does it leave?", "At 7:40 [1].",
            (), {})]
        for message, options, intent in (
            (TOLD, {}, STATEMENT),
            (TOLD, {"from_documents": True}, STATEMENT),
            (TOLD, {"reuse_evidence": True}, None),
            (TOLD, {"retrieval_query": "ferry"}, None),
            ("Make it shorter.", {}, None),
            ("From now on, use SI units. Write a report on the ferry.", {},
             None),
            ("Did we discuss the harbour office in detail.", {}, None),
        ):
            with self.subTest(message=message, options=options):
                route = Mock(side_effect=RuntimeError("routed"))
                with patch.object(session, "_route", route), \
                        self.assertRaisesRegex(RuntimeError, "routed"):
                    session.ask(message, **options)
                self.assertIs(route.call_args.kwargs["statement"], intent)

    def test_yes_is_no_statement(self) -> None:
        """A note asks nothing, so the router tells what it is about."""

        session = self._open()
        self._tell(session, TOLD, "timetable.md has 7:40 [1].")
        for message in ("Yes, please.", "Exactly.", "No."):
            with self.subTest(message=message), \
                    patch.object(rag, "summarize_answer", return_value=None):
                turn = self._tell(session, message, "Good.")
                self.assertEqual(turn.parameters["intent"], self.default)
                self.assertFalse(any("What is this message?" in prompt
                                     for _, _, prompt, _ in self.side))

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
        self.assertEqual(self.side, [])
        self.assertEqual(
            [turn.parameters[name] for name in (
                "intent", "standalone", "related_turn_ids")],
            [self.default, False, [1]])
        self.assertIn(TIMETABLE,
                      session.chat_session.reply.call_args.args[0])

    def test_later_question_looks_past_the_note(self) -> None:
        """Keep the document that was discussed before the note."""

        session = self._open()
        with patch.object(rag, "summarize_answer", return_value=None):
            self._tell(session, "What does timetable.md say?",
                       "The first ferry leaves at 7:40 [1].")
            note = self._tell(session, "We only look at the summer.")
        self.assertEqual(note.parameters["related_turn_ids"], [1])
        view = session._ordinary_source_view(ToolRequest(
            "What are its limits?", "What are its limits?",
            earlier=session._earlier_turns(
                answering.RouteDecision("question_answering", False, (2,))),
        ), kilin.project_type("literature").intents["question_answering"])
        self.assertEqual(view.operation.scope.paths, (Path("timetable.md"),))
        self.assertEqual(view.operation.scope.mode, "restricted")

    def test_later_question_sees_the_note(self) -> None:
        session = self._open()
        self._tell(session, TOLD, "timetable.md has 7:40 [1].")
        with patch.object(rag, "summarize_answer", return_value=None):
            self._tell(session, "When does the first ferry leave?", "At 7:10.")
        history = session.chat_session.restore_history.call_args_list
        given = [call.args[0] for call in history
                 if call.args[0][0]["role"] == "system"][-1]
        self.assertEqual([item["content"] for item in given[1:]], [
            TOLD, f"Noted: \u201c{TOLD}\u201d timetable.md has 7:40."])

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
                    for _, _, prompt, _ in self.side), asked)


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
