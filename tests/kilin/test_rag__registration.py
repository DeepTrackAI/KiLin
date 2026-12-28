"""Register the chats of sessions that are opened from Python.

The app registers a chat when it creates the file. A session from Python does
it with its first answer, so that the project knows the chat: for its list and
its overview, for likes, and for what KíLín is asked to remember. The files are
real; the models, the routing and the document search are replaced.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin import conversations, rag
from kilin._model_completion import GenerationCancelled
from kilin._seeds import turn_seed
from kilin.conversation_format import conversation_state
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.models import MessageFeedback
from kilin.conversation_memory.remembered import RememberedStore
from kilin.conversation_ownership import ConversationFileLock
from kilin.conversations import ConversationStore
from kilin.project import initialize_project
from kilin.trace_logging import NullTraceLogger, TraceConfig, TraceLogger
from tests.kilin._conversation_support import save_turns
from tests.kilin._rag_support import (
    _answer_patches, _intent, _Session, _session, _turn,
)

_LENGTHS = "From now on, give all lengths in micrometres."


class RegistrationFixture(unittest.TestCase):
    """A project, and a session of it that has no chat yet."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = initialize_project(
            Path(temporary.name).resolve() / "project", "literature").root
        self.store = ConversationStore(self.root)
        self.session = self._new_session()

    def _new_session(
        self, path: str | Path | None = None, *, traced: bool = False,
    ) -> rag.RAGSession:
        """Open a chat as the constructor does, without its models."""
        session = _session(self.root)
        session.project.profile.seed = 42
        path = session._resolve_conversation_path(path)
        session.conversation_path = path
        if traced:
            session.trace = trace = TraceLogger(
                TraceConfig(enabled=True, output_path=path),
                default_directory=path.parent)
            self.addCleanup(trace.close)
        else:
            session._conversation_ownership = lock = ConversationFileLock(path)
            lock.acquire()
            self.addCleanup(lambda: session._conversation_ownership.release())
        _, session.turns, session._checkpoint_id = (
            session._load_conversation())
        return session

    def _ask(
        self, question: str = "Question", session: rag.RAGSession = None,
    ) -> rag.ConversationTurn:
        """Answer a question for real, up to the saved file."""
        session = session or self.session
        with _answer_patches(session, _intent()) as mocks:
            mocks.save.side_effect = lambda **values: (
                rag.RAGSession._save_conversation(session, **values))
            session.ask(question)
        return session.turns[-1]

    def _saved(self, session: rag.RAGSession = None) -> dict[str, object]:
        """Return the state that the file of the chat has."""
        path = (session or self.session).conversation_path
        return conversation_state(json.loads(path.read_text("utf-8")))

    def _chats(self) -> list[tuple[str, int, int]]:
        """Return name, number and turns of the chats that are known."""
        return sorted((info.name, info.number, len(turns))
                      for info, turns in self.store.saved_turns())


class TestFirstAnswer(RegistrationFixture):

    def test_first_answer_registers_the_chat(self) -> None:
        self.assertIsNone(self.session.conversation_id)
        first = self._ask()
        chat = self.store.ensure()
        self.assertEqual(self.store.state_path(chat),
                         self.session.conversation_path)
        self.assertEqual(self.session.conversation_id, chat.conversation_id)
        self.assertEqual((chat.name, chat.number), ("Conversation 1", 1))
        self.assertIsNone(chat.parent_conversation_id)
        # The seed was calculated with the number that is saved.
        self.assertEqual(first.parameters["seed"],
                         turn_seed(42, chat=1, turn=1))
        second = self._ask()
        self.assertEqual(second.parameters["seed"],
                         turn_seed(42, chat=1, turn=2))
        later = self.store.ensure()
        self.assertEqual(
            (later.conversation_id, later.number, later.created_at_utc),
            (chat.conversation_id, 1, chat.created_at_utc))
        self.assertEqual(self._chats(), [("Conversation 1", 1, 2)])

    def test_chats_get_the_next_number(self) -> None:
        """Two chats must not get the same seeds."""

        self.store.create()
        self.store.archive(self.store.create().conversation_id)
        seeds = []
        for _ in range(2):
            session = self._new_session()
            seeds.append(self._ask(session=session).parameters["seed"])
        self.assertEqual(seeds, [turn_seed(42, chat=number, turn=1)
                                 for number in (3, 4)])
        self.assertEqual(self._chats(), [
            ("Conversation 1", 1, 0), ("Conversation 2", 3, 1),
            ("Conversation 3", 4, 1)])

    def test_nothing_is_registered_without_an_answer(self) -> None:
        for error in (GenerationCancelled("Stopped"), RuntimeError("Broken")):
            with self.subTest(error=error):
                self.session.chat_session.reply.side_effect = error
                with self.assertRaises(type(error)):
                    self._ask()
                self.assertIsNone(self.session.conversation_id)
                self.assertFalse(self.session.conversation_path.exists())
        self.assertEqual(self._chats(), [])
        # Another session takes the number that was free until now.
        self.store.create()
        self.session.chat_session.reply.side_effect = None
        self.assertEqual(self._ask().parameters["seed"],
                         turn_seed(42, chat=2, turn=1))

    def test_nothing_is_registered_if_the_turn_cannot_be_saved(self) -> None:
        with patch.object(rag, "_write_json", side_effect=OSError("full")):
            with self.assertRaisesRegex(OSError, "full"):
                self._ask()
        self.assertIsNone(self.session.conversation_id)
        self._ask()
        self.assertEqual(self._chats(), [("Conversation 1", 1, 1)])

    def test_other_files_cannot_be_read(self) -> None:
        """Nobody loses an answer because another chat is damaged."""

        self.store.create()
        (self.store.root / "conversation_bad.json").write_text("{", "utf-8")
        (self.store.root / "conversation_folder.json").mkdir()
        self._ask()
        self.assertEqual(self._chats(), [
            ("Conversation 1", 1, 0), ("Conversation 2", 2, 1)])

    def test_path_of_the_caller(self) -> None:
        session = self._new_session("logs/traces/conversation_mine.json")
        self._ask(session=session)
        chat = self.store.ensure()
        self.assertEqual(self.store.state_path(chat).name,
                         "conversation_mine.json")
        self.assertEqual(session.conversation_id, chat.conversation_id)

    def test_trace_and_registration_share_the_file(self) -> None:
        session = self._new_session(traced=True)
        self._ask(session=session)
        self.assertEqual(self.store.ensure().conversation_id,
                         session.conversation_id)
        self._ask(session=session)
        session.trace.close()
        text = session.conversation_path.read_text(encoding="utf-8")
        self.assertIn("turn.seed.resolved", text)
        self.assertEqual(self._chats(), [("Conversation 1", 1, 2)])

    def test_chats_are_ordered_by_their_last_answers(self) -> None:
        """Also those that the store has made, and with their new names."""

        times = [f"2026-12-27T10:00:0{second}.000Z" for second in range(6)]
        with patch.object(conversations, "_utc_timestamp",
                          side_effect=times[:2]):
            old, new = self.store.create(), self.store.create()
        self.store.rename(old.conversation_id, "Lasers")
        session = self._new_session(self.store.state_path(old))
        with patch.object(rag, "_utc_timestamp", side_effect=times[2:]):
            self._ask(session=session)
            self.assertEqual(self.store.ensure(), replace(
                old, name="Lasers", updated_at_utc=times[2]))
            self._ask(session=session)
        self.assertEqual(self.store.ensure().updated_at_utc, times[3])
        self.assertEqual(self.store.select(new.conversation_id), new)

    def test_first_answer_counts_and_not_its_question(self) -> None:
        asked, answered = (
            f"2026-12-27T10:00:0{second}.000Z" for second in range(2))
        with patch.object(
            conversations, "_utc_timestamp", return_value=asked,
        ), patch.object(rag, "_utc_timestamp", return_value=answered):
            self._ask()
        chat = self.store.ensure()
        self.assertEqual((chat.created_at_utc, chat.updated_at_utc),
                         (asked, answered))


class TestWhatTheProjectKnows(RegistrationFixture):

    def test_likes_overview_and_what_is_remembered(self) -> None:
        turn = self._ask("How long should the exposure be?")
        self._ask(_LENGTHS)
        remembered = RememberedStore(self.root).load()
        self.assertEqual([entry.text for entry in remembered.entries],
                         [_LENGTHS])
        liked = FeedbackStore(self.root).update(
            self.session.conversation_id, turn.conversation_turn_uuid,
            "assistant", saved=None, reaction="liked")
        self.assertEqual(
            liked.get(turn.conversation_turn_uuid, "assistant"),
            MessageFeedback(reaction="liked"))
        overview = kilin.outline_project(self.root)
        self.assertEqual(
            [(chat.name, chat.conversation_id, chat.outline.questions)
             for chat in overview.chats],
            [("Conversation 1", self.session.conversation_id, 1)])

    def test_first_message_is_remembered(self) -> None:
        turn = self._ask(_LENGTHS)
        self.assertIn("I'll remember this for this chat", turn.answer)
        self.assertEqual(
            [entry.turn_uuid
             for entry in RememberedStore(self.root).load().entries],
            [turn.conversation_turn_uuid])

    def test_answer_quotes_the_chat_itself(self) -> None:
        self._ask("Which laser do we use?")
        answer = self._ask("What have we discussed in this project?")
        self.assertIn("Which laser do we use?", answer.answer)
        self.assertEqual(
            [item["conversation_id"]
             for item in answer.parameters["chat_references"]],
            [self.session.conversation_id])

    def test_logs_folder_is_a_link(self) -> None:
        """The session has the path behind the link."""

        self.session._conversation_ownership.release()
        logs, behind = self.root / "logs", self.root / "behind"
        logs.rename(behind)
        try:
            logs.symlink_to(behind, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links are not available: {error}")
        session = self._new_session()
        self.assertEqual(session.conversation_path.parent,
                         behind / "traces")
        self._ask(_LENGTHS, session)
        self.assertEqual(self._chats(), [("Conversation 1", 1, 1)])
        self.assertEqual(
            len(RememberedStore(self.root).load().entries), 1)

    def test_file_that_the_project_does_not_find(self) -> None:
        """It looks only in ``logs/traces``, so nothing can be remembered."""

        for path in ("logs/conversation_mine.json",
                     "logs/traces/mine/conversation_mine.json"):
            with self.subTest(path=path):
                session = self._new_session(path)
                turn = self._ask(_LENGTHS, session)
                self.assertEqual(turn.answer, "model answer")
                self.assertNotIn("remembered", turn.parameters)
                self.assertEqual(turn.parameters["seed"],
                                 turn_seed(42, chat=0, turn=1))
                self.assertIsNone(session.conversation_id)
                self.assertEqual(sorted(self._saved(session)), [
                    "checkpoint", "checkpoint_id", "system_prompt", "turns"])
        self.assertEqual(RememberedStore(self.root).load().entries, ())
        self.assertEqual(self._chats(), [])


class TestGoingOn(RegistrationFixture):

    def test_chat_that_was_never_registered(self) -> None:
        """Files of earlier versions, and of a session that was stopped."""

        path = "logs/traces/conversation_old.json"
        session = self._new_session(path)
        session._save_conversation(pending_turn=_turn("Earlier"))
        session._conversation_ownership.release()
        self.assertEqual(self._chats(), [])
        self.store.create()
        session = self._new_session(path)
        self.assertIsNone(session.conversation_id)
        self.assertEqual(self._ask(session=session).parameters["seed"],
                         turn_seed(42, chat=2, turn=2))
        self.assertEqual([turn["question"]
                          for turn in self._saved(session)["turns"]],
                         ["Earlier", "Question"])
        self.assertEqual(self._chats(), [
            ("Conversation 1", 1, 0), ("Conversation 2", 2, 2)])

    def test_registered_chat_keeps_its_registration(self) -> None:
        chat = self.store.create()
        save_turns(self.store, chat, [_turn("Earlier")])
        session = self._new_session(self.store.state_path(chat))
        self.assertEqual(session.conversation_id, chat.conversation_id)
        with patch.object(ConversationStore, "_new_item") as new:
            self._ask(session=session)
        new.assert_not_called()
        self.assertEqual(self._chats(), [("Conversation 1", 1, 2)])

    def test_reset_starts_another_chat(self) -> None:
        self._ask()
        first = self.session.conversation_id
        archived = self.session.reset()
        self.assertIsNone(self.session.conversation_id)
        self.assertIsNone(self.session._chat_number)
        self._ask(_LENGTHS)
        self.store.ensure()
        self.assertEqual(self.store.state_path(first), archived)
        self.assertEqual(
            self.store.state_path(self.session.conversation_id),
            self.session.conversation_path)
        self.assertEqual(self._chats(), [
            ("Conversation 1", 1, 1), ("Conversation 2", 2, 1)])
        self.assertEqual(
            len(RememberedStore(self.root).load().entries), 1)

    def test_switching_to_a_chat_takes_its_identity(self) -> None:
        self._ask()
        known = self.store.create()
        self.session.switch_conversation(
            self.store.state_path(known), trace=NullTraceLogger())
        self.assertEqual(self.session.conversation_id,
                         known.conversation_id)
        self.session.switch_conversation(
            "logs/traces/conversation_new.json", trace=NullTraceLogger())
        self.assertIsNone(self.session.conversation_id)
        self._ask()
        self.assertEqual(self._chats(), [
            ("Conversation 1", 1, 1), ("Conversation 2", 2, 0),
            ("Conversation 3", 3, 1)])

    def test_file_that_is_gone_is_written_again(self) -> None:
        """A trace still has the registration and writes it at once."""

        for traced in (True, False):
            with self.subTest(traced=traced):
                session = self._new_session(traced=traced)
                self._ask(session=session)
                first = session.conversation_id
                session.conversation_path.unlink()
                self._ask(session=session)
                self.assertEqual(session.conversation_id == first, traced)
                self.store.ensure()
                self.assertEqual(
                    self.store.state_path(session.conversation_id),
                    session.conversation_path)


class TestDocumentedExample(RegistrationFixture):
    """``kilin.RAGSession(project)``, as the first example of the docs."""

    @contextmanager
    def _open(self):
        """Open a session with its real trace, but without its models."""
        ready = _session(self.root)
        with patch.object(
            rag, "create_llm",
        ), patch.object(
            rag, "ChatSession", return_value=ready.chat_session,
        ), patch.object(
            rag, "EmbeddingSession", return_value=ready.embedding_session,
        ), patch.object(
            rag, "choose_backend", return_value="mlx",
        ), patch.object(
            rag.RAGSession, "_prepare_retrieval",
            return_value=([], ready.indexes, "empty", {}),
        ):
            session = _Session(self.root)
            try:
                yield session
            finally:
                session.close()

    def test_two_sessions_one_after_the_other(self) -> None:
        for number in (1, 2):
            with self._open() as session:
                self.assertIn("I'll remember this", session.ask(_LENGTHS))
                self.assertIsNotNone(session.conversation_id)
                self.assertEqual(session._chat_number, number)
        self.assertEqual(self._chats(), [
            ("Conversation 1", 1, 1), ("Conversation 2", 2, 1)])
        self.assertEqual(
            [entry.text
             for entry in RememberedStore(self.root).load().entries],
            [_LENGTHS, _LENGTHS])

    def test_session_without_a_question_registers_nothing(self) -> None:
        with self._open():
            pass
        self.assertEqual(self._chats(), [])


if __name__ == "__main__":
    unittest.main()
