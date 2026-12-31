"""Remember what a message asks for, in the real answer state machine.

A chat is saved and read as in the app; only the models, the routing and the
document search are replaced, so that the tests can tell whether they were
used.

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
from unittest.mock import patch

from kilin import rag
from kilin.answering import RouteDecision
from kilin.conversation_format import conversation_state
from kilin.conversation_memory.remembered import (
    MOST_ENTRIES, RememberedEntry, RememberedStore,
)
from kilin.conversation_ownership import ConversationLockedError
from kilin.conversations import ConversationStore
from kilin.regeneration import RegenerationRefused
from kilin.trace_logging import NullTraceLogger
from tests.kilin._rag_support import (
    _answer_patches, _evidence, _intent, _session, _type_config,
)

_BOAT = "Please remember that the boat is in the harbour of Vadstena."
_METRES = "In this project, all depths are in metres."
_DEPTH = "At which depth is the water sample taken?"


class _Trace(NullTraceLogger):
    """Collect emitted events without files."""

    include_content = False

    def __init__(self):
        super().__init__()
        self.events = {}

    def emit(self, event_type, **values):
        self.events.setdefault(event_type, []).append(values.get("data"))

    def exception(self, event_type, error, **values):
        self.events.setdefault(event_type, []).append(error)


class RememberingFixture(unittest.TestCase):

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.chats = ConversationStore(self.root)
        self.chat = self.chats.create()
        self.session = session = _session(self.root)
        session.conversation_path = self.chats.state_path(self.chat)
        session._load_conversation()
        session.trace = _Trace()
        session.project.profile.seed = 42
        self.intent = _intent()
        self.model = session.chat_session.reply
        self.store = RememberedStore(self.root)
        self.evidence = ()

    def _call(self, method, *arguments, decision=None, **options):
        """Run one question, up to the saved conversation file."""
        with _answer_patches(self.session, self.intent, decision) as mocks:
            mocks.save.side_effect = lambda **values: (
                rag.RAGSession._save_conversation(self.session, **values))
            if self.evidence:
                mocks.retrieve.return_value = self.evidence
            self.mocks = mocks
            method(*arguments, **options)
        return self.session.turns[-1]

    def _ask(self, question, **options):
        return self._call(self.session.ask, question, **options)

    def _entries(self):
        """Return the words of all entries and whether they hold everywhere."""
        return [(entry.text, entry.project)
                for entry in self.store.load().entries]


class TestRemembering(RememberingFixture):

    def test_message_is_confirmed_without_a_model(self):
        calls, pieces = self.model.call_count, []
        turn = self._ask(_BOAT, token_callback=pieces.append)
        self.mocks.route.assert_not_called()
        self.mocks.retrieve.assert_not_called()
        self.assertEqual(self.model.call_count, calls)
        self.assertEqual(
            turn.answer, f"I'll remember this for this chat: \u201c{_BOAT}"
            "\u201d")
        self.assertEqual("".join(pieces), turn.answer)
        values = turn.parameters
        self.assertEqual(
            (values["intent"], values["retrieval_mode"], turn.evidence),
            ("remembering", "none", ()))
        self.assertEqual(values["remembered"], {"made": [
            {"text": _BOAT, "project": False}]})
        self.assertNotIn("summary_model", values["representation"])
        self.assertEqual(values["representation"]["summary"],
                         "KíLín remembers it for this chat.")
        self.assertEqual(self.store.load().entries, (
            RememberedEntry(turn.conversation_turn_uuid, "user", 1, _BOAT),))
        labels = [step.label for step in turn.timeline.steps]
        self.assertEqual(labels[:2], [
            "Remembering identified (remembering)",
            "Saving what to remember"])

    def test_message_that_does_not_say_what_is_not_confirmed(self):
        calls = self.model.call_count
        turn = self._ask("Remember that, please.")
        self.assertEqual(self.model.call_count, calls)
        self.assertIn("**Remember this**", turn.answer)
        self.assertEqual(turn.parameters["intent"], "remembering")
        self.assertNotIn("remembered", turn.parameters)
        self.assertEqual(self._entries(), [])
        # It names something together with the sentence before it.
        self._ask("The boat is in Motala. Remember that.")
        self.assertEqual(self._entries(), [
            ("The boat is in Motala. Remember that.", False)])

    def test_trace_tells_what_was_done(self):
        self._ask(_BOAT)
        events = self.session.trace.events
        self.assertEqual(events["turn.to_remember.recognized"], [{
            "entries": 1, "project": 0, "asks": False, "refused": False}])
        self.assertEqual(
            events["intent.classification.decided"][-1]["shortcut"],
            "to_remember")
        self.assertEqual(events["turn.to_remember.saved"], [{
            "entries": 1,
            "remembered_revision": self.store.load().revision}])

    def test_message_that_also_asks_is_answered(self):
        turn = self._ask(f"{_METRES} {_DEPTH}")
        self.mocks.route.assert_called_once()
        self.mocks.retrieve.assert_called_once()
        # As before, the model gets the whole message.
        self.assertIn(f"{_METRES} {_DEPTH}", self.model.call_args.args[0])
        self.assertEqual(turn.answer, "model answer")
        self.assertEqual(turn.parameters["intent"], self.intent.intent_id)
        # It holds for this answer already.
        self.assertEqual(turn.parameters["remembered"], {
            "made": [{"text": _METRES, "project": True}],
            "given": [_METRES]})
        self.assertIn(f"in these words:\n- {_METRES}\n",
                      self.model.call_args.args[0])
        self.assertEqual(self._entries(), [(_METRES, True)])

    def test_other_messages_are_answered_as_before(self):
        turn = self._ask("We use the 532 nm laser.")
        self.assertEqual(turn.answer, "model answer")
        self.assertNotIn("remembered", turn.parameters)
        self.assertNotIn("turn.to_remember.recognized",
                         self.session.trace.events)
        self.assertFalse(self.store.path.exists())

    def test_answer_from_the_documents_instead(self):
        first = self._ask(_BOAT)
        self.store.forget(first.conversation_turn_uuid, "user")
        turn = self._ask(_BOAT, from_documents=True)
        self.mocks.retrieve.assert_called_once()
        self.assertEqual(turn.answer, "model answer")
        self.assertNotIn("remembered", turn.parameters)
        self.assertEqual(self._entries(), [])
        # For the routing it is asked for the first time.
        options = self.mocks.route.call_args.kwargs
        self.assertEqual(
            (options["excluded_turn_ids"], options["turn_count"]), ({1}, 0))

    def test_model_reads_a_confirmation_until_it_is_removed(self):
        first = self._ask(_BOAT)
        after = RouteDecision(self.intent.intent_id, False, (1,),
                              refers_back=True)
        self._ask("Where is it?", decision=after)
        self.assertFalse(
            self.mocks.route.call_args.kwargs["excluded_turn_ids"])
        history = self.session.chat_session.restore_history.call_args.args[0]
        self.assertEqual([item["content"] for item in history[-2:]],
                         [_BOAT, first.answer])
        self.store.forget(first.conversation_turn_uuid, "user")
        turn = self._ask("Is it still there?", decision=after)
        self.assertEqual(
            self.mocks.route.call_args.kwargs["excluded_turn_ids"], {1})
        self.assertEqual(turn.parameters["related_turn_ids"], [])
        history = self.session.chat_session.restore_history.call_args.args[0]
        self.assertNotIn(_BOAT, [item["content"] for item in history])

    def test_regenerating(self):
        self._ask(_BOAT)
        for settings in (None, {"temperature": 0.9}):
            with self.subTest(settings=settings), self.assertRaises(
                    RegenerationRefused) as caught:
                self._call(self.session.regenerate,
                           generation_settings=settings)
            self.assertEqual(caught.exception.reason, "same_answer")
        # A replay repeats it all the same. The entry stays the only one.
        turn = self._call(self.session.regenerate, check=False)
        self.assertEqual(turn.answer, self.session.turns[0].answer)
        self.assertEqual(self._entries(), [(_BOAT, False)])
        self._ask("Where is it?")
        self.assertEqual(
            self.mocks.route.call_args.kwargs["excluded_turn_ids"], {1})

    def test_regenerated_answer_does_not_remember_it_again(self):
        self.session.chat_session.sampled_calls = 1
        first = self._ask(f"{_METRES} {_DEPTH}")
        turn = self._call(self.session.regenerate)
        self.assertEqual(turn.parameters["remembered"],
                         first.parameters["remembered"])
        self.assertEqual(
            [entry.turn_uuid for entry in self.store.load().entries],
            [first.conversation_turn_uuid])
        # What the user removed does not come back.
        self.store.forget(first.conversation_turn_uuid, "user")
        self._call(self.session.regenerate)
        self.assertEqual(self._entries(), [])

    def test_too_many_entries(self):
        with patch.object(rag, "MOST_ENTRIES", 1):
            self._ask(_METRES)
            turn = self._ask(_BOAT)
            self.assertEqual(
                turn.answer,
                f"This is not remembered: \u201c{_BOAT}\u201d\n\nKíLín can "
                f"remember {MOST_ENTRIES} things for one chat, those for the "
                "whole project included. Remove one of them first.")
            self.assertNotIn("remembered", turn.parameters)
            pieces = []
            both = self._ask(f"Always answer in German. {_DEPTH}",
                             token_callback=pieces.append)
            self.assertTrue(both.answer.startswith(
                "model answer\n\nThis is not remembered: \u201cAlways"))
            self.assertIn("This is not remembered", "".join(pieces))
        self.assertEqual(self._entries(), [(_METRES, True)])

    def test_answer_stays_if_the_entry_cannot_be_saved(self):
        for error in (OSError("full"), ConversationLockedError("busy"),
                      KeyError("conversation_id")):
            with self.subTest(error=error), patch.object(
                    RememberedStore, "remember", side_effect=error):
                turn = self._ask(_BOAT)
                self.assertIs(self.session.turns[-1], turn)
                self.assertIs(self.session.trace.events[
                    "turn.to_remember.failed"][-1], error)
        self.assertEqual(self._entries(), [])

    def test_invalid_file_stops_before_the_answer(self):
        self.store.path.parent.mkdir()
        self.store.path.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "are invalid"):
            self._ask(_BOAT)
        self.assertEqual(self.session.turns, [])

    def test_shortcut_or_cue_of_an_intent_wins(self):
        pattern = re.compile("remember that", re.I)
        intent = replace(self.intent, cues=(pattern,))
        config = _type_config(intent)
        with patch.object(rag, "project_type", return_value=config):
            self.assertIsNone(self.session._confirm(
                _BOAT, config, "turn-1", there=0, again=False))
        self.assertNotIn("turn.to_remember.recognized",
                         self.session.trace.events)

    def test_later_answer_gets_what_holds(self):
        self._ask(_BOAT)
        self._ask(_METRES)
        turn = self._ask(_DEPTH)
        self.assertEqual(turn.parameters["remembered"],
                         {"given": [_BOAT, _METRES]})
        prompt = self.model.call_args.args[0]
        self.assertEqual(prompt.count(f"- {_BOAT}\n- {_METRES}\n"), 1)
        self.store.forget(self.session.turns[0].conversation_turn_uuid,
                          "user")
        self.store.forget(self.session.turns[1].conversation_turn_uuid,
                          "user")
        turn = self._ask(_DEPTH)
        self.assertNotIn("remembered", turn.parameters)
        self.assertNotIn("asked you to remember",
                         self.model.call_args.args[0])

    def test_questions_about_what_is_remembered(self):
        self._ask(_BOAT)
        self._ask(_METRES)
        calls = self.model.call_count
        for question, entries in (
            ("What have we decided?", [_BOAT, _METRES]),
            ("What did I ask you to remember?", [_BOAT, _METRES]),
            ("What do you remember about the boat?", [_BOAT]),
        ):
            with self.subTest(question=question):
                turn = self._ask(question)
                self.assertEqual(turn.parameters["intent"], "about_the_chat")
                self.assertEqual(
                    [line[2:].removesuffix(" *(whole project)*")
                     for line in turn.answer.splitlines()
                     if line.startswith("- ")], entries)
                self.assertEqual(
                    [(item["number"], item["remembered"])
                     for item in turn.parameters["chat_references"]],
                    [(number, True)
                     for number in range(1, len(entries) + 1)])
                self.assertNotIn("remembered", turn.parameters)
        self.assertEqual(self.model.call_count, calls)
        # Without an entry, the model answers from the chat, as before.
        self.store.forget(self.session.turns[0].conversation_turn_uuid,
                          "user")
        self.store.forget(self.session.turns[1].conversation_turn_uuid,
                          "user")
        self.assertNotIn("about_chat", self._ask(
            "What have we decided?").parameters)

    def test_changed_list_is_a_reason_to_regenerate(self):
        states = []

        def changes():
            """Compare the last answer with one that would be made now."""
            self._call(lambda: states.append(self.session.regeneration()))
            return [(item.setting, item.before, item.after)
                    for item in states[-1].changes]

        self._ask(_METRES)
        self._ask(_DEPTH)
        self.assertEqual(changes(), [])
        self.assertEqual(states[-1].reason, "same_answer")
        self.store.forget(self.session.turns[0].conversation_turn_uuid,
                          "user")
        self.assertEqual(changes(), [("remembered", [_METRES], [])])
        self.assertIsNone(states[-1].reason)
        # A confirmation stays what it is.
        turn = self._ask(_BOAT)
        self.store.forget(turn.conversation_turn_uuid, "user")
        self.assertEqual(changes(), [])

    def test_words_of_the_user_get_no_citation(self):
        evidence = (_evidence(1, path="plan.md", text=(
            "The water sample is taken at a depth of 50 cm. The boat is in "
            "the harbour of Motala and carries four people.")),)
        self._ask(_BOAT)
        for reply, answer, uncited in (
            ("The boat is in the harbour of Vadstena, as you told me [1]. "
             "The plan names Motala [1].",
             "The boat is in the harbour of Vadstena, as you told me. "
             "The plan names Motala [1].", 1),
            # Nothing is added behind them either.
            ("The boat is in the harbour of Vadstena.",
             "The boat is in the harbour of Vadstena.", None),
            ("The boat carries four people in the harbour [1].",
             "The boat carries four people in the harbour [1].", None),
        ):
            with self.subTest(reply=reply):
                self.model.return_value = reply
                self.evidence = evidence
                turn = self._ask("Where is the boat?")
                self.assertEqual(turn.answer, answer)
                uses = turn.parameters["remembered"]
                self.assertEqual(uses.get("uncited"), uncited)
                self.assertEqual(uses["shown"], [_BOAT])

    def test_words_of_the_user_stand_below_an_answer_that_was_stopped(self):
        """Its text before the repetition is an answer like any other."""

        self._ask(_BOAT)
        for reply, shown in (
            ("The boat is in the harbour of Vadstena. " * 9, [_BOAT]),
            # A notice instead of an answer is about nothing.
            ("harbour " * 90, None),
        ):
            with self.subTest(shown=shown):
                self.model.return_value = reply
                self.session.chat_session.last_finish_reason = "repetition"
                turn = self._ask("Where is the boat?")
                self.assertEqual(
                    turn.parameters.get("remembered", {}).get("shown"), shown)

    def test_removed_citation_is_not_replaced(self):
        self.evidence = (
            _evidence(1, path="plan.md", text=(
                "A program sorts the calls, and a person listens to every "
                "tenth file.")),
            _evidence(2, path="notes.md", text="It rained in the night."))
        self._ask("We decided that Omar listens to every fifth file.")
        self.model.return_value = "A person listens to every fifth file [2]."
        turn = self._ask("Which files does a person listen to?")
        self.assertEqual(turn.answer, "A person listens to every fifth file.")
        self.assertNotIn("added_citations", turn.parameters)
        self.assertEqual(turn.parameters["remembered"]["uncited"], 1)

    def test_user_in_brackets_is_removed(self):
        self.evidence = (_evidence(1, path="plan.md", text=(
            "The water sample is taken at a depth of 50 cm.")),)
        reply = "The sample is taken at 0.5 metres [user instruction]."
        self.model.return_value = reply
        # Without anything to remember, the answer stays as it is.
        self.assertEqual(self._ask(_DEPTH).answer, reply)
        # A wish about the answers is enough.
        self._ask(_METRES)
        self.model.return_value = reply
        turn = self._ask(_DEPTH)
        self.assertEqual(turn.answer, "The sample is taken at 0.5 metres.")
        self.assertEqual(turn.parameters["remembered"]["uncited"], 1)
        self.assertNotIn("added_citations", turn.parameters)

    def test_saved_chat_and_branch(self):
        """The turns are read back as another session does."""

        self._ask(_BOAT)
        self._ask(_METRES)
        self._ask("Always answer in German.")
        self.chats.select(self.chat.conversation_id)
        branch = self.chats.create(
            branch_from=self.chat.conversation_id, turn_count=1)
        state = conversation_state(json.loads(self.chats.state_path(
            branch).read_text(encoding="utf-8")))
        entries = self.store.load().for_chat(
            {turn["conversation_turn_uuid"] for turn in state["turns"]})
        self.assertEqual([entry.text for entry in entries], [_BOAT, _METRES])


if __name__ == "__main__":
    unittest.main()
