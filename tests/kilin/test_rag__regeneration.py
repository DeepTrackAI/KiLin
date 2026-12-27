"""Verify that regenerating replaces the last answer and nothing else.

The tests use the real answer state machine, saved conversations and feedback
with model-free sessions. They check what a later question still sees, which
seed the new turn gets, what is refused, and what is kept when the new answer
is stopped.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin import rag
from kilin._model_completion import GenerationCancelled
from kilin._seeds import turn_seed
from kilin.answering import RouteDecision
from kilin.conversation_format import conversation_state
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.models import MessageFeedback
from kilin.conversation_ownership import ConversationLockedError
from kilin.conversations import ConversationStore
from kilin.project_type import RETRIEVAL_MODE_NONE, project_type
from kilin.regeneration import REPLACES_FIELD, RegenerationRefused
from kilin.tools import ToolResult, ToolUse
from kilin.trace_logging import NullTraceLogger
from tests.kilin._rag_support import (
    _answer_patches, _intent, _session, _type_config,
)


class _Trace(NullTraceLogger):
    """Collect emitted events without files."""

    def __init__(self):
        super().__init__()
        self.events = []

    def emit(self, event_type, **values):
        self.events.append((event_type, values.get("data")))

    def exception(self, event_type, error, **values):
        self.events.append((event_type, {**values["data"],
                                         "error": str(error)}))


class RegenerationFixture(unittest.TestCase):
    """Provide a saved chat whose answers come from a fake model."""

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
        session._chat_number = self.chat.number
        session._checkpoint_id = None
        session.chat_session.sampled_calls = 1
        self.model = session.chat_session.reply

    def _call(self, method, *arguments, answer="answer", intent=None,
              decision=None, **options):
        """Run one question for real, up to the saved conversation file."""
        session = self.session
        self.model.return_value = answer
        intent = intent or _intent(RETRIEVAL_MODE_NONE)
        with _answer_patches(session, intent, decision) as mocks:
            mocks.save.side_effect = lambda **values: (
                rag.RAGSession._save_conversation(session, **values))
            self.mocks = mocks
            method(*arguments, **options)
        return session.turns[-1]

    def _ask(self, question="Question", **options):
        return self._call(self.session.ask, question, **options)

    def _regenerate(self, *arguments, **options):
        return self._call(self.session.regenerate, *arguments, **options)

    def _saved(self):
        """Return the turns as the conversation file has them."""
        return conversation_state(json.loads(
            self.session.conversation_path.read_text(encoding="utf-8")
        ))["turns"]

    def _history(self):
        """Return what the model got as the conversation so far."""
        messages = self.session.chat_session.restore_history.call_args.args[0]
        return [message["content"] for message in messages[1:]]

    def _events(self, kind):
        return [data for name, data in self.session.trace.events
                if name == kind]


class TestRegenerate(RegenerationFixture):

    def test_new_turn_names_the_one_it_replaces(self):
        first = self._ask(answer="first")
        before = self._saved()
        second = self._regenerate(answer="second")
        turns = self._saved()
        self.assertEqual(turns[:1], before)
        self.assertEqual([turn["answer"] for turn in turns],
                         ["first", "second"])
        self.assertEqual(turns[1]["question"], "Question")
        self.assertEqual(turns[1]["parameters"][REPLACES_FIELD],
                         first.conversation_turn_uuid)
        self.assertNotIn(REPLACES_FIELD, turns[0]["parameters"])
        self.assertIs(self.session.turns[-1], second)

    def test_the_same_prompt_with_another_seed(self):
        """Only chance and the changed settings may make the difference."""

        self._ask("Earlier")
        first = self._ask()
        prompt, history = self.model.call_args, self._history()
        second = self._regenerate()
        self.assertEqual(self.model.call_args.args, prompt.args)
        self.assertEqual(self._history(), history)
        self.assertEqual(
            [first.parameters["seed"], second.parameters["seed"]],
            [turn_seed(42, chat=1, turn=2), turn_seed(42, chat=1, turn=3)])

    def test_question_that_was_asked_twice_in_a_row(self):
        """The user is asked again what the repetition means."""

        for _ in range(2):
            self._ask("Where?")
        for _ in range(2):
            self._regenerate()
            self.assertEqual(
                self.mocks.route.call_args.kwargs["turn_count"], 1)
        session = self.session
        config = project_type("literature")
        session.turns[0].parameters["intent"] = config.default_intent
        # Three of the four turns are answers to the repeated question.
        for turn_count, asked in ((1, True), (None, False)):
            choose = Mock(return_value=0)
            with self.subTest(turn_count=turn_count), patch.object(
                session, "_router_chat"
            ), patch("kilin.answering.side_reply", return_value="{}"):
                decision = session._route(
                    "Where?", config, True, "turn", Mock(), choose=choose,
                    excluded_turn_ids=frozenset({2, 3, 4}),
                    turn_count=turn_count,
                )
                self.assertEqual(choose.called, asked)
                self.assertEqual(decision.repeated_turn,
                                 1 if asked else None)

    def test_seed_of_the_model_does_not_repeat_the_answer(self):
        self.session.chat_session.saved_seed.return_value = 7
        self.assertEqual(self._ask().parameters["seed"], 7)
        self.assertEqual(self._regenerate().parameters["seed"],
                         turn_seed(42, chat=1, turn=2))
        self.assertEqual(self._regenerate(seed=99).parameters["seed"], 99)
        self.assertEqual(
            [data["source"] for data in self._events("turn.seed.resolved")],
            ["model", "calculated", "set"])
        # An ordinary question starts from the model's seed again.
        self.assertEqual(self._ask("Next").parameters["seed"], 7)

    def test_project_without_seed(self):
        self.session.project.profile.seed = None
        with patch("kilin.rag.new_seed", side_effect=[11, 12]):
            self._ask()
            self.assertEqual(self._regenerate().parameters["seed"], 12)

    def test_later_questions_use_only_the_new_answer(self):
        self._ask("Before", answer="kept")
        for answer in ("first", "second", "third"):
            method = self._ask if answer == "first" else self._regenerate
            method(answer=answer)
        self._ask("After", intent=_intent(RETRIEVAL_MODE_NONE))
        self.assertEqual(self._history(),
                         ["Before", "kept", "Question", "third"])
        self.assertEqual(
            self.mocks.route.call_args.kwargs["excluded_turn_ids"], {2, 3})
        # Also after the chat was closed and opened again.
        messages, turns, _ = self.session._load_conversation()
        self.assertEqual([message["content"] for message in messages[1:]], [
            "Before", "kept", "Question", "third", "After", "answer"])
        self.assertEqual(len(turns), 5)

    def test_replaced_evidence_is_not_reused(self):
        decision = RouteDecision("test_intent", False,
                                 related_turn_ids=(1, 2))
        self._ask(intent=_intent("search"))
        self._regenerate(intent=_intent("search"))
        turn = self._ask("Reuse", intent=_intent("reuse"), decision=decision)
        self.assertEqual(turn.parameters["related_turn_ids"], [2])
        self.assertEqual(turn.parameters["evidence_from_turns"], [2])

    def test_memory_does_not_find_the_answer_that_is_replaced(self):
        """It is still saved as an answer in use at this moment."""

        intent = replace(_intent(RETRIEVAL_MODE_NONE), memory_read=True)
        config = _type_config(intent)
        config.conversation_memory = replace(
            config.conversation_memory, enabled=True)
        self._ask("Shown in the prompt")
        first = self._ask("Did we discuss foldons?")
        index = SimpleNamespace(embedded_count=0)
        for topic, excluded in (
            (None, {turn.conversation_turn_uuid
                    for turn in self.session.turns}),
            # A question about the chats searches them completely.
            ("foldons", {first.conversation_turn_uuid}),
        ):
            with self.subTest(topic=topic), patch.object(
                self.session, "_behavior_config", return_value=config
            ), patch.object(
                self.session, "sync_conversation_memory", return_value=index
            ), patch.object(rag, "recall_topic", return_value=topic), (
                patch.object(rag, "search_memory", return_value=())
            ) as search:
                self._call(self.session.ask, first.question, intent=intent,
                           replaces=first.conversation_turn_uuid)
                self.assertEqual(
                    search.call_args.kwargs["excluded_uuids"], excluded)
                self.session.turns.pop()

    def test_project_that_keeps_disliked_answers_drops_replaced_ones(self):
        config = replace(self.session._behavior_config(),
                         exclude_disliked_answers=False)
        self._ask()
        self._regenerate()
        self.assertEqual(self.session._excluded_history_turns(
            self.session.turns, config=config), {1})

    def test_stopped_or_failed_answer_leaves_the_earlier_one_in_use(self):
        self._ask(answer="first")
        before = self._saved()
        for error in (GenerationCancelled("Stopped"), RuntimeError("Broken")):
            with self.subTest(error=error):
                self.model.side_effect = error
                with self.assertRaises(type(error)):
                    self._regenerate()
                self.model.side_effect = None
                self.assertEqual(self._saved(), before)
        self._ask("Next")
        self.assertEqual(self._history(), ["Question", "first"])

    def test_a_branch_can_go_on_with_the_earlier_answer(self):
        self._ask(answer="first")
        self._regenerate(answer="second")
        branch = self.store.create(
            branch_from=self.chat.conversation_id, turn_count=1)
        path = self.store.state_path(branch)
        messages, turns, _ = self.session._load_conversation(path=path)
        self.assertEqual([message["content"] for message in messages[1:]],
                         ["Question", "first"])
        self.assertEqual(len(turns), 1)


class TestRefusal(RegenerationFixture):

    def _refused(self, reason, *arguments, **options):
        turns = list(self.session.turns)
        calls = self.model.call_count
        with self.assertRaises(RegenerationRefused) as caught:
            self._regenerate(*arguments, **options)
        self.assertEqual(caught.exception.reason, reason)
        self.assertEqual(self.session.turns, turns)
        self.assertEqual(self.model.call_count, calls)
        self.assertEqual(self._events("turn.regeneration.refused")[-1][
            "reason"], reason)

    def test_empty_chat(self):
        self._refused("no_answer")
        self._refused("no_answer", "0" * 32)

    def test_only_the_last_answer(self):
        first = self._ask()
        last = self._ask("Another")
        self._refused("not_last", first.conversation_turn_uuid)
        self._refused("not_last", "0" * 32)
        self._regenerate(last.conversation_turn_uuid)
        # The replaced one is no longer the last answer.
        self._refused("not_last", last.conversation_turn_uuid)

    def test_answer_that_cannot_differ(self):
        self.session.chat_session.sampled_calls = 0
        self._ask()
        self._refused("same_answer")
        self._refused("same_answer", seed=5)
        self._regenerate(generation_settings={"temperature": 0.9})
        self._refused("same_answer")

    def test_replay_repeats_it_anyway(self):
        self.session.chat_session.sampled_calls = 0
        self._ask()
        self._regenerate(check=False)
        self.assertEqual(len(self.session.turns), 2)

    def test_closed_session(self):
        self.session._closed = True
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.session.regenerate()

    def test_ask_only_replaces_the_last_turn_with_its_question(self):
        with self.assertRaisesRegex(ValueError, "must name the last turn"):
            self._ask(replaces="0" * 32)
        first = self._ask()
        for question, uuid in (("Other", first.conversation_turn_uuid),
                               ("Question", "0" * 32)):
            with self.subTest(question=question), self.assertRaisesRegex(
                    ValueError, "must name the last turn"):
                self._ask(question, replaces=uuid)
        self._ask(" Question ", replaces=first.conversation_turn_uuid)
        self.assertEqual(len(self.session.turns), 2)


class TestState(RegenerationFixture):

    def test_empty_chat(self):
        self.assertEqual(self.session.regeneration().reason, "no_answer")

    def test_settings_of_the_new_answer(self):
        self.session.chat_session.sampled_calls = 0
        turn = self._ask()
        self.session.project.profile.thinking_temperature = 1.0
        state = self.session.regeneration()
        self.assertEqual((state.turn_uuid, state.changes),
                         (turn.conversation_turn_uuid, ()))
        for options, changes in (
            ({"chat_model": "other"}, [("chat_model", "chat-model",
                                        "other")]),
            ({"retrieval_count": 3}, [("retrieval_count", 5, 3)]),
            ({"generation_settings": {"temperature": 0.5}},
             [("temperature", 0.2, 0.5)]),
            # Each thinking mode has its own temperature.
            ({"generation_settings": {"thinking": True}},
             [("thinking", False, True), ("temperature", 0.2, 1.0)]),
            ({"generation_settings": {"max_new_tokens": None}},
             [("max_new_tokens", 128, None)]),
        ):
            with self.subTest(options=options):
                found = self.session.regeneration(**options).changes
                self.assertEqual([(change.setting, change.before,
                                   change.after) for change in found],
                                 changes)
        self.assertEqual(self.session.turns, [turn])

    def test_changed_instructions_of_the_project(self):
        self.session.chat_session.sampled_calls = 0
        self._ask()
        path = self.root / rag.PROJECT_BEHAVIOR_FILE
        path.write_text("{}", encoding="utf-8")
        with patch.object(self.session, "_behavior_config",
                          return_value=project_type("code")):
            state = self.session.regeneration()
            self.assertEqual([change.setting for change in state.changes],
                             ["project_behavior_revision"])
        self.assertEqual({"project_behavior_revision":
                          state.changes[0].after},
                         self.session._behavior_revision())

    def test_changed_sources(self):
        self.session.chat_session.sampled_calls = 0
        self._ask().parameters["source_index_generation"] = "1"
        for generation, changed in (("1", []),
                                    ("2", ["source_index_generation"])):
            with patch.object(self.session, "_source_snapshot", object(),
                              create=True), patch.object(
                    self.session, "_index_generation",
                    return_value=generation):
                self.assertEqual([change.setting for change in
                                  self.session.regeneration().changes],
                                 changed)

    def test_decision_of_the_user_is_saved(self):
        self.session.chat_session.sampled_calls = 0
        self.assertIs(self._ask().parameters["asked_user"], False)
        intent = _intent(RETRIEVAL_MODE_NONE,
                         tool=ToolUse("project_inventory", object()))

        def run(_tool, _question, _decision, *, report_phase, **_options):
            report_phase("processing", message="Waiting", plan={"a": 1})
            return ToolResult("answer", (), {"name": "project_inventory"})

        with _answer_patches(self.session, intent) as mocks:
            mocks.run.side_effect = run
            self.session.ask("With a plan", use_router=False)
        self.assertIs(self.session.turns[-1].parameters["asked_user"], True)
        self.assertIsNone(self.session.regeneration().reason)


class TestMarks(RegenerationFixture):

    def setUp(self):
        super().setUp()
        self.feedback = FeedbackStore(self.root)

    def _mark(self, turn, role, **marks):
        self.feedback.update(self.chat.conversation_id,
                             turn.conversation_turn_uuid, role, **{
                                 "saved": None, "reaction": None, **marks})

    def test_marks_of_the_question_are_kept(self):
        first = self._ask()
        marks = {"saved": True, "reaction": "disliked", "excluded": True}
        self._mark(first, "user", **marks)
        self._mark(first, "assistant", saved=True, reaction="liked")
        second = self._regenerate()
        entries = self.feedback.load()
        for turn in (first, second):
            self.assertEqual(entries.get(turn.conversation_turn_uuid, "user"),
                             MessageFeedback(**marks))
        # The new answer has not been judged yet.
        self.assertEqual(entries.get(second.conversation_turn_uuid,
                                     "assistant"), MessageFeedback())
        self.assertEqual(entries.get(first.conversation_turn_uuid,
                                     "assistant").reaction, "liked")
        self.assertEqual(
            self._events("turn.regeneration.completed"), [{
                "replaced_turn_uuid": first.conversation_turn_uuid,
                "conversation_turn_uuid": second.conversation_turn_uuid,
                "question_marks": marks,
                "feedback_revision": entries.revision}])

    def test_nothing_is_written_without_marks(self):
        self._ask()
        self._regenerate()
        self.assertFalse(self.feedback.path.exists())

    def test_failed_copy_does_not_hide_the_answer(self):
        for error in (OSError("Disk full"), ConversationLockedError("busy")):
            with self.subTest(error=error):
                self.setUp()
                first = self._ask()
                self._mark(first, "user", saved=True)
                with patch.object(FeedbackStore, "update",
                                  side_effect=error):
                    second = self._regenerate(answer="second")
                self.assertEqual(self._saved()[-1]["answer"], "second")
                self.assertEqual(
                    self._events("turn.regeneration.marks_failed"),
                    [{"replaced_turn_uuid": first.conversation_turn_uuid,
                      "error": str(error)}])
                self.assertEqual(
                    self._events("turn.regeneration.completed"), [])
                self.assertEqual(second.parameters[REPLACES_FIELD],
                                 first.conversation_turn_uuid)


class TestTrace(RegenerationFixture):

    def test_what_differs_is_recorded(self):
        first = self._ask()
        self.session.chat_session.temperature = 0.9
        second = self._regenerate(seed=5)
        self.assertEqual(self._events("turn.regeneration.started"), [{
            "replaced_turn_uuid": first.conversation_turn_uuid,
            "replaced_turn_number": 1,
            "replaced_seed": first.parameters["seed"], "seed": 5,
            "random": True, "asked_user": False,
            "changed_settings": [{"setting": "temperature", "before": 0.2,
                                  "after": 0.9}],
        }])
        self.assertEqual(second.parameters["temperature"], 0.9)

    def test_ordinary_question_records_no_regeneration(self):
        self._ask()
        self.assertEqual([name for name, _ in self.session.trace.events
                          if "regeneration" in name], [])


if __name__ == "__main__":
    unittest.main()
