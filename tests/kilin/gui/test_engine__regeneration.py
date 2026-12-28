"""Verify how the desktop engine regenerates the last answer.

The engine passes the settings of the question box to the core, sends the
events of an ordinary answer, and records the operation as one of its own.
What can be regenerated is decided by the core.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from unittest.mock import patch

from kilin import rag
from kilin._model_completion import GenerationCancelled
from kilin._seeds import turn_seed
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.regeneration import REPLACES_FIELD
from tests.kilin.gui._engine_support import EngineRecordingFixture, _nodes


class TestEngineRegeneration(EngineRecordingFixture):

    def setUp(self):
        super().setUp()
        self.engine.session.chat_session.sampled_calls = 1

    def _recorded(self, *kinds):
        path = self.engine.conversation_store.state_path(
            self.engine.active_conversation)
        self.engine.close()
        return [(node["event"]["event_type"], node["details"])
                for node in sorted(
                    _nodes(path), key=lambda node: node["event"]["sequence"])
                if node["event"]["event_type"] in kinds]

    def test_new_answer_replaces_the_last_one(self) -> None:
        first = self._ask("Question")
        name = self.engine.active_conversation.name
        second = self._regenerate()
        self.assertEqual(len(self.engine.session.turns), 2)
        event = next(event for event in reversed(self.events)
                     if event["event"] == "answered")
        self.assertEqual(event["turn"]["conversation_turn_uuid"],
                         second.conversation_turn_uuid)
        self.assertEqual(event["turn"]["parameters"][REPLACES_FIELD],
                         first.conversation_turn_uuid)
        self.assertEqual(second.parameters["seed"], turn_seed(
            self.engine.session.project.profile.seed, chat=1, turn=2))
        self.assertEqual(self.engine.active_conversation.name, name)

    def test_settings_of_the_question_box_are_used_and_saved(self) -> None:
        self._ask("Question")
        settings = {"temperature": 0.9, "thinking": False,
                    "max_new_tokens": 300, "_title_question": "Question",
                    "_seed": "77"}
        effort = {"model": 4, "search_depth": 1}
        turn = self._regenerate(generation_settings=settings, effort=effort)
        model, depth = self.engine._effort_choice((4, 1))
        self.assertEqual(
            {key: turn.parameters[key] for key in (
                "temperature", "max_new_tokens", "seed", "chat_model",
                "retrieval_count")},
            {"temperature": 0.9, "max_new_tokens": 300, "seed": 77,
             "chat_model": model, "retrieval_count": depth})
        profile = self.engine.session.project.profile
        self.assertEqual((profile.temperature, profile.max_new_tokens),
                         (0.9, 300))
        # The caller's settings are not changed.
        self.assertIn("_seed", settings)

    def test_recorded_as_an_operation_of_its_own(self) -> None:
        first = self._ask("Question")
        self._regenerate(seed=5)
        used = [turn.parameters["seed"] for turn in self.engine.session.turns]
        recorded = self._recorded(
            "gui.question.request.started", "gui.answer.regenerate.started",
            "gui.question.saved")
        self.assertEqual([kind for kind, _ in recorded], [
            "gui.question.request.started", "gui.question.saved",
            "gui.answer.regenerate.started", "gui.question.saved"])
        question, request = recorded[0][1], recorded[2][1]
        self.assertNotIn("replaces_turn_uuid", question)
        self.assertEqual(request["replaces_turn_uuid"],
                         first.conversation_turn_uuid)
        self.assertEqual((request["question"], request["seed"]),
                         ("Question", 5))
        self.assertEqual(set(request),
                         set(question) | {"replaces_turn_uuid"})
        self.assertEqual([details["seed"] for kind, details in recorded
                          if kind == "gui.question.saved"], used)

    def test_refused_requests(self) -> None:
        self.engine.regenerate("0" * 32)
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertIn("no answer", self.events[-1]["message"])
        self.events.clear()
        first = self._ask("First")
        self._ask("Second")
        self.engine.regenerate(first.conversation_turn_uuid)
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertIn("Only the last answer", self.events[-1]["message"])
        self.assertEqual(len(self.engine.session.turns), 2)
        refused = self._recorded("turn.regeneration.refused",
                                 "gui.answer.regenerate.started")
        self.assertEqual([kind for kind, _ in refused], [
            "gui.answer.regenerate.started", "turn.regeneration.refused"] * 2)
        self.assertEqual([details["reason"] for kind, details in refused
                          if "refused" in kind], ["no_answer", "not_last"])

    def test_same_answer_is_refused_except_in_a_replay(self) -> None:
        self.engine.session.chat_session.sampled_calls = 0
        turn = self._ask("Question")
        self.engine.regenerate(turn.conversation_turn_uuid)
        self.assertIn("would be the same", self.events[-1]["message"])
        self.events.clear()
        self._regenerate(check=False)
        self.assertEqual(len(self.engine.session.turns), 2)

    def test_stopped_answer_leaves_the_earlier_one(self) -> None:
        turn = self._ask("Question")
        with patch.object(rag.RAGSession, "ask",
                          side_effect=GenerationCancelled("Stopped")):
            self.engine.regenerate(turn.conversation_turn_uuid)
        self.assertEqual(self.events[-1]["event"], "answer_cancelled")
        self.assertEqual(self.engine.session.turns, [turn])
        self.assertIsNone(self.engine.session.regeneration().reason)

    def test_without_a_project(self) -> None:
        self.engine.close()
        self.engine.regenerate("0" * 32)
        self.assertIn("Open a project", self.events[-1]["message"])

    def test_marks_of_the_question_are_copied(self) -> None:
        first = self._ask("Question")
        store = FeedbackStore(self.workspace)
        store.update(self.engine.active_conversation.conversation_id,
                     first.conversation_turn_uuid, "user", saved=True,
                     reaction="liked")
        second = self._regenerate()
        rating = store.load().get(second.conversation_turn_uuid, "user")
        self.assertEqual((rating.saved, rating.reaction), (True, "liked"))


class TestRegenerationState(EngineRecordingFixture):

    def _state(self, **request):
        self.engine.regeneration({
            "project": str(self.workspace), "request_id": 7,
            "conversation_id":
                self.engine.active_conversation.conversation_id,
            "effort": {"model": 2, "search_depth": 2}, **request})
        event = json.loads(json.dumps(self.events[-1]))
        self.assertEqual(event["event"], "regeneration")
        self.assertEqual(event["request_id"], request.get("request_id", 7))
        return event

    def test_settings_of_the_question_box_are_compared(self) -> None:
        self.assertEqual(self._state()["reason"], "no_answer")
        turn = self._ask("Question", effort={"model": 2, "search_depth": 2})
        state = self._state()
        self.assertEqual((state["turn_uuid"], state["reason"],
                          state["changes"]),
                         (turn.conversation_turn_uuid, "same_answer", []))
        for effort, changes in (
            ({"model": 4, "search_depth": 2}, ["chat_model"]),
            ({"model": 2, "search_depth": 0}, ["retrieval_count"]),
            (None, None),
        ):
            with self.subTest(effort=effort):
                state = self._state(effort=effort)
                if changes is not None:
                    self.assertEqual((state["reason"], state["changes"]),
                                     (None, changes))
        self.engine.save_answer_settings({"temperature": 0.9})
        self.assertEqual(self._state()["changes"], ["temperature"])
        # No model was loaded for it, and nothing was asked.
        self.assertEqual(len(self.engine.session.turns), 1)
        self.assertNotEqual(self.engine.session.chat_session.model_id,
                            self.engine._effort_choice((4, 2))[0])

    def test_pytorch_keeps_its_loaded_model(self) -> None:
        self._ask("Question", effort={"model": 2, "search_depth": 2})
        self.engine.session.chat_session.backend = "torch"
        self.assertEqual(self._state(effort={
            "model": 4, "search_depth": 2})["changes"], [])

    def test_answer_with_chance(self) -> None:
        self.engine.session.chat_session.sampled_calls = 1
        self._ask("Question")
        self.assertIsNone(self._state()["reason"])

    def test_late_or_invalid_requests_get_an_error(self) -> None:
        for request in ({"project": "/other"}, {"conversation_id": "other"},
                        {"effort": {"model": 9, "search_depth": 2}}):
            with self.subTest(request=request):
                state = self._state(**request)
                self.assertTrue(state["error"])
                self.assertNotIn("reason", state)
        self.engine.regeneration(None)
        self.assertTrue(self.events[-1]["error"])
        self.engine.close()
        self.engine.regeneration({"project": str(self.workspace)})
        self.assertTrue(self.events[-1]["error"])
