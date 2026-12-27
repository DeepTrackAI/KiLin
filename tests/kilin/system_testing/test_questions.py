"""Ask single recorded questions again with the state they had then.

Recorded engine histories are repeated with model-free sessions. Each test
notes what a question finds in its temporary copy: earlier turns, other chats,
ratings, settings and generated files have to be those of the recording at
that moment, whatever was changed later.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import contextmanager
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import patch

from kilin import rag
from kilin.conversation_format import conversation_state
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.remembered import RememberedStore
from kilin.llm import read_llm_settings, write_llm_overrides
from kilin.system_testing import InvalidRecordingError, questions
from kilin.system_testing.questions import QuestionRepeat, repeat_report
from tests.kilin.system_testing._replay_support import (
    ReplayFixture, _snapshot,
)


class TestRepeatedQuestions(ReplayFixture):

    maxDiff = None

    @contextmanager
    def _noted(self, mode="normal", answers=None):
        """Answer without models and note what each question finds."""
        found = {}
        with self._model(mode):
            model = rag.RAGSession.ask

            def ask(session, question, **options):
                root = session.project.root
                chats = [conversation_state(json.loads(
                    path.read_text(encoding="utf-8")
                )) for path in sorted(
                    (root / "logs/traces").glob("conversation_*.json"))]
                found[question] = {
                    "root": root, "options": options,
                    "turns": [turn.question for turn in session.turns],
                    "chats": sorted((chat["name"], len(chat.get("turns", ())))
                                    for chat in chats),
                    "ratings": sorted((asdict(rating) for roles in (
                        FeedbackStore(root).load().entries.values())
                        for rating in roles.values()),
                        key=lambda rating: not rating["saved"]),
                    "kept_out": RememberedStore(root).load().kept_out,
                    "profile": session.project.profile,
                    "models": read_llm_settings(root),
                    "model": session.chat_session.model_id,
                    "outputs": sorted(path.name for path in (
                        root / "outputs").rglob("*") if path.is_file()),
                }
                if answers and question in answers:
                    session.chat_session.reply.return_value = answers[
                        question]
                return model(session, question, **options)

            with patch.object(rag.RAGSession, "ask", ask):
                yield found

    def _rate(self, turn, **rating):
        """Save, like or exclude a message of the active chat."""
        engine = self.engine
        store = FeedbackStore(engine.session.project.root)
        data = {"project": str(engine.session.project.root),
                "conversation_id": engine.active_conversation.conversation_id,
                "turn_uuid": turn.conversation_turn_uuid,
                "role": "assistant", "revision": store.load().revision,
                "request_id": 1}
        if "excluded" in rating:
            engine.set_memory_exclusion({**data, **rating})
        else:
            engine.save_message_feedback({**data, **rating})
        self.assertFalse(self.fixture.events[-1].get("error"))

    def _same(self, outcomes):
        self.assertEqual([(outcome.status, outcome.reason,
                           outcome.first_difference)
                          for outcome in outcomes],
                         [("same", None, None)] * len(outcomes))

    def test_every_question_finds_the_moment_before_it(self):
        engine = self.engine
        first = self.fixture._ask("First")
        self._rate(first, saved=True, reaction="liked")
        second = self.fixture._ask("Second")
        self._rate(second, saved=False, reaction="disliked")
        chat = engine.active_conversation.conversation_id
        engine.create_conversation(branch=True, turn_count=1)
        self._rate(first, excluded=True)
        self.fixture._ask("In the branch")
        engine.rename_conversation(chat, "Renamed")
        engine.create_conversation()
        self.fixture._ask("In a new chat")
        engine.delete_conversation(chat)
        engine.create_conversation()
        self.fixture._ask("Last")
        engine.close()
        before = _snapshot(self.experiment.workspace)
        with self._noted() as found:
            outcomes = self.experiment.repeat_questions()
        self._same(outcomes)
        self.assertEqual([(item.number, item.question, item.original,
                           item.repeated) for item in outcomes], [
            (number, question, "model answer", "model answer")
            for number, question in enumerate((
                "First", "Second", "In the branch", "In a new chat", "Last",
            ), 1)])
        branch = "Branch: Conversation 1"
        self.assertEqual({question: (state["turns"], state["chats"])
                          for question, state in found.items()}, {
            "First": ([], [("Conversation 1", 0)]),
            "Second": (["First"], [("Conversation 1", 1)]),
            "In the branch": (["First"], [(branch, 1),
                                          ("Conversation 1", 2)]),
            "In a new chat": ([], [(branch, 2), ("Conversation 3", 0),
                                   ("Renamed", 2)]),
            "Last": ([], [(branch, 2), ("Conversation 3", 1),
                          ("Conversation 4", 0)]),
        })
        liked = {"saved": True, "reaction": "liked", "excluded": False}
        left_out = {**liked, "excluded": True}
        disliked = {"saved": False, "reaction": "disliked",
                    "excluded": False}
        self.assertEqual({question: state["ratings"]
                          for question, state in found.items()}, {
            "First": [], "Second": [liked],
            "In the branch": [left_out, disliked],
            "In a new chat": [left_out, disliked],
            # The second answer was in the deleted chat.
            "Last": [left_out],
        })
        # Only copies were changed, and they are gone.
        self.assertEqual(before, _snapshot(self.experiment.workspace))
        roots = {state["root"] for state in found.values()}
        self.assertEqual(len(roots), 5)
        self.assertFalse(any(root.exists() for root in roots))

    def test_chat_that_was_never_used(self):
        self.fixture._ask("First")
        chat = self.engine.active_conversation.conversation_id
        self.engine.create_conversation()
        self.engine.select_conversation(chat)
        self.fixture._ask("Second")
        self.engine.close()
        with self._noted() as found:
            self._same(self.experiment.repeat_questions())
        self.assertEqual([state["chats"] for state in found.values()], [
            [("Conversation 1", 0)],
            [("Conversation 1", 1), ("Conversation 2", 0)]])

    def test_chats_kept_out_at_that_moment(self):
        engine = self.engine

        def decide(chat, operation):
            root = engine.session.project.root
            engine.change_remembered({
                "project": str(root), "conversation_id": chat,
                "operation": operation, "request_id": 1,
                "revision": RememberedStore(root).load().revision})
            self.assertFalse(self.fixture.events[-1].get("error"))

        self.fixture._ask("First")
        chat = engine.active_conversation.conversation_id
        decide(chat, "keep_out")
        engine.create_conversation()
        self.fixture._ask("Second")
        decide(chat, "include")
        self.fixture._ask("Third")
        decide(chat, "keep_out")
        engine.delete_conversation(chat)
        self.fixture._ask("Fourth")
        engine.close()
        before = _snapshot(self.experiment.workspace)
        with self._noted() as found:
            self._same(self.experiment.repeat_questions())
        # The file is the one of that moment. A deleted chat stays in it.
        self.assertEqual([state["kept_out"] for state in found.values()],
                         [set(), {chat}, set(), {chat}])
        self.assertEqual(before, _snapshot(self.experiment.workspace))

    def test_later_settings_are_undone(self):
        root = self.experiment.workspace
        model = "example/unloaded"
        profile = self.engine.session.project.profile

        def ask(question, temperature, tokens):
            self.fixture._ask(question, generation_settings={
                "temperature": temperature, "thinking": profile.thinking,
                "max_new_tokens": tokens, "_title_question": question,
            })

        def save(thinking, values):
            write_llm_overrides(root, model, "mlx", thinking, values,
                                trace=self.engine.project_trace)

        self.fixture._ask("Before")
        save(False, {"top_p": 0.8})
        ask("Warmer", 0.83, 500)
        save(False, {"top_p": 0.9})
        save(True, {"top_k": 7})
        ask("Colder", 0.13, None)
        self.engine.close()
        with self._noted() as found:
            self._same(self.experiment.repeat_questions())
        self.assertEqual([(state["profile"].temperature,
                           state["profile"].max_new_tokens)
                          for state in found.values()],
                         [(profile.temperature, profile.max_new_tokens),
                          (0.83, 500), (0.13, None)])
        self.assertEqual([state["models"] for state in found.values()], [
            {}, {model: {"mlx": {"nonthinking": {"top_p": 0.8}}}},
            {model: {"mlx": {"nonthinking": {"top_p": 0.9},
                             "thinking": {"top_k": 7}}}},
        ])

    def test_model_of_an_earlier_question_is_loaded(self):
        """Without a level, a question uses the model of the last one."""

        self.fixture._ask("First")
        self.fixture._ask("Second", effort={"model": 4, "search_depth": 1})
        used = self.fixture._ask("Third").parameters["chat_model"]
        self.engine.close()
        with self._noted() as found:
            self._same(self.experiment.repeat_questions())
        self.assertEqual([state["model"] for state in found.values()],
                         ["chat-model", used, used])
        self.assertNotEqual(used, "chat-model")

    def test_later_files_are_removed(self):
        outputs = self.experiment.workspace / "outputs"
        outputs.mkdir(exist_ok=True)
        reply = self.engine.session.chat_session.reply
        for question in ("Early", "Late", "After"):
            name = f"outputs/{question.lower()}.md"
            reply.return_value = f"The report is in {name}."
            self.fixture._ask(question)
            (self.experiment.workspace / name).write_text(
                question, encoding="utf-8")
        self.engine.close()
        with self._noted(answers={
            question: f"The report is in outputs/{question.lower()}.md."
            for question in ("Early", "Late", "After")
        }) as found:
            self._same(self.experiment.repeat_questions())
        self.assertEqual([state["outputs"] for state in found.values()],
                         [[], ["early.md"], ["early.md", "late.md"]])

    def test_question_with_other_sources_is_refused(self):
        self.fixture._ask("One file")
        folder = self.fixture.root / "folder"
        folder.mkdir()
        for name in ("first.txt", "later.txt"):
            (folder / name).write_text(name, encoding="utf-8")
        self.engine.add_project_sources(
            [str(folder)], selected_files={str(folder): ["first.txt"]})
        self.fixture._ask("Two files")
        self.engine.sync_sources({"sources/folder/later.txt": "import"})
        self.fixture._ask("Three files")
        preview = self._semantic("preview", edits=[
            {"kind": "role", "path": "source.txt", "role": "draft"}])
        self._semantic("apply", preview_id=preview["preview_id"])
        self.fixture._ask("With a role")
        self.engine.close()
        with self._noted() as found:
            outcomes = self.experiment.repeat_questions()
        self.assertEqual(list(found), ["With a role"])
        self.assertEqual([(item.status, item.reason) for item in outcomes], [
            ("refused", "Files were imported after this question."),
            ("refused", "Files were imported after this question."),
            ("refused", "The organization of the sources changed after this "
                        "question."),
            ("same", None),
        ])
        self.assertEqual({(item.original, item.repeated, item.comparison)
                          for item in outcomes[:3]},
                         {("model answer", None, None)})

    def test_question_with_other_source_cards_is_refused(self):
        self.fixture._ask("First")
        self.engine.close()
        reference = questions._read(self.experiment.workspace)
        ask, = reference.questions
        create, close = reference.operations[0], reference.operations[-1]
        later = replace(close, kind="regenerate_source_cards")
        cards = {"create_project": [{"answer": "A card"}],
                 "regenerate_source_cards": [{"answer": "A card"}]}
        with patch.object(questions, "model_calls",
                          side_effect=lambda op: cards[op.kind]):
            reference = replace(reference, operations=(create, ask, later))
            self.assertIsNone(questions._refusal(reference, ask))
            cards["regenerate_source_cards"] = [{"answer": "Another card"}]
            self.assertEqual(
                questions._refusal(reference, ask),
                "Other source cards were made after this question.")

    def test_changed_answer_names_the_first_difference(self):
        self.fixture._ask("First")
        self.fixture._ask("Second")
        self.engine.close()
        with self._noted(answers={"First": "Another answer"}):
            first, second = self.experiment.repeat_questions()
        self.assertEqual((first.status, first.original, first.repeated),
                         ("different", "model answer", "Another answer"))
        self.assertEqual((first.first_difference["category"],
                          first.first_difference["stage"]),
                         ("saved_answer", "gui.question.saved"))
        self.assertFalse(first.comparison["question"]["answer"][
            "exact_equal"])
        # The next question has the recorded answer in its history.
        self._same([second])

    def test_failed_question_does_not_stop_the_others(self):
        self.fixture._ask("First")
        self.fixture._ask("Second")
        self.engine.close()
        seen = []
        with self._noted():
            model = rag.RAGSession.ask

            def broken(session, question, **options):
                if question == "First":
                    raise RuntimeError("No memory left")
                return model(session, question, **options)

            with patch.object(rag.RAGSession, "ask", broken):
                outcomes = self.experiment.repeat_questions(
                    progress=seen.append)
        self.assertEqual([(item.status, item.reason) for item in outcomes],
                         [("failed", "No memory left"), ("same", None)])
        self.assertEqual(tuple(seen), outcomes)

    def test_decisions_of_the_user_are_repeated(self):
        self.fixture._record_complete_lifecycle()
        with self._model():
            outcome = self.experiment.repeat_question(1)
        self.assertEqual((outcome.status, outcome.repeated),
                         ("different", "Replayed answer"))
        with self._model("plan"):
            outcome = self.experiment.repeat_question(
                1, interaction_policy="strict")
        self.assertEqual(outcome.status, "failed")
        self.assertIn("Tool plan scope or meaning changed", outcome.reason)

    def test_selected_questions(self):
        for question in ("First", "Second", "Third"):
            self.fixture._ask(question)
        self.engine.close()
        with self._noted() as found:
            outcomes = self.experiment.repeat_questions([3, 1])
        self.assertEqual([item.number for item in outcomes], [3, 1])
        self.assertEqual(list(found), ["Third", "First"])
        for number in (0, 4, True, "1"):
            with self.subTest(number=number), self.assertRaisesRegex(
                    ValueError, "No such question: .* has 3 questions"):
                self.experiment.repeat_question(number)
        with self.assertRaisesRegex(ValueError, "policy"):
            self.experiment.repeat_questions(interaction_policy="lenient")

    def test_incomplete_recording_is_not_used(self):
        self.fixture._ask("First")
        with self.assertRaises(InvalidRecordingError):
            self.experiment.repeat_questions()


class TestRepeatReport(unittest.TestCase):

    def test_table_counts_and_explains(self):
        difference = {"category": "model_prompt", "stage": "answer.generation",
                      "detail": "rendered_prompt_equal"}
        outcomes = [
            QuestionRepeat(1, "What is\n|x|?", "same", None, "a", "a"),
            QuestionRepeat(2, "Why? " * 30, "different", None, "a", "b",
                           difference),
            QuestionRepeat(3, "How?", "different", None, "a", "b",
                           {**difference, "detail": None}),
            QuestionRepeat(4, "When?", "refused", "Files were imported.",
                           "a"),
        ]
        self.assertEqual(repeat_report(outcomes).splitlines(), [
            "4 questions: 1 same, 2 different, 1 refused, 0 failed", "",
            "| Question | Outcome | First difference or reason | Text |",
            "| --- | --- | --- | --- |",
            "| Q01 | same |  | What is \\|x\\|? |",
            "| Q02 | different | model prompt (rendered_prompt_equal) in "
            f"answer.generation | {('Why? ' * 16)[:79]}… |",
            "| Q03 | different | model prompt in answer.generation | How? |",
            "| Q04 | refused | Files were imported. | When? |",
        ])


if __name__ == "__main__":
    unittest.main()
