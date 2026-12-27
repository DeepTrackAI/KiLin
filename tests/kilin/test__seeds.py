"""Verify how seeds are drawn, calculated and used within a turn.

A turn's saved seed has to determine every random choice of the turn. The
tests use the real call pipeline and the real answer state machine with
model-free backends, so they check which seed reaches which model call.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin import rag
from kilin._model_completion import GenerationCancelled
from kilin._seeds import MAX_SEED, new_seed, parse_seed, turn_seed
from kilin.answering import side_reply
from kilin.conversations import ConversationStore
from kilin.llm import write_llm_overrides
from kilin.project_type import RETRIEVAL_MODE_NONE
from kilin.question_suggestions import Suggestion
from kilin.tools import ToolResult, ToolUse
from kilin.trace_logging import NullTraceLogger
from tests.kilin._llm_fakes import fake_chat, mock_generation
from tests.kilin._rag_support import _answer_patches, _intent, _session


class _Trace(NullTraceLogger):
    """Collect emitted events without files."""

    def __init__(self):
        super().__init__()
        self.events = []

    def emit(self, event_type, **values):
        self.events.append((event_type, values.get("data")))


def _seeds(run):
    """Return temperature and seed of every generated call."""
    return [(call.args[1].temperature,
             dict(call.args[1].sampling).get("seed"))
            for call in run.call_args_list]


def _third_chat(test):
    """Open the third chat of a project whose seed is 42."""

    temporary = TemporaryDirectory()
    test.addCleanup(temporary.cleanup)
    root = Path(temporary.name).resolve()
    store = ConversationStore(root)
    chats = [store.create() for _ in range(3)]
    session = _session(root)
    session.project.profile.seed = 42
    session.conversation_path = store.state_path(chats[-1])
    session._load_conversation()
    return session


class TestSeedRules(unittest.TestCase):
    """The numbers themselves."""

    def test_calculation_is_fixed(self):
        """A change here would give every project other answers."""

        self.assertEqual(
            [turn_seed(42, chat=1, turn=1), turn_seed(42, chat=1, turn=2),
             turn_seed(42, chat=2, turn=1), turn_seed(43, chat=1, turn=1)],
            [4272641287, 364848741, 2488808462, 2018038241],
        )

    def test_every_number_counts(self):
        """No two turns share a seed because their digits run together."""

        seeds = {turn_seed(project, chat=chat, turn=turn)
                 for project in (1, 11, 111) for chat in range(12)
                 for turn in range(1, 13)}
        self.assertEqual(len(seeds), 3 * 12 * 12)
        self.assertTrue(all(0 <= seed < 2**32 for seed in seeds))

    def test_drawn_seeds_are_short(self):
        seeds = {new_seed() for _ in range(50)}
        self.assertGreater(len(seeds), 45)
        self.assertTrue(all(len(str(seed)) <= 10 for seed in seeds))

    def test_typed_seeds(self):
        for value in (None, "", "  ", "none", "None"):
            with self.subTest(value=value):
                self.assertIsNone(parse_seed(value))
        for value, seed in ((0, 0), ("0", 0), (" 42 ", 42), ("007", 7),
                            (str(MAX_SEED), MAX_SEED), (MAX_SEED, MAX_SEED)):
            with self.subTest(value=value):
                self.assertEqual(parse_seed(value), seed)
        for value in (-1, "-1", "1.0", 1.0, True, "x", str(MAX_SEED + 1),
                      MAX_SEED + 1, "1" * 5000, "\u0661", [1]):
            with self.subTest(value=str(value)[:30]):
                with self.assertRaisesRegex(ValueError, "from 0 to"):
                    parse_seed(value)


class TestSampledCalls(unittest.TestCase):
    """Which seed each call of a turn gets."""

    def setUp(self):
        self.chat = fake_chat(temperature=0.7, backend="mlx")

    def test_sampled_calls_count_on_from_the_seed(self):
        messages = [{"role": "user", "content": "Question"}]
        with mock_generation(self.chat) as run:
            self.chat.start_turn(100)
            self.chat.reply("Question")
            # Routing and checks: deterministic, no seed, not counted.
            side_reply(self.chat, "System", "Check", max_new_tokens=4)
            self.chat.generate(messages, temperature=0)
            side_reply(self.chat, "System", "Tool", max_new_tokens=4,
                       inherit_settings=True)
            # A call with a seed of its own keeps it and is not counted.
            self.chat.generate(messages, sampling={"seed": 5})
            self.chat.generate(messages)
            # Neither does a sampled call escape that inherits nothing.
            self.chat.generate(messages, temperature=0.4,
                               inherit_sampling=False)
        self.assertEqual(_seeds(run), [
            (0.7, 100), (0, None), (0, None), (0.7, 101), (0.7, 5),
            (0.7, 102), (0.4, 103),
        ])
        self.assertEqual(self.chat.sampled_calls, 4)

    def test_origin_of_the_seed_is_recorded(self):
        with mock_generation(self.chat):
            self.chat.start_turn(100)
            self.chat.reply("Question")
        result = self.chat.last_result
        self.assertEqual(dict(result.applied_settings)["seed"], 100)
        self.assertEqual(dict(result.settings_sources)["seed"], "turn")

    def test_counting_stays_within_the_range_of_the_backends(self):
        with mock_generation(self.chat) as run:
            self.chat.start_turn(MAX_SEED)
            self.chat.reply("One")
            self.chat.reply("Two")
        self.assertEqual(_seeds(run), [(0.7, MAX_SEED), (0.7, 0)])

    def test_calls_outside_a_turn_keep_native_randomness(self):
        with mock_generation(self.chat) as run:
            self.chat.reply("Before")
            self.chat.start_turn(100)
            self.chat.reply("In the turn")
            self.chat.start_turn(None)
            self.chat.reply("After")
            self.chat.start_turn(100)
            self.chat.reply("The same turn again")
        self.assertEqual([seed for _, seed in _seeds(run)],
                         [None, 100, None, 100])

    def test_saved_seed_belongs_to_the_model_and_its_mode(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.assertIsNone(self.chat.saved_seed())
        root = Path(temporary.name)
        (root / "profile.ini").touch()
        self.chat.bind_project_generation(root, {
            "temperature": 0.7, "thinking_temperature": 1.0,
            "thinking": False, "max_new_tokens": None,
        })
        self.assertIsNone(self.chat.saved_seed())
        for thinking, seed in ((False, 42), (True, MAX_SEED)):
            write_llm_overrides(
                root, self.chat.model_id, "mlx", thinking, {"seed": seed},
            )
        with patch.object(type(self.chat.llm), "sampling_mode",
                          side_effect=lambda signature, thinking: thinking):
            self.assertEqual(self.chat.saved_seed(), 42)
            self.assertEqual(self.chat.saved_seed(True), MAX_SEED)


class TestTurnSeed(unittest.TestCase):
    """Which seed a turn gets, and that it is saved with the answer."""

    def setUp(self):
        self.session = _third_chat(self)
        self.session.trace = _Trace()

    def _ask(self, question="Question", *, intent=None, **options):
        intent = intent or _intent(RETRIEVAL_MODE_NONE)
        with _answer_patches(self.session, intent):
            self.session.ask(question, use_router=False, **options)
        return self.session.turns[-1].parameters

    def _started(self):
        return [(call.args[0], call.kwargs.get("source"))
                for call in self.session.chat_session.start_turn.call_args_list
                if call.args[0] is not None]

    def _resolved(self):
        return [data for kind, data in self.session.trace.events
                if kind == "turn.seed.resolved"]

    def test_calculated_from_project_chat_and_turn(self):
        seeds = [self._ask(f"Question {n}")["seed"] for n in (1, 2)]
        self.assertEqual(seeds, [turn_seed(42, chat=3, turn=1),
                                 turn_seed(42, chat=3, turn=2)])
        self.assertEqual(self._started(), [(seeds[0], "turn"),
                                           (seeds[1], "turn")])
        self.assertEqual(self._resolved(), [
            {"seed": seeds[n], "source": "calculated", "chat_number": 3,
             "turn_number": n + 1} for n in (0, 1)
        ])

    def test_chat_without_number_counts_as_zero(self):
        self.session._chat_number = None
        self.assertEqual(self._ask()["seed"], turn_seed(42, chat=0, turn=1))

    def test_model_seed_takes_the_place_of_the_calculated_one(self):
        self.session.chat_session.saved_seed.return_value = 7
        self.assertEqual(self._ask()["seed"], 7)
        self.assertEqual(self._started(), [(7, "project_override")])
        self.assertEqual(self._resolved()[0]["source"], "model")

    def test_model_seed_is_read_for_the_mode_of_the_answer(self):
        for thinking in (None, True, False):
            with self.subTest(thinking=thinking):
                self._ask(intent=replace(_intent(RETRIEVAL_MODE_NONE),
                                         thinking=thinking))
                self.session.chat_session.saved_seed.assert_called_with(
                    thinking
                )

    def test_set_seed_wins_over_the_models(self):
        """Otherwise it would not determine the turn completely."""

        self.session.chat_session.saved_seed.return_value = 7
        for seed in (0, 99, MAX_SEED):
            with self.subTest(seed=seed):
                self.assertEqual(self._ask(seed=seed)["seed"], seed)
                self.assertEqual(self._started()[-1], (seed, "turn"))
                self.assertEqual(self._resolved()[-1]["source"], "set")

    def test_project_without_seed_still_saves_one_per_turn(self):
        self.session.project.profile.seed = None
        with patch("kilin.rag.new_seed", side_effect=[11, 12]):
            self.assertEqual([self._ask("One")["seed"],
                              self._ask("Two")["seed"]], [11, 12])

    def test_invalid_seed_is_rejected_before_anything_runs(self):
        for seed in (-1, MAX_SEED + 1, True, 1.0, "1"):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, "seed must be"):
                    self.session.ask("Question", seed=seed)
        self.session.chat_session.start_turn.assert_not_called()

    def test_number_of_sampled_calls_is_saved(self):
        self.session.chat_session.sampled_calls = 4
        self.assertEqual(self._ask()["sampled_calls"], 4)

    def test_turn_ends_with_the_answer(self):
        self._ask()
        self.assertEqual(
            self.session.chat_session.start_turn.call_args.args, (None,),
        )

    def test_stopped_question_leaves_the_number_free(self):
        self.session.chat_session.reply.side_effect = GenerationCancelled()
        with self.assertRaises(GenerationCancelled):
            self._ask()
        self.assertEqual(self.session.turns, [])
        self.assertEqual(
            self.session.chat_session.start_turn.call_args.args, (None,),
        )
        self.session.chat_session.reply.side_effect = None
        self.assertEqual(self._ask()["seed"], turn_seed(42, chat=3, turn=1))

    def test_real_calls_of_a_turn(self):
        """The saved seed is the one that the answer's model call got."""

        self.session.chat_session = chat = fake_chat(
            temperature=0.7, backend="mlx",
        )
        with mock_generation(chat) as run:
            parameters = self._ask()
        seed = turn_seed(42, chat=3, turn=1)
        self.assertEqual(_seeds(run), [(0.7, seed)])
        self.assertEqual(parameters["seed"], seed)
        self.assertEqual(parameters["sampled_calls"], 1)
        self.assertEqual(parameters["generation_applied"]["seed"], seed)

    def test_number_comes_from_the_saved_chat(self):
        """Neither the name nor the times of the file enter the seed."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        store = ConversationStore(temporary.name)
        store.create()
        path = store.state_path(store.create())
        self.session._load_conversation(path=path)
        self.assertEqual(self.session._chat_number, 2)
        text = path.read_text(encoding="utf-8").replace("20", "19", 1)
        other = path.with_name("conversation_1999-01-01T00-00-00.json")
        other.write_text(text, encoding="utf-8")
        self.session._load_conversation(path=other)
        self.assertEqual(self.session._chat_number, 2)
        self.session._load_conversation(path=path.with_name("missing.json"))
        self.assertIsNone(self.session._chat_number)

    def test_reset_leaves_the_number_with_the_archived_chat(self):
        """The next question starts another chat, with the next number."""

        self._ask()
        self.session.reset()
        self.assertEqual(self._ask()["seed"], turn_seed(42, chat=4, turn=1))

    def test_unreadable_chat_keeps_the_active_number(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "conversation_bad.json"
        path.write_text(json.dumps({"sessions": 1}), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.session._load_conversation(path=path)
        self.assertEqual(self.session._chat_number, 3)


class TestToolChoices(unittest.TestCase):
    """A tool draws its random choices from the seed of the turn."""

    def setUp(self):
        self.session = _third_chat(self)

    def _ask(self, tool, **options):
        """Run a stand-in for the tool with the context of a real turn."""

        intent = _intent(RETRIEVAL_MODE_NONE,
                         tool=ToolUse("assistant_guide", object()))
        with _answer_patches(self.session, intent) as mocks, patch.object(
            rag, "run_tool", side_effect=lambda use, request, context: (
                ToolResult(str(tool(context)), (), {"name": use.name})
            ),
        ):
            mocks.run.side_effect = partial(
                rag.RAGSession._run_tool, self.session,
            )
            answer = self.session.ask("Question", use_router=False, **options)
        return answer, self.session.turns[-1].parameters

    @staticmethod
    def _draw(context):
        return [context.rng.random() for _ in range(3)]

    def test_generator_starts_from_the_seed_of_the_turn(self):
        for options, seed in (
            ({"seed": 5}, 5), ({"seed": 5}, 5), ({"seed": MAX_SEED}, MAX_SEED),
            ({}, turn_seed(42, chat=3, turn=4)),
        ):
            with self.subTest(options=options):
                answer, parameters = self._ask(self._draw, **options)
                rng = Random(seed)
                self.assertEqual(answer, str([
                    rng.random() for _ in range(3)
                ]))
                self.assertEqual(parameters["seed"], seed)

    def test_answer_records_whether_its_tool_chose_at_random(self):
        self.assertTrue(self._ask(self._draw)[1]["random_choices"])
        for tool in (lambda context: "Nothing", lambda context: context.rng):
            self.assertFalse(self._ask(tool)[1]["random_choices"])

    def test_example_questions_draw_from_the_same_generator(self):
        example = Suggestion("other", "Example?")
        self.session.question_suggestions = Mock(return_value=[example])

        def tool(context):
            self.assertEqual(context.suggestions(), [example])
            self.assertIs(
                self.session.question_suggestions.call_args.kwargs["rng"],
                context.rng,
            )

        self._ask(tool)
        self.session.question_suggestions.assert_called_once()

    def test_session_hands_the_generator_to_the_suggestions(self):
        self.session._closed = False
        self.session.chunks = (object(),)
        self.session._suggestion_words = Mock(return_value="words")
        config = Mock(suggestions=(), suggestion_templates=(("a", "b"),))
        rng = Random(1)
        with patch.object(self.session, "_behavior_config",
                          return_value=config), patch.object(
            rag, "project_type", return_value=config,
        ), patch.object(rag, "question_suggestions") as write:
            self.session.question_suggestions(rng=rng)
            self.session.question_suggestions()
        self.assertEqual([call.args[3] for call in write.call_args_list],
                         [rng, None])


if __name__ == "__main__":
    unittest.main()
