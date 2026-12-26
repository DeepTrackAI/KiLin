"""Verify how the desktop engine sets, records and shows seeds.

The engine gets seeds as text from the page. It hands a typed one to the core,
saves the project's, and records the seed that an answer was made with, so
that a replay can use it again.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from unittest.mock import patch

from kilin._seeds import MAX_SEED, turn_seed
from kilin.gui.engine import _turn_payloads
from kilin.project import open_project
from kilin.rag import ConversationTurn
from tests.kilin.gui._engine_support import EngineRecordingFixture, _nodes


class TestEngineSeeds(EngineRecordingFixture):
    """Typed, saved and recorded seeds of a real project."""

    def _seed(self):
        return open_project(self.workspace).profile.seed

    def _question_events(self, kind):
        path = self.engine.conversation_store.state_path(
            self.engine.active_conversation
        )
        self.engine.close()
        return [node["details"] for node in sorted(
            _nodes(path), key=lambda node: node["event"]["sequence"],
        ) if node["event"]["event_type"] == kind]

    def test_creation_draws_and_records_the_project_seed(self) -> None:
        creation = self.project_details("gui.project.creation.settings")[0]
        self.assertIsInstance(self._seed(), int)
        self.assertEqual(creation["project_seed"], self._seed())
        # Nobody chose it, so it is no explicit setting.
        self.assertEqual(creation["explicit_settings"], {})
        self.assertEqual(self.events[-1]["seed"], str(self._seed()))

    def test_typed_seed_of_a_new_project(self) -> None:
        self.engine.close()
        root = self.root / "typed"
        self.engine.open_project([], "writing", str(root), settings={
            "seed": str(MAX_SEED),
        })
        self.assertEqual(self.events[-1]["event"], "opened", self.events)
        self.assertEqual(open_project(root).profile.seed, MAX_SEED)
        self.assertEqual(self.events[-1]["seed"], str(MAX_SEED))
        self.traces = root / "logs" / "traces"
        creation = self.project_details("gui.project.creation.settings")[0]
        self.assertEqual(creation["explicit_settings"],
                         {"seed": str(MAX_SEED)})
        self.assertEqual(creation["project_seed"], MAX_SEED)

    def test_recorded_seed_of_a_replay_is_no_explicit_setting(self) -> None:
        self.engine.close()
        root = self.root / "replayed"
        self.engine.open_project([], "writing", str(root), settings={
            "_recorded_seed": 5, "temperature": 0.5,
        })
        self.traces = root / "logs" / "traces"
        creation = self.project_details("gui.project.creation.settings")[0]
        self.assertEqual(open_project(root).profile.seed, 5)
        self.assertEqual(creation["requested_settings"],
                         {"temperature": 0.5})
        self.assertEqual(creation["explicit_settings"], {"temperature": 0.5})

    def test_invalid_typed_seed_creates_no_project(self) -> None:
        root = self.root / "invalid"
        self.engine.open_project([], "writing", str(root), settings={
            "seed": "seven",
        })
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertIn("whole number", self.events[-1]["message"])
        self.assertFalse(root.exists())
        # The open project stays open.
        self.assertIsNotNone(self.engine.session)

    def test_question_without_a_seed_gets_the_calculated_one(self) -> None:
        first, second = self._ask("First"), self._ask("Second")
        project = self._seed()
        self.assertEqual(
            [turn.parameters["seed"] for turn in (first, second)],
            [turn_seed(project, chat=1, turn=n) for n in (1, 2)],
        )
        self.engine.create_conversation()
        third = self._ask("Third")
        self.assertEqual(third.parameters["seed"],
                         turn_seed(project, chat=2, turn=1))
        self.engine.create_conversation(branch=True, turn_count=1)
        fourth = self._ask("Fourth")
        self.assertEqual(fourth.parameters["seed"],
                         turn_seed(project, chat=3, turn=2))
        # Not the inherited turn, which keeps the seed it was made with.
        self.assertEqual(self.engine.session.turns[0].parameters["seed"],
                         third.parameters["seed"])

    def test_typed_seed_of_a_question(self) -> None:
        settings = {"_title_question": "Second", "_seed": "77"}
        with patch.object(
            type(self.engine.session), "ask", autospec=True,
            side_effect=type(self.engine.session).ask,
        ) as core:
            self._ask("First")
            self._ask("Second", generation_settings=settings)
            self._ask("Third", seed=MAX_SEED)
        self.assertNotIn("seed", core.call_args_list[0].kwargs)
        self.assertEqual([call.kwargs["seed"]
                          for call in core.call_args_list[1:]],
                         [77, MAX_SEED])
        turns = self.engine.session.turns
        self.assertEqual([turn.parameters["seed"] for turn in turns[1:]],
                         [77, MAX_SEED])
        # The caller's settings are not changed.
        self.assertIn("_seed", settings)

    def test_recording_has_the_typed_and_the_used_seed(self) -> None:
        self._ask("First")
        self._ask("Second", generation_settings={"_seed": " 77 "})
        used = [turn.parameters["seed"] for turn in self.engine.session.turns]
        path = self.engine.conversation_store.state_path(
            self.engine.active_conversation
        )
        self.engine.close()
        nodes = sorted(_nodes(path), key=lambda n: n["event"]["sequence"])

        def details(kind):
            return [node["details"] for node in nodes
                    if node["event"]["event_type"] == kind]

        requests = details("gui.question.request.started")
        self.assertEqual([item["seed"] for item in requests], [None, 77])
        self.assertNotIn("_seed", requests[1]["generation_settings"])
        self.assertEqual([item["seed"] for item in
                          details("gui.question.saved")], used)
        self.assertEqual([item["source"] for item in
                          details("turn.seed.resolved")],
                         ["calculated", "set"])

    def test_invalid_question_seed_is_reported(self) -> None:
        self.engine.ask("Question", generation_settings={"_seed": "1.5"})
        self.assertEqual(self.events[-1]["event"], "error")
        self.assertIn("whole number", self.events[-1]["message"])
        self.assertEqual(self.engine.session.turns, [])

    def test_settings_save_a_typed_or_a_new_seed(self) -> None:
        self.engine.save_answer_settings({"seed": str(MAX_SEED)})
        self.assertEqual(self.events[-1]["event"], "answer_settings_saved")
        self.assertEqual(self.events[-1]["seed"], str(MAX_SEED))
        self.assertEqual(self._seed(), MAX_SEED)
        with patch("kilin.gui.engine.new_seed", return_value=77):
            self.engine.save_answer_settings({"seed": ""})
        self.assertEqual(self.events[-1]["seed"], "77")
        self.assertEqual(self._seed(), 77)
        turn = self._ask("Question")
        self.assertEqual(turn.parameters["seed"],
                         turn_seed(77, chat=1, turn=1))
        self.engine.save_answer_settings(
            {"seed": "seven"}, 1, str(self.workspace),
        )
        self.assertEqual(self.events[-1]["event"], "answer_settings_failed")
        self.assertEqual(self.events[-1]["seed"], "77")

    def test_older_project_gets_a_seed_with_its_first_question(self) -> None:
        self.engine.close()
        profile = self.workspace / "profile.ini"
        text = profile.read_text(encoding="utf-8")
        profile.write_text("\n".join(
            line for line in text.splitlines()
            if not line.startswith("seed = ")
        ) + "\n", encoding="utf-8")
        self.assertIsNone(self._seed())
        self.engine.resume_project(str(self.workspace))
        self.assertIsNone(self.events[-1]["seed"])
        # Looking at a project leaves it as it was.
        self.assertIsNone(self._seed())
        with patch("kilin.gui.engine.new_seed", return_value=77):
            turn = self._ask("Question")
        self.assertEqual(self._seed(), 77)
        self.assertEqual(turn.parameters["seed"],
                         turn_seed(77, chat=1, turn=1))


class TestShownSeed(EngineRecordingFixture):
    """The page shows a seed only if another one could change the answer."""

    def test_only_a_seed_with_an_effect_is_sent(self) -> None:
        for parameters, shown in (
            ({"seed": MAX_SEED, "sampled_calls": 2}, str(MAX_SEED)),
            ({"seed": 0, "sampled_calls": 1}, "0"),
            ({"seed": 5, "sampled_calls": 0, "random_choices": True}, "5"),
            ({"seed": 5, "sampled_calls": 0, "random_choices": False}, None),
            ({"seed": 5, "sampled_calls": 0}, None),
            ({"seed": 5}, None), ({}, None),
        ):
            with self.subTest(parameters=parameters):
                turn = ConversationTurn("t", "Q", "A", (), parameters)
                payload = _turn_payloads([turn])[0]
                self.assertEqual(payload["seed"], shown)
                self.assertEqual(payload["parameters"], parameters)

    def test_settings_event_sends_the_seed_as_text(self) -> None:
        self.engine.save_answer_settings({"seed": MAX_SEED})
        self.engine.settings("writing", str(self.workspace))
        event = json.loads(json.dumps(self.events[-1]))
        self.assertEqual(event["event"], "settings")
        self.assertEqual(event["profile"]["seed"], str(MAX_SEED))
        self.engine.settings("writing", "")
        self.assertIsNone(self.events[-1]["profile"]["seed"])
