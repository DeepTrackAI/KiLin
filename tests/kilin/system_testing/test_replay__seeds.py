"""Verify that replays repeat recorded seeds and accept older references.

Real recorded engine histories are replayed with model-free fixtures. Every
question has to get the seed that was saved with the original answer, whatever
chose it then. A reference from before seeds stays valid, and the seeds that
its replay gets now are not reported as changed settings.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from configparser import ConfigParser
from hashlib import sha256
import json

from kilin._seeds import MAX_SEED, turn_seed
from kilin._trace_configuration import CONFIGURATION_EVENT
from kilin.conversation_format import conversation_state
from kilin.project import open_project
from kilin.system_testing._comparison_metrics import inference_comparison
from tests.kilin.system_testing._replay_support import (
    ReplayFixture, _snapshot,
)

_SEED_FIELDS = ("seed", "sampled_calls", "project_seed", "number")


def _turns(root):
    """Return every saved turn of a project, in the order of its chats."""
    return [turn for path in sorted(
        (root / "logs/traces").rglob("conversation_*.json")
    ) for turn in conversation_state(json.loads(
        path.read_text(encoding="utf-8")
    )).get("turns", [])]


class TestSeedReplay(ReplayFixture):

    def _record(self):
        """Record typed and calculated seeds in two chats."""
        self.fixture._ask("First")
        self.fixture._ask("Second", seed=MAX_SEED)
        self.engine.create_conversation()
        self.fixture._ask("Third")
        self.engine.close()

    def test_replay_uses_the_saved_seeds(self):
        self._record()
        project = open_project(self.experiment.workspace).profile.seed
        with self._model():
            result = self.experiment.replay(self.target)
        self.assertTrue(result.validation.valid, result.validation.issues)
        self.assertEqual(open_project(self.target).profile.seed, project)
        before = {turn["conversation_turn_uuid"]: turn["parameters"]["seed"]
                  for turn in _turns(self.experiment.workspace)}
        after = {turn["conversation_turn_uuid"]: turn["parameters"]["seed"]
                 for turn in _turns(self.target)}
        self.assertEqual(sorted(before.values()), sorted((
            turn_seed(project, chat=1, turn=1), MAX_SEED,
            turn_seed(project, chat=2, turn=1),
        )))
        self.assertEqual({new: before[old] for old, new in
                          result.turn_uuids.items()}, after)
        self.assertEqual([d for d in result.differences
                          if "seed" in d.field], [])
        with self._model():
            compared = self.experiment.compare(self.target)
        rows = [op["question"]["seed"] for op in compared.data["operations"]
                if "question" in op]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["original"] == row["replayed"]
                            for row in rows), rows)

    def test_changed_saved_seed_is_reported(self):
        """The recording and the saved answer have to agree."""

        self._record()
        path = next(path for path in (
            self.experiment.workspace / "logs/traces"
        ).glob("conversation_*.json") if str(MAX_SEED) in path.read_text(
            encoding="utf-8"))
        payload = json.loads(path.read_text(encoding="utf-8"))
        for node in self._nodes(payload):
            if node["event"]["event_type"] == "gui.question.saved" and (
                    node["details"]["seed"] == MAX_SEED):
                node["details"]["seed"] = 5
        path.write_text(json.dumps(payload), encoding="utf-8")
        report = self.experiment.validate()
        self.assertFalse(report.valid)
        self.assertIn("Recorded seed differs from the saved turn.",
                      [issue.message for issue in report.issues])

    @staticmethod
    def _nodes(payload):
        for session in payload["sessions"].values():
            yield from session.get("operations", {}).values()
            for turn in session.get("turns", {}).values():
                for stage in turn["stages"].values():
                    yield from stage["operations"].values()

    def _make_historical(self):
        """Take every trace of seeds and chat numbers out of a recording."""

        def clean(value):
            if isinstance(value, dict):
                return {key: clean(item) for key, item in value.items()
                        if key not in _SEED_FIELDS}
            return [clean(item) for item in value] if isinstance(
                value, list) else value

        root = self.experiment.workspace
        for path in (root / "logs/traces").glob("*.json"):
            payload = clean(json.loads(path.read_text(encoding="utf-8")))
            if path.name.startswith("conversation_"):
                # The saved hash covers the turns.
                state = conversation_state(payload)
                digest = sha256(json.dumps(
                    {key: state[key] for key in ("system_prompt", "turns")},
                    sort_keys=True, ensure_ascii=False,
                ).encode("utf-8")).hexdigest()
                state["checkpoint"]["conversation_sha256"] = digest
            path.write_text(json.dumps(payload), encoding="utf-8")
        parser = ConfigParser(interpolation=None)
        parser.read(root / "profile.ini", encoding="utf-8")
        self.assertTrue(parser.remove_option("generation", "seed"))
        with (root / "profile.ini").open("w", encoding="utf-8") as stream:
            parser.write(stream)

    def test_reference_from_before_seeds_stays_a_safety_net(self):
        self._record()
        self._make_historical()
        before = _snapshot(self.experiment.workspace)
        report = self.experiment.validate()
        self.assertTrue(report.valid, report.issues)
        self.assertNotIn("seed", next(
            event.details["profile"] for event in report.events
            if event.event_type == CONFIGURATION_EVENT
        ))
        with self._model():
            result = self.experiment.replay(self.target)
            compared = self.experiment.compare(self.target)
        self.assertEqual(len(result.turn_uuids), 3)
        # The replay is an ordinary new project with seeds.
        self.assertTrue(all(type(turn["parameters"]["seed"]) is int
                            for turn in _turns(self.target)))
        fields = [d.field for d in result.differences] + [
            d["field"] for op in compared.data["operations"]
            for d in op["settings_differences"]
        ]
        self.assertEqual([field for field in fields if "seed" in field], [])
        self.assertEqual(compared.data["alignment"]["status"], "complete")
        self.assertEqual(before, _snapshot(self.experiment.workspace))

    def test_unrecorded_seed_in_an_older_reference_is_rejected(self):
        self._record()
        self._make_historical()
        parser = ConfigParser(interpolation=None)
        path = self.experiment.workspace / "profile.ini"
        parser.read(path, encoding="utf-8")
        parser.set("generation", "seed", "5")
        with path.open("w", encoding="utf-8") as stream:
            parser.write(stream)
        self.assertIn(
            "Saved profile differs from the last recorded profile.",
            [issue.message for issue in self.experiment.validate().issues],
        )


class TestSeedOfComparedCalls(ReplayFixture):

    def _compare(self, original, replayed):
        def row(seed):
            generation = {
                "temperature": 0.7, "max_new_tokens": 10, "sampling": True,
                "cjk_blocking_requested": False, "cjk_tokens_blocked": False,
                "cjk_suppressed_token_count": 0,
                **({} if seed is None else {"seed": seed}),
            }
            return {
                "model_id": "m", "resolved_revision": "r", "backend": "mlx",
                "device": "metal", "thinking": False,
                "generation": generation, "resolved_generation": {},
                "chat_template": {"add_generation_prompt": True,
                                  "enable_thinking": False},
                "input_tokens": 3, "finish_reason": "stop",
            }
        equal = {"exact_equal": True}
        return inference_comparison(row(original), row(replayed), {
            "prompt": equal, "answer": equal,
        })

    def test_new_seed_of_an_older_call_is_no_changed_setting(self):
        result = self._compare(None, 5)
        self.assertTrue(result["settings_equal"])
        self.assertEqual(result["conditional_category"],
                         "nonzero_temperature")

    def test_other_or_missing_seed_is_a_changed_setting(self):
        self.assertTrue(self._compare(5, 5)["settings_equal"])
        self.assertFalse(self._compare(5, 6)["settings_equal"])
        self.assertFalse(self._compare(5, None)["settings_equal"])
