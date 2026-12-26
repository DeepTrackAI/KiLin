"""Verify that replays repeat recorded seeds.

Real recorded engine histories are replayed with model-free fixtures. Every
question has to get the seed that was saved with the original answer, whatever
chose it then.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
import unittest

from kilin._seeds import MAX_SEED, turn_seed
from kilin.conversation_format import conversation_state
from kilin.project import open_project
from tests.kilin.system_testing._replay_support import ReplayFixture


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


if __name__ == "__main__":
    unittest.main()
