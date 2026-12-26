"""Validate, replay and compare which chats the user keeps out.

The switch of the project overview is a command of its own. Real engine
histories with it are replayed with model-free sessions. A recording is no
reference if the saved decisions are not those that it recorded.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
import json

from kilin.conversation_memory.remembered import RememberedStore
from kilin.project_overview import outline_project
from kilin.system_testing.batch import collect_issues
from kilin.system_testing.comparison import _state_pairs
from kilin.system_testing.transcripts import _describe_operations
from tests.kilin.system_testing._replay_support import ReplayFixture


class TestRememberedReplay(ReplayFixture):

    def setUp(self) -> None:
        super().setUp()
        self.root = self.experiment.workspace

    def _decide(self, chat, operation):
        """Use the switch of the overview for one chat."""
        self.engine.change_remembered({
            "project": str(self.root), "conversation_id": chat,
            "operation": operation, "request_id": 1,
            "revision": RememberedStore(self.root).load().revision})
        self.assertFalse(self.fixture.events[-1].get("error"))

    def _record(self):
        """Keep the first of two chats out, and change one's mind twice."""
        self.fixture._ask("First")
        first = self.engine.active_conversation.conversation_id
        self._decide(first, "keep_out")
        self._decide(first, "include")
        self.engine.create_conversation()
        self.fixture._ask("Second")
        self._decide(first, "keep_out")
        self.engine.close()
        return first

    def _tamper(self, **values):
        """Change what the project trace says about the saved decisions."""
        path = self.root / "logs/traces/project.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        nodes = [node for session in payload["sessions"].values()
                 for node in session.get("operations", {}).values()
                 if node["event"]["event_type"]
                 == "gui.conversation.remembered.saved"]
        self.assertEqual(len(nodes), 3)
        nodes[-1]["details"].update(values)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def _valid(self):
        report = self.experiment.validate()
        self.assertTrue(report.valid, report.issues)
        return report

    def _issues(self):
        report = self.experiment.validate()
        self.assertFalse(report.valid)
        return {issue.code for issue in report.issues}

    def test_decisions_are_replayed_for_the_corresponding_chat(self) -> None:
        first = self._record()
        report = self._valid()
        self.assertEqual([op.kind for op in report.operations], [
            "create_project", "ask", "remembered", "remembered",
            "create_conversation", "ask", "remembered", "close_project"])
        with self._model():
            result = self.experiment.replay(self.target)
            compared = self.experiment.compare(self.target)
        self.assertTrue(result.validation.valid, result.validation.issues)
        copy = result.conversation_ids[first]
        self.assertNotEqual(copy, first)
        self.assertEqual(
            RememberedStore(self.target).load().kept_out, {copy})
        for root, kept in ((self.root, first), (self.target, copy)):
            overview = outline_project(root)
            self.assertEqual(
                [chat.conversation_id for chat in overview.kept_out], [kept])
            self.assertEqual(len(overview.chats), 1)
        self.assertTrue(compared.complete, compared.data["alignment"])
        self.assertEqual(
            [item["kept_out_equal"]
             for item in compared.data["final_state"]["conversations"]],
            [True, True])
        self.assertIn("| kept\\_out\\_equal | 2 | 2 |", compared.markdown())
        # The words of the transcripts for what happened between questions.
        self.assertEqual(
            _describe_operations([op.kind for op in report.operations[2:5]]),
            "kept a chat out of the overview, or took it back in \u00d72; "
            "new chat")

    def test_other_decision_is_reported(self) -> None:
        self._record()
        with self._model():
            self.experiment.replay(self.target)
            data = deepcopy(self.experiment.compare(self.target).data)
        alignment = data["alignment"]
        data["replayed"]["conversations"][0]["kept_out"] ^= True
        data["final_state"] = _state_pairs(
            data["original"], data["replayed"],
            alignment["conversation_ids"], alignment["turn_uuids"])
        self.assertEqual(sorted(
            item["kept_out_equal"]
            for item in data["final_state"]["conversations"]), [False, True])
        self.assertEqual(
            [item["message"] for item in collect_issues(data, {})
             if item["code"] == "state.difference"], ["kept_out_equal"])

    def test_records_that_disagree_are_no_reference(self) -> None:
        self._record()
        self._valid()
        self._tamper(kept_out=[])
        self.assertIn("remembered.state", self._issues())

    def test_changed_file_is_no_reference(self) -> None:
        first = self._record()
        self._valid()
        store = RememberedStore(self.root)
        saved = store.path.read_bytes()
        store.keep_out(first, False)
        self.assertEqual(self._issues(), {"remembered.state"})
        store.path.write_text("{", encoding="utf-8")
        self.assertEqual(self._issues(), {"remembered.state"})
        store.path.unlink()
        self.assertEqual(self._issues(), {"remembered.state"})
        store.path.write_bytes(saved)
        self._valid()
