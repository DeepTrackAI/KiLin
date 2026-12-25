"""Validate, replay and compare what KíLín remembers.

Entries come from messages and from clicks, and the switch of the project
overview is a command of its own. Real engine histories with them are replayed
with model-free sessions. A recording is no reference if what is saved is not
what it recorded.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
import json
from unittest.mock import patch

from kilin.conversation_memory.remembered import RememberedStore
from kilin.project_overview import outline_project
from kilin.system_testing import InvalidRecordingError, questions
from kilin.system_testing.batch import collect_issues
from kilin.system_testing.comparison import _state_pairs
from kilin.system_testing.transcripts import (
    _describe_operations, _remembered_cell,
)
from kilin.to_remember import Entry
from tests.kilin.system_testing._replay_support import ReplayFixture


class RememberedFixture(ReplayFixture):
    """Change what KíLín remembers in a recorded workspace."""

    def setUp(self) -> None:
        super().setUp()
        self.root = self.experiment.workspace

    def _decide(self, chat, operation, **message):
        """Use the switch of the overview, or a button of an entry."""
        self.engine.change_remembered({
            "project": str(self.root), "conversation_id": chat,
            "operation": operation, "request_id": 1, **message,
            "revision": RememberedStore(self.root).load().revision})
        self.assertFalse(self.fixture.events[-1].get("error"),
                         self.fixture.events[-1])

    def _valid(self):
        report = self.experiment.validate()
        self.assertTrue(report.valid, report.issues)
        return report

    def _issues(self):
        report = self.experiment.validate()
        self.assertFalse(report.valid)
        return {issue.code for issue in report.issues}


class TestRememberedReplay(RememberedFixture):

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
        self.assertEqual([op.get("operation") for op in compared.data[
            "original"]["operations"] if op["kind"] == "remembered"],
            ["keep_out", "include", "keep_out"])
        self.assertEqual(_describe_operations([
            "remembered:keep_out", "remembered:include",
            "create_conversation", "remembered"]),
            "kept a chat out of the overview; took a chat back into the "
            "overview; new chat; kept a chat out of the overview, or took it "
            "back in")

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


_KEEP = "Remember that the samples are kept at 4 °C."
_BOTH = "Use metres from now on. We agreed on two lasers."
_AGAIN = "For this project, call the laser Vega. Which filter fits it?"


class TestRememberedEntriesReplay(RememberedFixture):

    def _button(self, operation, turn, role="user", number=None):
        """Click a button of a message in the active chat."""
        self._decide(self.engine.active_conversation.conversation_id,
                     operation, turn_uuid=turn.conversation_turn_uuid,
                     role=role, number=number)

    def _record(self):
        """Ask, click every button, regenerate, branch and delete a chat."""
        ask, engine, button = self.fixture._ask, self.engine, self._button
        first = ask("First")
        chat = engine.active_conversation.conversation_id
        kept, both = ask(_KEEP), ask(_BOTH)
        button("for_project", kept, number=1)
        button("forget", both, number=1)
        button("remember", first, "assistant")
        # Its own sentence, chosen again after it was removed.
        button("forget", first, "assistant")
        button("remember", first)
        ask(_AGAIN)
        self.fixture._regenerate(generation_settings={"temperature": 0.9})
        engine.create_conversation(branch=True, turn_count=3)
        # "Answer this instead" removes the entry and asks as a new turn.
        button("forget", kept)
        ask(_KEEP, generation_settings={
            "temperature": 0.5, "thinking": False, "max_new_tokens": None,
            "_title_question": _KEEP, "_from_documents": True})
        button("remember", first, "assistant")
        engine.delete_conversation(chat)
        engine.create_conversation()
        ask("Last")
        engine.close()
        return first, kept, both

    def _saved(self, root=None):
        return [(entry.text, entry.role, entry.number, entry.project)
                for entry in RememberedStore(
                    root or self.root).load().entries]

    def _replayed(self):
        with self._model():
            result = self.experiment.replay(self.target)
            compared = self.experiment.compare(self.target)
        self.assertTrue(result.validation.valid, result.validation.issues)
        return result, compared

    def _change(self, kind, change):
        """Change the first saved event of one kind, and return its file."""
        # The trace of a deleted chat is in another folder.
        for path in sorted((self.root / "logs").rglob("*.json")):
            original = path.read_bytes()
            payload = json.loads(original)
            groups = [group for session in payload.get("sessions", {}).values()
                      for group in (session.get("operations", {}), *(
                          stage["operations"]
                          for turn in session.get("turns", {}).values()
                          for stage in turn["stages"].values()))]
            node = next((node for group in groups for node in group.values()
                         if node["event"]["event_type"] == kind), None)
            if node is not None:
                change(node["details"])
                path.write_text(json.dumps(payload), encoding="utf-8")
                return path, original
        self.fail(f"No {kind}.")

    def test_entries_are_replayed_for_the_corresponding_messages(self):
        first, kept, both = self._record()
        report = self._valid()
        self.assertEqual([op.request["operation"] for op in report.operations
                          if op.kind == "remembered"], [
            "for_project", "forget", "remember", "forget", "remember",
            "forget", "remember"])
        # An entry of the project outlives its chat, and nothing is lost.
        self.assertEqual(self._saved(), [
            ("We agreed on two lasers.", "user", 2, False),
            ("First", "user", 1, False),
            ("For this project, call the laser Vega.", "user", 1, True),
            ("Summary", "assistant", 1, False)])
        result, compared = self._replayed()
        # The replayed answer has another sentence to remember.
        self.assertEqual(self._saved(self.target), [
            *self._saved()[:3], ("New", "assistant", 1, False)])
        turns = [entry.turn_uuid for entry in RememberedStore(
            self.target).load().entries]
        self.assertEqual(turns[:2], [
            result.turn_uuids[turn.conversation_turn_uuid]
            for turn in (both, first)])
        self.assertNotIn(kept.conversation_turn_uuid, turns)
        self.assertTrue(compared.complete, compared.data["alignment"])
        self.assertEqual([
            (item["remembered_equal"], item["kept_out_equal"])
            for item in compared.data["final_state"]["conversations"]],
            [(True, True)] * 3)
        self.assertIn("| remembered\\_equal | 3 | 3 |", compared.markdown())
        told = [row["question"]["remembered"] for row in
                compared.data["operations"] if "question" in row]
        self.assertTrue(all(item["equal"] for item in told))
        self.assertEqual([item["original"] and sorted(item["original"])
                          for item in told], [
            None, ["made"], ["made"], ["given", "made"],
            ["given", "made"], ["given"], ["given"]])

    def test_every_question_finds_what_held_then(self):
        self._record()
        self._valid()
        found = {}
        restore = questions._restore_remembered

        def noted(reference, op, copy):
            restore(reference, op, copy)
            found[op.start_sequence] = [
                (text, project) for text, _, _, project in self._saved(copy)]

        with self._model(), patch.object(
                questions, "_restore_remembered", noted):
            outcomes = self.experiment.repeat_questions()
        self.assertEqual([(outcome.status, outcome.reason)
                          for outcome in outcomes], [("same", None)] * 7)
        metres = ("Use metres from now on.", False)
        lasers = ("We agreed on two lasers.", False)
        kept, question = (_KEEP, True), ("First", False)
        vega = ("For this project, call the laser Vega.", True)
        self.assertEqual(list(found.values()), [
            [], [], [(_KEEP, False)],
            [lasers, kept, question],
            [lasers, kept, question, vega],
            [lasers, question, vega],
            [lasers, question, vega, ("Summary", False)]])
        self.assertNotIn(metres, found[max(found)])

    def test_words_that_are_not_found_again_stop_a_question(self):
        self._record()
        with self._model(), patch.object(
                questions, "words_to_remember",
                return_value=(Entry("Other words"),)):
            # The words of the removed entry come from its message.
            outcome = self.experiment.repeat_question(4)
            self.assertEqual(outcome.status, "same")
            store = RememberedStore(self.root)
            content = store.path.read_text(encoding="utf-8")
            store.path.write_text(content.replace("two lasers", "six lasers"),
                                  encoding="utf-8")
            with self.assertRaises(InvalidRecordingError):
                self.experiment.repeat_question(4)

    def test_records_that_disagree_are_no_reference(self):
        turn = self.fixture._ask(_KEEP)
        self._button("for_project", turn, number=1)
        self.engine.close()
        self._valid()
        saved, said = ("gui.conversation.remembered.saved",
                       "turn.to_remember.saved")
        for kind, values in (
                (saved, {"entries": []}), (saved, {"entries": None}),
                (saved, {"entries": [{"number": 1, "project": False}]}),
                (saved, {"number": 2}), (saved, {"role": "assistant"}),
                (saved, {"turn_uuid": None}), (saved, {"revision": "other"}),
                (saved, {"kept_out": ["other"]}), (said, {"entries": 2}),
                (said, {"remembered_revision": "other"}),
                (said, {"remembered_revision": None})):
            with self.subTest(kind=kind, values=values):
                path, original = self._change(
                    kind, lambda details, new=values: details.update(new))
                self.assertTrue(self._issues())
                path.write_bytes(original)
        self._valid()

    def test_changed_entry_is_no_reference(self):
        self._record()
        store = RememberedStore(self.root)
        saved = store.path.read_bytes()
        content = saved.decode("utf-8")
        for old, new in (("two lasers", "six lasers"),
                         ('"project": true', '"project": false'),
                         ('"number": 2', '"number": 1')):
            with self.subTest(new=new):
                self.assertIn(old, content)
                store.path.write_text(content.replace(old, new, 1),
                                      encoding="utf-8")
                self.assertEqual(self._issues(), {"remembered.state"})
        # The revision belongs to the bytes, so the line ends have to stay.
        store.path.write_bytes(saved)
        self._valid()

    def test_other_entries_are_reported(self):
        self._record()
        data = deepcopy(self._replayed()[1].data)
        alignment = data["alignment"]
        self.assertFalse([item for item in collect_issues(data, {})
                          if item["code"] in ("state.difference",
                                              "remembered.difference")])
        chat = next(item for item in data["replayed"]["conversations"]
                    if len(item["remembered"]) == 4)
        chat["remembered"][0]["text"] = "We agreed on six lasers."
        data["final_state"] = _state_pairs(
            data["original"], data["replayed"],
            alignment["conversation_ids"], alignment["turn_uuids"])
        next(row["question"] for row in reversed(data["operations"])
             if "question" in row)["remembered"]["equal"] = False
        self.assertEqual(sorted(
            (item["code"], item["severity"], item["message"])
            for item in collect_issues(data, {})
            if item["code"] in ("state.difference",
                                "remembered.difference")), [
            ("remembered.difference", "review",
             "KíLín was given other things to remember."),
            ("state.difference", "review", "remembered_equal")])

    def test_transcripts_tell_what_was_remembered(self):
        self.assertEqual(_describe_operations([
            "remembered:remember", "remembered:for_project",
            "remembered:forget", "remembered:forget"]),
            "made KíLín remember a message; let something remembered hold "
            "in the whole project; removed something that KíLín remembered "
            "\u00d72")
        self.assertEqual(_remembered_cell({
            "made": [{"text": "Use metres.", "project": True}],
            "given": ["Two | lasers", "Use metres."],
            "shown": ["Two | lasers"], "uncited": 2}),
            "remembered now: \u201cUse metres.\u201d (whole project)<br>"
            "given: \u201cTwo \\| lasers\u201d; \u201cUse metres.\u201d<br>"
            "shown below the answer: \u201cTwo \\| lasers\u201d<br>"
            "citations removed: 2")
        self.assertEqual(_remembered_cell({}), "")
