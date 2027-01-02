"""Validate, replay, compare and repeat regenerated answers.

A regenerated answer is recorded as a command of its own. Real engine histories
with such commands are replayed with model-free sessions. The new answer has to
replace the corresponding one, keep the marks of its question, and get the
recorded seed and settings, also if a changed KíLín finds that the answer could
not differ. Recordings in which these records disagree are no references.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import asdict
import json
from unittest.mock import patch

from kilin import rag
from kilin.conversation_format import conversation_state
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.regeneration import REPLACES_FIELD
from kilin.system_testing.transcripts import render_transcript
from tests.kilin.system_testing._replay_support import (
    ReplayFixture, _snapshot,
)


class TestRegenerationReplay(ReplayFixture):

    def _mark(self, turn, **marks):
        """Mark the question of a turn in the active chat."""
        engine = self.engine
        root = engine.session.project.root
        engine.save_message_feedback({
            "project": str(root), "role": "user", "request_id": 1,
            "conversation_id": engine.active_conversation.conversation_id,
            "turn_uuid": turn.conversation_turn_uuid,
            "revision": FeedbackStore(root).load().revision, **marks})
        self.assertFalse(self.fixture.events[-1].get("error"))

    def _record(self):
        """Record two new answers to one question, one after the other."""
        self.fixture._ask("First")
        second = self.fixture._ask("Second")
        self._mark(second, saved=True, reaction="liked")
        third = self.fixture._regenerate(generation_settings={
            "temperature": 0.9}, seed=77)
        fourth = self.fixture._regenerate(generation_settings={
            "temperature": 0.4}, effort={"model": 4, "search_depth": 1})
        fifth = self.fixture._ask("Third")
        self.engine.close()
        return second, third, fourth, fifth

    def _state(self, root):
        """Return the turns of the only chat of a workspace."""
        path, = (root / "logs/traces").glob("conversation_*.json")
        return conversation_state(json.loads(
            path.read_text(encoding="utf-8")))["turns"]

    def _change(self, kind, **values):
        """Change the details of all recorded events of one kind."""
        path, = (self.experiment.workspace / "logs/traces").glob(
            "conversation_*.json")
        payload = json.loads(path.read_text(encoding="utf-8"))

        groups = [group for session in payload["sessions"].values()
                  for group in (session.get("operations", {}), *(
                      stage["operations"]
                      for turn in session.get("turns", {}).values()
                      for stage in turn["stages"].values()))]
        found = [node for group in groups for node in group.values()
                 if node["event"]["event_type"] == kind]
        self.assertTrue(found)
        for node in found:
            node["details"].update(values)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_regenerate_is_a_command_of_its_own(self):
        second, third, fourth, _ = self._record()
        report = self.experiment.validate()
        self.assertTrue(report.valid, report.issues)
        self.assertEqual([op.kind for op in report.operations], [
            "create_project", "ask", "ask", "feedback", "regenerate",
            "regenerate", "ask", "close_project"])
        commands = [op for op in report.operations if op.kind == "regenerate"]
        self.assertEqual([op.request["replaces_turn_uuid"]
                          for op in commands],
                         [second.conversation_turn_uuid,
                          third.conversation_turn_uuid])
        self.assertEqual({op.status for op in commands}, {"completed"})
        self.assertEqual(fourth.parameters[REPLACES_FIELD],
                         third.conversation_turn_uuid)

    def test_replayed_answer_replaces_the_corresponding_one(self):
        self._record()
        before = _snapshot(self.experiment.workspace)
        with self._model():
            result = self.experiment.replay(self.target)
            compared = self.experiment.compare(self.target)
        self.assertTrue(result.validation.valid, result.validation.issues)
        old = self._state(self.experiment.workspace)
        new = self._state(self.target)
        mapped = {turn["conversation_turn_uuid"]: copy[
            "conversation_turn_uuid"] for turn, copy in zip(old, new)}
        self.assertEqual(result.turn_uuids, mapped)
        for turn, copy in zip(old, new):
            with self.subTest(question=turn["question"]):
                self.assertEqual(
                    mapped.get(turn["parameters"].get(REPLACES_FIELD)),
                    copy["parameters"].get(REPLACES_FIELD))
                for key in ("seed", "temperature", "chat_model",
                            "retrieval_count"):
                    self.assertEqual(turn["parameters"][key],
                                     copy["parameters"][key])
        # The marks of the question are at its last version in both.
        marks = {root: {uuid: asdict(rating) for uuid, roles in FeedbackStore(
            root).load().entries.items() for rating in roles.values()}
            for root in (self.experiment.workspace, self.target)}
        self.assertEqual(len(marks[self.target]), 3)
        self.assertEqual({mapped[uuid]: rating for uuid, rating in marks[
            self.experiment.workspace].items()}, marks[self.target])
        rows = [op["regeneration"] for op in compared.data["operations"]
                if op["kind"] == "regenerate"]
        self.assertEqual([row["equal"] for row in rows], [True, True])
        self.assertEqual([[change["setting"] for change in row["original"][
            "changed_settings"]] for row in rows], [
                ["temperature"],
                ["chat_model", "retrieval_count", "temperature"]])
        self.assertTrue(all(row["original"]["question_marks"]["saved"]
                            for row in rows))
        self.assertEqual(before, _snapshot(self.experiment.workspace))

    def test_replay_repeats_an_answer_that_could_not_differ_now(self):
        """A changed KíLín must not stop the replay with its own check."""

        chat = self.engine.session.chat_session
        chat.sampled_calls = 1
        self.fixture._ask("First")
        self.fixture._regenerate()
        self.engine.close()
        activate = self.fixture._activate

        def calm(*args, **kwargs):
            session = activate(*args, **kwargs)
            session.chat_session.sampled_calls = 0
            return session

        with self._model(), patch("kilin.gui.engine.RAGSession", calm):
            result = self.experiment.replay(self.target)
            compared = self.experiment.compare(self.target)
        self.assertEqual(result.operation_count, 4)
        row = next(op for op in compared.data["operations"]
                   if op["kind"] == "regenerate")["regeneration"]
        self.assertEqual((row["original"]["random"],
                          row["replayed"]["random"], row["equal"]),
                         (True, False, False))

    def test_first_difference_can_be_the_reason(self):
        self.engine.session.chat_session.sampled_calls = 1
        self.fixture._ask("First")
        self.fixture._regenerate()
        self.engine.close()
        with self._model():
            self.experiment.replay(self.target)
            compared = self.experiment.compare(self.target)
        divergence = compared.data["first_divergence"]["first"]
        self.assertEqual((divergence["stage"], divergence["category"]),
                         ("turn.regeneration.started", "regeneration"))

    def test_every_answer_can_be_repeated_by_itself(self):
        self._record()
        found = {}
        with self._model():
            model = rag.RAGSession.ask

            def ask(session, question, **options):
                found[len(session.turns)] = (
                    question, options.get("replaces"), options.get("seed"),
                    sorted((uuid, rating.saved) for uuid, roles in (
                        FeedbackStore(session.project.root).load()
                        .entries.items()) for rating in roles.values()))
                return model(session, question, **options)

            with patch.object(rag.RAGSession, "ask", ask):
                outcomes = self.experiment.repeat_questions()
        self.assertEqual([(item.number, item.question, item.status,
                           item.first_difference) for item in outcomes], [
            (1, "First", "same", None), (2, "Second", "same", None),
            (3, "Second", "same", None), (4, "Second", "same", None),
            (5, "Third", "same", None)])
        turns = self._state(self.experiment.workspace)
        uuids = [turn["conversation_turn_uuid"] for turn in turns]
        seeds = [turn["parameters"]["seed"] for turn in turns]
        self.assertEqual(seeds[2], 77)
        self.assertEqual(found, {
            0: ("First", None, seeds[0], []),
            1: ("Second", None, seeds[1], []),
            2: ("Second", uuids[1], seeds[2], [(uuids[1], True)]),
            3: ("Second", uuids[2], seeds[3],
                sorted([(uuids[1], True), (uuids[2], True)])),
            4: ("Third", None, seeds[4],
                sorted((uuid, True) for uuid in uuids[1:4])),
        })

    def test_transcript_shows_every_version(self):
        self._record()
        page = render_transcript(self.experiment.workspace)
        sections = page.split("\n### ")[1:]
        self.assertEqual([section.split("\n")[0] for section in sections],
                         [f"Turn {n} · Q0{n}" for n in range(1, 6)])
        notes = [next((line for line in section.split("\n")
                       if "eplace" in line), None) for section in sections]
        self.assertEqual(notes, [
            None, "*Replaced by Turn 3 · Q03.*",
            "*Regenerated answer, replaces Turn 2 · Q02. "
            "Replaced by Turn 4 · Q04.*",
            "*Regenerated answer, replaces Turn 3 · Q03.*", None])

    def test_records_that_disagree_are_no_reference(self):
        second = self._record()[0]
        path, = (self.experiment.workspace / "logs/traces").glob(
            "conversation_*.json")
        saved = path.read_text(encoding="utf-8")
        marks = {"saved": False, "reaction": None, "excluded": False}
        unclear = "The replaced answer is not recorded consistently."
        disagree = "Regeneration records disagree with the saved turn."
        for kind, values, message in (
            ("turn.started", {REPLACES_FIELD: "0" * 32}, unclear),
            ("gui.answer.regenerate.started",
             {"replaces_turn_uuid": second.conversation_turn_uuid}, unclear),
            ("turn.regeneration.started", {"replaced_turn_number": 1},
             disagree),
            ("turn.regeneration.started", {"seed": 5}, disagree),
            ("turn.regeneration.completed",
             {"conversation_turn_uuid": "0" * 32}, disagree),
            ("turn.regeneration.completed", {"question_marks": marks},
             "The marks of the question were not kept."),
        ):
            with self.subTest(kind=kind, values=values):
                path.write_text(saved, encoding="utf-8")
                self._change(kind, **values)
                report = self.experiment.validate()
                self.assertFalse(report.valid)
                self.assertIn(message, [
                    issue.message for issue in report.issues])
        path.write_text(saved, encoding="utf-8")
        self.assertTrue(self.experiment.validate().valid)

    def test_failed_attempts_are_no_reference(self):
        self.engine.session.chat_session.sampled_calls = 0
        turn = self.fixture._ask("First")
        self.engine.regenerate(turn.conversation_turn_uuid)
        self.fixture.events.clear()
        self._mark(turn, saved=True, reaction="neutral")
        with patch.object(FeedbackStore, "update",
                          side_effect=OSError("not writable")):
            self.fixture._regenerate(check=False)
        self.engine.close()
        report = self.experiment.validate()
        self.assertFalse(report.valid)
        messages = [issue.message for issue in report.issues]
        for kind in ("turn.regeneration.refused",
                     "turn.regeneration.marks_failed"):
            with self.subTest(kind=kind):
                self.assertIn(f"{kind}.", messages)
