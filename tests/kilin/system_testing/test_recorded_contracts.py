"""Verify what must hold for recorded answers, without models.

Small results of tools and a recorded workspace stand for an experiment. What
is wrong whatever a model writes has to stop, and what a model did not do has
to stay visible.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.conversation_memory.feedback import FeedbackStore
from kilin.system_testing.recorded_contracts import (
    AnswerRules, check_memory, check_recorded_contracts, check_replays,
    check_report_result,
)
from tests.kilin.system_testing._replay_support import ReplayFixture


class TestMemory(unittest.TestCase):

    def test_turns_are_counted_and_not_messages(self):
        hits = [{"turn_uuid": str(number), "role": role, "origins": [1],
                 "label": f"M{number}-{role}"} for number in range(4)
                for role in ("assistant", "user")]
        data = {"selected_memories": hits, "memory_hit_count": 8,
                "memory_turn_count": 4}
        self.assertTrue(check_memory(data, set(), set()))
        for excluded, disliked in ((({("1", "assistant")}), set()),
                                   (set(), {("3", "assistant")})):
            with self.assertRaisesRegex(RuntimeError, "selected"):
                check_memory(data, excluded, disliked)
        data["memory_turn_count"] = 8
        with self.assertRaisesRegex(RuntimeError, "selected"):
            check_memory(data, set(), set())

    def test_trace_without_this_information_shows_nothing(self):
        self.assertFalse(check_memory({}, set(), set()))
        self.assertFalse(check_memory({
            "selected_memories": [], "memory_hit_count": 0,
            "memory_turn_count": 0}, set(), set()))


class TestReportResult(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "outputs").mkdir()
        self.report = self.root / "outputs" / "draft.md"
        self.report.write_text(
            "# Draft\n\n*Validation warning: saved with user approval.*\n\n"
            "- Synthetic warning\n", encoding="utf-8")
        self.result = {
            "name": "generate_paper_summary", "status": "partial",
            "reason": "report_validation", "valid": False,
            "validation_override": True, "problems": ["Synthetic warning"],
            "saved": "outputs/draft.md"}

    def _check(self, **changes):
        return check_report_result({**self.result, **changes}, self.root,
                                   "Q07", set(), expect_warning=True)

    def test_report_with_warnings_is_kept_and_reviewed(self):
        notes = self._check()
        self.assertTrue(notes[0].startswith("REVIEW:"))
        self.assertIn("approved warnings preserved", notes[1])

    def test_contradicting_results_are_refused(self):
        for changes in ({"status": "complete"}, {"valid": True},
                        {"reason": "item_completion"}, {"problems": []},
                        {"saved": "outputs/missing.md"}):
            with self.subTest(changes=changes):
                with self.assertRaises(RuntimeError):
                    self._check(**changes)
        with self.assertRaisesRegex(RuntimeError, "invalid report marked"):
            self._check(status="complete", validation_override=False)

    def test_warnings_must_stand_in_the_report(self):
        self.report.write_text("# Draft without warning", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "concealed warnings"):
            self._check()

    def test_complete_report_does_not_show_that_warnings_were_tested(self):
        notes = self._check(valid=True, status="complete",
                            validation_override=False)
        self.assertEqual(notes, [
            "REVIEW: Q07: approval route not exercised.",
            "Q07: validated report artifact present."])

    def test_two_reports_need_two_files(self):
        seen, result = set(), {
            **self.result, "valid": True, "status": "complete",
            "validation_override": False}
        check_report_result(result, self.root, "Q01", seen)
        with self.assertRaisesRegex(RuntimeError, "reused report path"):
            check_report_result(result, self.root, "Q02", seen)
        with self.assertRaisesRegex(RuntimeError, "missing/unsafe report"):
            check_report_result({**result, "saved": "../draft.md"},
                                self.root, "Q03", seen)

    def test_other_tools_are_no_report(self):
        self.assertEqual(
            check_report_result({"name": "find_fact"}, self.root, "Q01",
                                set()),
            ["REVIEW: Q01: report route not exercised."])


class TestRecordedAnswers(ReplayFixture):

    def setUp(self):
        super().setUp()
        for question in ("First", "Second"):
            self.fixture._ask(question)
        self.engine.close()
        self.root = self.experiment.workspace

    def _check(self, rules, **options):
        return check_recorded_contracts(
            "demo", rules, self.experiment.validate(), self.root, **options)

    def test_experiment_without_rules_is_not_checked(self):
        self.assertEqual(self._check(None), {
            "experiment": "demo", "status": "not_run", "notes": [],
            "error": None})

    def test_rules_are_applied_to_every_answer(self):
        seen = []

        def check(number, turn):
            seen.append((number, turn["question"]))
            return ["REVIEW: second"] if number == 2 else []

        row = self._check(AnswerRules(evidence=False, check=check))
        self.assertEqual((row["status"], row["notes"], row["error"]),
                         ("review", ["REVIEW: second"], None))
        self.assertEqual(seen, [(1, "First"), (2, "Second")])
        self.assertEqual(self._check(AnswerRules())["status"], "verified")

    def test_missing_questions_and_memory_are_noted(self):
        row = self._check(AnswerRules(memory=True, reports=frozenset({5})))
        self.assertEqual(row["status"], "review")
        self.assertEqual(row["notes"], [
            "REVIEW: No message from the conversation memory was observed.",
            "REVIEW: Missing report questions: [5]"])

    def test_error_fails_or_is_reviewed(self):
        def check(number, turn):
            raise RuntimeError("Wrong page.")

        rules = AnswerRules(check=check)
        self.assertEqual(self._check(rules)["status"], "failed")
        row = self._check(rules, strict=False)
        self.assertEqual((row["status"], row["error"]),
                         ("review", "Wrong page."))

    def test_changed_recording_is_refused(self):
        store = FeedbackStore(self.root)
        store.path.parent.mkdir(exist_ok=True)
        store.path.write_text("{", encoding="utf-8")
        self.assertEqual(self._check(AnswerRules())["status"], "failed")

    def test_only_new_replays_are_checked(self):
        with self._model():
            self.experiment.replay(self.target)
        stem = self.target.name.removesuffix("_replay")
        rules = {stem: AnswerRules(), "other": AnswerRules()}
        rows = check_replays(rules, self.target.parent, [
            {"experiment": f"{stem}_original", "replay_status": "completed"},
            {"experiment": "other_original", "replay_status": "completed"},
            {"experiment": "free_original", "replay_status": "completed"}])
        self.assertEqual([(row["experiment"], row["status"])
                          for row in rows],
                         [(stem, "verified"), ("other", "failed")])
        self.assertEqual(check_replays(rules, self.target.parent, [
            {"experiment": f"{stem}_original", "replay_status": "error"},
        ])[0]["status"], "not_run")


if __name__ == "__main__":
    unittest.main()
