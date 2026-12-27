"""Exercise shared recipe execution through the recorded engine."""

# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin.system_testing import Experiment, inspect_receipt, receipt_path
from kilin.system_testing.generation import (
    Recorder, generate_reference, reference_overview,
)
from tests.kilin.system_testing import _replay_support as replay_fixtures


class TestGeneration(unittest.TestCase):
    """The common recipe runner owns publication and failure boundaries."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspaces = self.root / "workspaces"
        self.workspaces.mkdir()
        self.original = self.workspaces / "recipe_original"
        self.staged = self.root / "_recordings" / "recipe_recording"
        self.settings = {
            "backend": "mlx", "allow_download": False,
            "temperature": 0.0, "thinking": False,
            "max_new_tokens": 128,
        }

    def generate(self, record, *, operations=None, coverage=None):
        return generate_reference(
            self.root, "recipe", "writing", self.settings,
            operations or ["create_project", "ask", "close_project"],
            record, coverage or (lambda recorder, report: None),
        )

    def test_recipe_publishes_valid_reference(self):
        fixture = replay_fixtures.ReplayFixture()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.engine.close()

        def record(recorder):
            recorder.open()
            recorder.ask("Q01", "What is saved?", terms=("unseen-term",))

        with fixture._model():
            recorder, report = self.generate(record)
        self.assertTrue(report.valid, report.issues)
        self.assertEqual(recorder.directory, self.original)
        self.assertFalse(self.staged.exists())
        self.assertEqual(report.workspace, self.original)
        receipt = inspect_receipt(self.original, report)
        self.assertEqual(receipt["status"], "unchanged")
        self.assertTrue(any("unseen-term" in row for row in
                            receipt["coverage"]))
        self.assertIn("What is saved?", reference_overview(recorder, report))

    def test_recipe_records_model_save_and_incomplete_question(self):
        fixture = replay_fixtures.ReplayFixture()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.engine.close()

        def record(recorder):
            recorder.open()
            settings = recorder.save_llm_settings(
                "unloaded/model", "mlx", True, {"seed": 42},
            )
            self.assertEqual(settings, {"seed": 42})
            recorder.ask("Q01", "Truncated",
                         expected_completion="incomplete")
            recorder.save_llm_settings("unloaded/model", "mlx", True, {})
            recorder.ask("Q02", "Next", expected_completion="complete")

        with fixture._model("incomplete"):
            recorder, report = self.generate(record, operations=[
                "create_project", "save_llm_settings", "ask",
                "save_llm_settings", "ask", "close_project",
            ])
            replayed = Experiment(self.original).replay()
        self.assertEqual(len(replayed.turn_uuids), 2)
        self.assertTrue(replayed.validation.valid)
        comparison = Experiment(self.original).compare(replayed.workspace)
        self.assertTrue(comparison.complete, comparison.data["alignment"])
        question = next(row["question"] for row in
                        comparison.data["operations"] if row["kind"] == "ask")
        self.assertEqual(question["completion"]["original"],
                         question["completion"]["replayed"])
        self.assertTrue(report.valid, report.issues)
        self.assertEqual(recorder.results[0]["completion"]["reason"],
                         "token_limit")
        self.assertIsNone(recorder.results[1]["completion"])
        self.assertIn("incomplete: token_limit",
                      reference_overview(recorder, report))

    def test_recipe_regenerates_an_answer(self):
        fixture = replay_fixtures.ReplayFixture()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.engine.close()

        def record(recorder):
            recorder.open()
            recorder.ask("Q01", "What is saved?")
            turn = recorder.regenerate(
                "Q02", generation_settings={"temperature": 0.7}, seed=5,
                terms=("unseen-term",))
            self.assertEqual((turn.parameters["temperature"],
                              turn.parameters["seed"]), (0.7, 5))

        with fixture._model():
            recorder, report = self.generate(record, operations=[
                "create_project", "ask", "regenerate", "close_project"])
        self.assertTrue(report.valid, report.issues)
        first, second = recorder.results
        self.assertEqual((first["id"], second["id"]), ("Q01", "Q02"))
        self.assertEqual(second["question"], first["question"])
        self.assertEqual(second["hints"], ["Expected text: unseen-term"])

    def test_recipe_moves_the_project_and_opens_it_again(self):
        fixture = replay_fixtures.ReplayFixture()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.engine.close()

        def record(recorder):
            recorder.open()
            recorder.ask("Q01", "What is saved?")
            chat = recorder.active_id()
            recorder.rename()
            self.assertEqual(recorder.directory, self.staged.with_name(
                "recipe_relocated_recording"))
            self.assertFalse(self.staged.exists())
            recorder.engine.close()
            recorder.resume(chat)
            recorder.ask("Q02", "And now?", intent="another",
                         require=("plan",), source_names=("a.pdf",))

        with fixture._model():
            recorder, report = self.generate(record, operations=[
                "create_project", "ask", "close_project",
                "open_project", "close_project",
                "open_project", "ask", "close_project"])
        self.assertTrue(report.valid, report.issues)
        self.assertEqual(recorder.directory, self.original)
        intent = recorder.results[1]["intent"]
        self.assertEqual(recorder.results[1]["hints"], [
            "Expected evidence file: a.pdf",
            f"Expected intent another; observed {intent}",
            "Planned plan interaction not exercised"])

    def test_unexpected_history_is_not_published(self):
        fixture = replay_fixtures.ReplayFixture()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.engine.close()
        with fixture._model(), self.assertRaisesRegex(
                RuntimeError, "Unexpected command history"):
            self.generate(lambda recorder: recorder.open())
        self.assertFalse(self.original.exists())
        self.assertFalse(receipt_path(self.original).exists())
        self.assertTrue(self.staged.is_dir())

    def _assert_nothing_replaces(self, make):
        """Refuse a recording, whichever of its paths exists already.

        ``make`` puts something at a path.

        """

        for path in (self.original, self.workspaces / "recipe_replay",
                     self.staged,
                     self.staged.with_name("recipe_relocated_recording"),
                     receipt_path(self.original)):
            with self.subTest(path=path.name):
                path.parent.mkdir(exist_ok=True)
                make(path)
                before = path.lstat()
                with (
                    patch("kilin.system_testing.generation.Recorder") as new,
                    self.assertRaises(FileExistsError),
                ):
                    self.generate(Mock())
                new.assert_not_called()
                after = path.lstat()
                for value in ("st_ino", "st_size", "st_mtime_ns"):
                    self.assertEqual(getattr(after, value),
                                     getattr(before, value))
                if stat.S_ISDIR(after.st_mode):
                    path.rmdir()
                else:
                    path.unlink()

    def test_no_file_or_folder_is_replaced(self):
        self._assert_nothing_replaces(
            lambda path: path.write_text("Mine", encoding="utf-8"))
        self._assert_nothing_replaces(Path.mkdir)

    def test_no_link_to_a_missing_file_is_replaced(self):
        missing = self.root / "missing"
        try:
            (self.root / "link").symlink_to(missing)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"Cannot create a symbolic link: {error}")
        self._assert_nothing_replaces(lambda path: path.symlink_to(missing))
        self.assertFalse(missing.exists())

    def test_failure_closes_engine_and_preserves_staging(self):
        def fail(recorder):
            self.staged.mkdir()
            (self.staged / "partial.txt").write_text("partial",
                                                     encoding="utf-8")
            raise RuntimeError("Recipe failed")

        with patch("kilin.system_testing.generation.Recorder") as r:
            with self.assertRaisesRegex(RuntimeError, "Recipe failed"):
                self.generate(fail)
            r.return_value.engine.close.assert_called_once_with()
        self.assertFalse(self.original.exists())
        self.assertFalse(receipt_path(self.original).exists())
        self.assertTrue((self.staged / "partial.txt").is_file())

    def test_rejects_invalid_stem(self):
        for stem in ("", "..", "a/b", "a\\b", "a:b", "a_original"):
            with self.subTest(stem=stem):
                with self.assertRaises(ValueError):
                    generate_reference(self.root, stem, "writing",
                                       self.settings, [], Mock(), Mock())
        self.assertFalse((self.root / "_recordings").exists())

    def test_interactions_require_explicit_unique_local_approval(self):
        with patch("kilin.gui.engine.ChatEngine"):
            recorder = Recorder(self.staged, self.staged, "writing",
                                self.settings)
        recorder.plans = {"local": "quick"}
        recorder.prompt = ("plan", {"tool": "local"})
        self.assertEqual(recorder.read_command(), {
            "action": "plan_choice", "choice": "quick"})
        recorder.prompt = ("plan", {"tool": "local", "operation": "web"})
        with self.assertRaisesRegex(RuntimeError, "manual review"):
            recorder.read_command()
        recorder.options = {"Which?": "A"}
        recorder.prompt = ("choice", {"question": "Which?",
                                      "options": ["A1", "A2"]})
        with self.assertRaisesRegex(RuntimeError, "Unapproved choice"):
            recorder.read_command()
        recorder.options = {"Which?": "B"}
        recorder.prompt = ("choice", {"question": "Which?",
                                      "options": ["A1", "A2", "B"]})
        self.assertEqual(recorder.read_command(), {
            "action": "plan_choice", "choice": "option:2"})
        self.assertEqual(recorder.responses, [
            ("plan", "local", "quick"), ("choice", "Which?", "B")])
        recorder.prompt = ("plan", {"tool": "other"})
        with self.assertRaisesRegex(RuntimeError, "Unapproved plan"):
            recorder.read_command()
        # Each question has one answer.
        with self.assertRaisesRegex(RuntimeError, "without a prompt"):
            recorder.read_command()

    def test_command_fails_with_what_the_engine_reported(self):
        with patch("kilin.gui.engine.ChatEngine"):
            recorder = Recorder(self.staged, self.staged, "writing",
                                self.settings)
        plan = {"event": "answer_phase", "phase": "processing",
                "plan": {"tool": "local"}}
        for events, reason in (
            ([{"event": "error", "message": "No model."}], "No model"),
            ([{"event": "outline", "error": "No chat."}], "No chat"),
            ([{"event": "answer_cancelled"}], "answer_cancelled"),
            # A question that nobody answered, and two at the same time.
            ([plan, {"event": "answered"}], "local"),
            ([plan, plan], "Overlapping interaction prompts"),
            ([{"event": "opened"}],
             "Missing acknowledgement: answered"),
        ):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(RuntimeError, reason):
                    recorder.call(lambda given=events: [
                        recorder.observe(event) for event in given],
                        expected="answered")
        # An earlier failure does not count for the next command.
        recorder.call(lambda: recorder.observe({"event": "answered"}),
                      expected="answered")


if __name__ == "__main__":
    unittest.main()
