"""Verify certificates of references, without models.

A certificate may only be written by the KíLín of the baseline, right after a
recording, and it must not fit any more when something has changed.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import kilin
from kilin.system_testing import Experiment, baseline
from kilin.system_testing.baseline import (
    Baseline, certified_sources, identify_runtime, publish_baseline,
    recipe_identity, reference_models, verify_reference, verify_replay_rows,
    verify_runtime,
)

COMMIT = "1" * 40
RUNTIME = {"kilin_version": kilin.__version__, "package_sha256": "a" * 64,
           "git_revision": COMMIT, "git_dirty": False}
STEM = "010_hello"


class TestRuntime(unittest.TestCase):

    def setUp(self):
        self.runtime = dict(RUNTIME)
        self.baseline = Baseline(kilin.__version__, COMMIT, (STEM,),
                                 kilin.PROJECT_TYPE_SCHEMA_VERSION, 1)
        patcher = patch.object(baseline, "_environment",
                               lambda: dict(self.runtime))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_exactly_this_checkout(self):
        runtime = identify_runtime(self.baseline)
        self.assertEqual(runtime, RUNTIME)
        self.assertEqual(
            identify_runtime(self.baseline, kilin.__version__), RUNTIME)
        verify_runtime(self.baseline, runtime)
        for changes in ({"git_revision": "2" * 40}, {"git_dirty": True},
                        {"git_dirty": None}):
            with self.subTest(changes=changes):
                self.runtime = {**RUNTIME, **changes}
                with self.assertRaisesRegex(RuntimeError, "unmodified"):
                    identify_runtime(self.baseline)

    def test_another_version_or_contract(self):
        with self.assertRaisesRegex(RuntimeError, "Expected KíLín 0.0.1"):
            identify_runtime(replace(self.baseline, version="0.0.1"))
        with self.assertRaisesRegex(RuntimeError, "Expected KíLín"):
            identify_runtime(self.baseline, "0.0.1")
        for changes in ({"tool_api": 0}, {"project_type_schema": 0}):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(RuntimeError, "contracts"):
                    identify_runtime(replace(self.baseline, **changes))
        # A suite without plugins does not need to name them.
        identify_runtime(replace(
            self.baseline, tool_api=None, project_type_schema=None))

    def test_other_process_with_changed_files(self):
        with self.assertRaisesRegex(RuntimeError, "differs"):
            verify_runtime(self.baseline, {
                **RUNTIME, "package_sha256": "b" * 64})

    def test_installed_package_is_compared_with_its_own_record(self):
        self.runtime.update(git_revision=None, git_dirty=None)
        # The tests run a checkout, which is no published package.
        with self.assertRaisesRegex(
                RuntimeError, "installed distribution|recorded file hashes|"
                "Modified installed file"):
            identify_runtime(self.baseline)


class TestCertificate(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.workspaces = self.root / "workspaces"
        fixtures = self.workspaces / f"{STEM}_fixtures"
        fixtures.mkdir(parents=True)
        for path, text in (
                (self.workspaces / f"{STEM}_generator.ipynb", "{}"),
                (self.workspaces / f"{STEM}_reference.json", "receipt"),
                (fixtures / "notes.txt", "Notes"),
                (fixtures / ".DS_Store", "x"),
                (self.root / "suite.py", "SUITE = 1")):
            path.write_text(text, encoding="utf-8")
        self.baseline = Baseline(kilin.__version__, COMMIT, (STEM,))
        for name, value in (
                ("verify_runtime", lambda *arguments: None),
                ("reference_models", lambda *arguments: {"chat": "m"})):
            patcher = patch.object(baseline, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _publish(self, inputs=None):
        publish_baseline(
            self.baseline, self.workspaces, STEM, RUNTIME, "torch",
            inputs or recipe_identity(self.workspaces, STEM))

    def test_recording_from_before_is_never_certified(self):
        with self.assertRaisesRegex(RuntimeError, "Historical/unproven"):
            verify_reference(self.workspaces, STEM, RUNTIME, "torch")
        self._publish()
        verify_reference(self.workspaces, STEM, RUNTIME, "torch")
        with self.assertRaises(FileExistsError):
            self._publish()
        self.assertEqual(certified_sources(self.workspaces, [STEM, "x"]), {
            STEM: {"version": kilin.__version__, "git_revision": COMMIT,
                   "git_dirty": False}})

    def test_every_input_belongs_to_the_certificate(self):
        inputs = recipe_identity(self.workspaces, STEM)
        self.assertEqual(list(inputs), [
            "suite.py", f"workspaces/{STEM}_fixtures/notes.txt",
            f"workspaces/{STEM}_generator.ipynb"])
        self._publish()
        for name in (*inputs, f"workspaces/{STEM}_reference.json"):
            with self.subTest(name=name):
                path = self.root / name
                before = path.read_bytes()
                path.write_bytes(before + b" ")
                with self.assertRaisesRegex(RuntimeError, "does not match"):
                    verify_reference(self.workspaces, STEM, RUNTIME, "torch")
                path.write_bytes(before)
        for runtime, backend in (({**RUNTIME, "git_dirty": True}, "torch"),
                                 (RUNTIME, "mlx")):
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                verify_reference(self.workspaces, STEM, runtime, backend)

    def test_recipe_must_not_change_while_it_runs(self):
        inputs = recipe_identity(self.workspaces, STEM)
        (self.workspaces / f"{STEM}_generator.ipynb").write_text("[]")
        with self.assertRaisesRegex(RuntimeError, "changed during"):
            self._publish(inputs)

    def test_links_are_refused(self):
        fixtures = self.workspaces / f"{STEM}_fixtures"
        try:
            (fixtures / "link.txt").symlink_to(self.root / "suite.py")
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"File links are unavailable: {error}")
        with self.assertRaisesRegex(ValueError, "Linked fixture"):
            recipe_identity(self.workspaces, STEM)

    def test_unreadable_certificate_names_no_source(self):
        for text in ("[]", "{", '{"runtime": 1}'):
            (self.workspaces / f"{STEM}_baseline.json").write_text(text)
            self.assertEqual(certified_sources(self.workspaces, [STEM]), {})


class TestRecordedIdentity(unittest.TestCase):

    def test_models_are_read_from_the_recording(self):
        def event(kind, **details):
            return SimpleNamespace(event_type=kind, details=details)

        create = SimpleNamespace(kind="create_project", matching=lambda _: [
            event("gui.project.configuration.effective", profile={
                "backend": "mlx", "chat_mlx": "c", "embedding_mlx": "e",
                "chat_torch": "other"}, router_models={"mlx": "r"})])
        report = SimpleNamespace(
            raise_for_errors=lambda: None, operations=(create,), events=(
                event("trace.started", environment={
                    "packages": {"kilin": kilin.__version__}}),
                event("other")))
        with patch.object(Experiment, "validate", lambda self: report):
            self.assertEqual(
                reference_models(Path("w"), "demo", RUNTIME, "mlx"),
                {"backend": "mlx", "chat": "c", "embedding": "e",
                 "router_models": {"mlx": "r"}})
            with self.assertRaisesRegex(RuntimeError, "backend differs"):
                reference_models(Path("w"), "demo", RUNTIME, "torch")
            with self.assertRaisesRegex(RuntimeError, "package versions"):
                reference_models(Path("w"), "demo",
                                 {"kilin_version": "0.0.1"}, "mlx")

    def test_replay_must_record_the_same_kilin(self):
        row = {"experiment": "demo_original", "replay_status": "completed",
               "replay_execution": {"status": "recorded", "recorded": {
                   "environment": {**RUNTIME, "plugins": {}}}}}
        self.assertEqual(verify_replay_rows([row], RUNTIME), [])
        self.assertEqual(verify_replay_rows([row], {
            **RUNTIME, "git_revision": "2" * 40}), ["demo_original"])
        row["replay_execution"]["status"] = "error"
        self.assertEqual(verify_replay_rows([row], RUNTIME),
                         ["demo_original"])
        row["replay_status"] = "error"
        self.assertEqual(verify_replay_rows([row], RUNTIME), [])


if __name__ == "__main__":
    unittest.main()
