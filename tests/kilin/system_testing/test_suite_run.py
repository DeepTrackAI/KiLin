"""Verify the order of a run and what it reports, without models.

Results of the replays are given. The order, the checks, the transcripts, the
summaries and the bundle are those of a real run.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import kilin
from kilin.system_testing import baseline, batch, suite_run
from kilin.system_testing.baseline import Baseline
from kilin.system_testing.suite_run import RunSettings, SuiteRun
from tests.kilin.system_testing._suite_support import (
    FIRST, SECOND, RecipesFixture,
)

SOURCE = {"path": "kilin", "version": "0.1.0", "package_sha256": "0" * 64,
          "git_revision": "1" * 40, "git_branch": "topic",
          "git_dirty": False}
INVENTORY = {
    "versions": {"application": {"version": "0.1.0"}},
    "kilin_source": SOURCE, "suite_source": {
        "path": "suite", "git_revision": "2" * 40, "git_branch": "tests",
        "git_dirty": True},
    "python": "3", "platform": "any", "preferences": {}}


class RunFixture(RecipesFixture):
    """Run the small suite, and note what is replayed."""

    def setUp(self):
        """Replace the replays and what they would tell about KíLín."""
        super().setUp()
        self.rows, self.source_error, self.changes_after = {}, None, 0
        self.real_run_batch = batch.run_batch
        for owner, name, value in (
                (batch, "run_batch", self._run_batch),
                (batch, "save_batch_summary", self._save_batch),
                (suite_run, "kilin_source", self._source),
                (suite_run, "runtime_inventory", lambda root: INVENTORY),
                (suite_run, "batch_overview",
                 lambda *arguments, **options: "overview")):
            self.replace(owner, name, value)

    def _run_batch(self, originals, root, **options):
        """Stand for the replay of one experiment."""
        if not originals:
            self.calls.append(("settings", options))
            return {}, []
        original, = originals
        stem = original.name.removesuffix("_original")
        self.calls.append((stem, options))
        if stem in self.failing:
            raise self.failing[stem]
        return {}, [{
            "experiment": original.name, "replay_status": "completed",
            "execution_status": "complete", "issue_counts": {"review": 0},
            **self.rows.get(stem, {})}]

    def _save_batch(self, folder, rows, **options):
        """Note that the summary of the replays was saved."""
        self.calls.append(("save_batch", options))
        return (folder / "_batch_summary.json",)

    def _source(self):
        """Return the source, or an error after so many experiments."""
        if (self.source_error is not None and self.calls
                and len(self.started()) >= self.changes_after):
            raise RuntimeError(self.source_error)
        return dict(SOURCE)

    def started(self):
        """List what was started, without the check of the settings."""
        return [name for name in super().started() if name != "settings"]

    def create(self, **settings):
        """Begin a run that records what is missing."""
        with redirect_stdout(StringIO()) as output:
            run = SuiteRun(self.suite, RunSettings(
                **{"run_generators": True, **settings}))
        self.output = output.getvalue()
        return run

    def run_all(self, **settings):
        """Run everything, and return the run with its saved summary."""
        run = self.create(**settings)
        with redirect_stdout(StringIO()) as output:
            run.run()
            self.assertEqual(run.review(), "overview")
            run.save_summary()
        self.output += output.getvalue()
        path = self.workspaces / "_suite_summary.json"
        self.text = path.with_suffix(".md").read_text(encoding="utf-8")
        return run, json.loads(path.read_text(encoding="utf-8"))


class TestSuiteRun(RunFixture):

    def test_every_experiment_is_replayed_with_the_same_settings(self):
        run, summary = self.run_all()
        self.assertEqual(self.started(), [FIRST, SECOND, "save_batch"])
        calls = dict(self.calls)
        self.assertEqual(calls[FIRST], calls["settings"])
        self.assertEqual(calls[FIRST], calls[SECOND])
        self.assertEqual(calls[FIRST]["interaction_policy"], "strict")
        self.assertEqual(calls[FIRST]["evaluation"], {
            "embedding_model": None, "embedding_backend": "mlx",
            "embedding_revision": None})
        self.assertEqual(run.status, "completed")
        self.assertEqual(summary["ordinary_batch"]["status"], "completed")
        self.assertEqual(summary["accounting"], {
            "selected": 2, "eligible": 2, "batch_rows": 2,
            "fresh_replays": 2, "not_processed": []})
        self.assertEqual(summary["transcripts"], {
            "status": "completed", "error": None, "updated": 3,
            "experiments_failed": []})
        self.assertIn("Fresh completed replays: 2/2", self.output)

    def test_summary_names_what_ran(self):
        _, summary = self.run_all()
        self.assertEqual(summary["runtime"]["kilin_source"], SOURCE)
        self.assertIsNone(summary["kilin_source_error"])
        self.assertIn("KíLín: 0.1.0 (topic @ 1111111, clean)", self.text)
        self.assertIn("System tests: tests @ 2222222, with local changes",
                      self.text)
        self.assertIn("KíLín: 0.1.0 (topic @ 1111111, clean)", self.output)

    def test_changed_code_starts_no_further_experiment(self):
        for done, started, transcripts in (
                (0, [], "not_run"), (1, [FIRST], "partial"),
                (2, [FIRST, SECOND], "completed")):
            with self.subTest(done=done):
                self.calls.clear()
                self.source_error = "KíLín changed on disk"
                self.changes_after = done
                run, summary = self.run_all()
                self.assertEqual([name for name in self.started()
                                  if name != "save_batch"], started)
                self.assertEqual(run.status, "blocked")
                # What was finished before keeps its result.
                self.assertEqual(
                    [row["experiment"] for row in run.results],
                    [f"{stem}_original" for stem in started])
                self.assertEqual(summary["transcripts"]["status"],
                                 transcripts)
                self.assertEqual(summary["kilin_source_error"],
                                 self.source_error)
                self.assertIn("CRITICAL: KíLín changed on disk", self.text)

    def test_one_experiment_is_finished_before_the_next(self):
        self.recipe("015_new")
        order = []

        def note(stage):
            def noted(rules, workspaces, rows, strict=False):
                self.assertFalse(strict)
                order.append((stage, rows[0]["experiment"]))
                return []
            return noted

        def export(workspaces, *, stems, results, comparisons, errors):
            order.append(("transcript", *stems, self.started()[-1],
                          len(results)))
            return [workspaces / f"{stems[0]}.md", workspaces / "README.md"]

        with patch.multiple(
                suite_run, check_replay_sources=note("sources"),
                check_replays=note("answers"), export_transcripts=export):
            _, summary = self.run_all()
        self.assertEqual(self.started(), [
            FIRST, "record 015_new", "015_new", SECOND, "save_batch"])
        self.assertEqual(order, [
            event for stem in (FIRST, "015_new", SECOND) for event in (
                ("sources", f"{stem}_original"),
                ("answers", f"{stem}_original"),
                ("transcript", stem, stem, 1))])
        # The index is written each time, but it is one file.
        self.assertEqual(summary["transcripts"]["updated"], 4)

    def test_interrupted_run_keeps_what_is_finished(self):
        self.failing[SECOND] = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_all()
        self.assertEqual(sorted(
            path.name for path in (self.root / "transcripts").iterdir()),
            [f"{FIRST}.md", "README.md"])
        self.assertFalse((self.workspaces / "_suite_summary.json").exists())

    def test_page_that_cannot_be_written(self):
        real = suite_run.export_transcripts

        def export(workspaces, *, stems, **options):
            if stems == [FIRST]:
                raise OSError("disk full")
            return real(workspaces, stems=stems, **options)

        with patch.object(suite_run, "export_transcripts", export):
            _, summary = self.run_all()
        self.assertEqual(self.started(), [FIRST, SECOND, "save_batch"])
        self.assertEqual(summary["transcripts"], {
            "status": "failed", "error": f"{FIRST}: disk full", "updated": 2,
            "experiments_failed": []})
        self.assertEqual(summary["ordinary_batch"]["status"], "completed")

    def test_errors_do_not_stop_the_other_experiments(self):
        self.failing[FIRST] = RuntimeError("replay failed")
        run, summary = self.run_all()
        self.assertEqual(self.started(), [FIRST, SECOND, "save_batch"])
        found = summary["ordinary_batch"]
        self.assertEqual(found["status"], "blocked")
        self.assertEqual(found["errors"], [
            {"experiment": FIRST, "error": "replay failed"}])
        self.assertEqual(summary["accounting"]["not_processed"], [FIRST])
        self.assertIn(f"{FIRST} batch error: replay failed\n", self.text)
        self.assertIn(f"CRITICAL: {FIRST}: replay failed", self.output)
        self.failing[SECOND] = RuntimeError("as well")
        run, _ = self.run_all()
        self.assertEqual([row["error"] for row in run.errors],
                         ["replay failed", "as well"])

    def test_status_tells_failures_from_differences(self):
        for row, settings, status in (
                ({"issue_counts": {"review": 3}}, {}, "completed"),
                ({"execution_status": "blocked", "replay_status": "error"},
                 {}, "blocked"),
                ({"execution_status": "diagnostic"}, {}, "diagnostic"),
                ({}, {"interaction_policy": "diagnostic"}, "diagnostic")):
            with self.subTest(row=row, settings=settings):
                self.calls.clear()
                self.rows[SECOND] = row
                run, summary = self.run_all(**settings)
                self.assertEqual(run.status, status)
                self.assertEqual(
                    summary["interaction_policy"],
                    settings.get("interaction_policy", "strict"))
        self.rows[SECOND] = {"issue_counts": {"review": 3}}
        self.run_all()
        self.assertIn("Experiments needing review: 1", self.text)

    def test_rule_that_is_broken_blocks_the_run(self):
        row = {"experiment": SECOND, "status": "failed", "notes": [],
               "error": "Unauthorized path"}
        for name in ("check_replay_sources", "check_replays"):
            with self.subTest(name=name), patch.object(
                    suite_run, name, lambda *a, **o: [row]):
                run, _ = self.run_all()
                self.assertEqual(run.status, "blocked")
                self.assertIn("Unauthorized path", self.text)
                self.assertIn("CRITICAL: Unauthorized path", self.output)

    def test_analysis_and_generation_only(self):
        run, summary = self.run_all(run_replay=False, run_generators=False)
        self.assertEqual(self.started(), [FIRST, SECOND, "save_batch"])
        self.assertIs(dict(self.calls)[FIRST]["run_replay"], False)
        self.assertEqual(summary["mode"], "analysis_only")
        self.assertIsNone(summary["interaction_policy"])
        self.calls.clear()
        run, summary = self.run_all(run_replay=False)
        self.assertEqual(self.started(), [])
        self.assertEqual((summary["mode"], run.status),
                         ("generation_only", "not_run"))

    def test_without_references_there_is_nothing_to_replay(self):
        for path in self.originals:
            path.rmdir()
        self.recipe(FIRST)
        run, _ = self.run_all(run_generators=False)
        self.assertEqual(self.started(), [])
        self.assertEqual(run.status, "not_run")
        self.assertEqual(run.generation[0]["reason"],
                         "RUN_GENERATORS is False; no original")

    def test_earlier_summary_is_kept_if_it_should_be(self):
        path = self.workspaces / "_suite_summary.json"
        path.with_suffix(".md").write_text("Old", encoding="utf-8")
        path.write_text('{"old": true}', encoding="utf-8")
        _, summary = self.run_all(overwrite_reports=False)
        self.assertEqual(summary, {"old": True})
        self.assertIn("already exists", self.output)
        run = self.create(save_reports=False)
        self.assertEqual(run.save_summary(), [])


class TestSettings(RunFixture):

    def test_wrong_settings_stop_before_the_first_experiment(self):
        with patch.object(batch, "run_batch", self.real_run_batch):
            for settings, message in (
                    ({"experiments": [FIRST, "020_paper"]}, "020_paper"),
                    ({"existing_original": "replace"}, "skip or error"),
                    ({"existing_replay": "replace"},
                     "retain, archive, or error"),
                    ({"interaction_policy": "loose"},
                     "[Ii]nteraction policy"),
                    ({"backend": "cuda"}, "mlx or torch"),
                    ({"baseline_version": "0.1.0"}, "names no baseline")):
                with self.subTest(settings=settings):
                    with self.assertRaisesRegex(ValueError, message):
                        self.create(**settings)
        self.assertEqual(self.started(), [])

    def test_damaged_recipe_stops_only_a_run_that_needs_it(self):
        self.recipe(FIRST, ["1 +"])
        with self.assertRaisesRegex(ValueError, "suite is damaged(.|\n)*"
                                    "010_hello_generator.ipynb, cell 1"):
            self.create()
        self.assertEqual(self.create(experiments=[SECOND]).selected,
                         [SECOND])
        self.assertIn("Selected experiments: 1", self.output)

    def test_defaults_of_a_run(self):
        settings = RunSettings()
        self.assertEqual((settings.mode, settings.interaction_policy,
                          settings.run_generators),
                         ("replay", "strict", False))
        self.assertEqual(replace(
            settings, backend="torch").evaluation["embedding_backend"],
            "torch")


class TestReferences(RunFixture):

    def test_missing_references_are_recorded_and_replayed(self):
        for stem in ("040_memory", "030_sources"):
            self.recipe(stem)
        run, _ = self.run_all()
        self.assertEqual(self.started(), [
            FIRST, SECOND, "record 030_sources", "030_sources",
            "record 040_memory", "040_memory", "save_batch"])
        self.assertEqual(dict(self.calls)["record 030_sources"], "mlx")
        self.assertEqual([row["status"] for row in run.generation],
                         ["skipped", "skipped", "completed", "completed"])

    def test_recipe_that_fails(self):
        self.recipe("030_sources")
        self.failing["record 030_sources"] = RuntimeError("model failed")
        run, _ = self.run_all()
        self.assertEqual(run.generation[-1]["error"], "model failed")
        self.assertEqual((run.status, len(run.results)), ("blocked", 2))
        self.assertIn("030_sources generation: failed model failed",
                      self.text)

    def test_reference_that_cannot_be_used_is_not_replayed(self):
        self.recorded_backend = "torch"
        run, summary = self.run_all()
        self.assertTrue(all("Original uses torch" in row["error"]
                            for row in run.generation))
        self.assertEqual(self.started(), [])
        self.assertEqual(summary["accounting"]["not_processed"],
                         [FIRST, SECOND])

    def test_notes_of_the_recipes_are_shown(self):
        self.publish(self.originals[0], [
            "Files are unchanged.", "REVIEW: Q01 has no evidence."])
        _, summary = self.run_all(run_replay=False)
        self.assertEqual(summary["reference_coverage"], {
            "references_needing_review": 1, "findings": 1, "unavailable": 1})
        self.assertIn("  - REVIEW: Q01 has no evidence.\n", self.text)
        self.assertNotIn("Files are unchanged.", self.text)


class TestBaselineRun(RunFixture):

    def setUp(self):
        super().setUp()
        self.suite = replace(self.suite, baseline=Baseline(
            kilin.__version__, "1" * 40, (FIRST, "030_sources")))
        self.runtime = {"kilin_version": kilin.__version__,
                        "git_revision": "1" * 40, "git_dirty": False}
        self.replace(baseline, "_environment", lambda: dict(self.runtime))
        self.replace(baseline, "reference_models", lambda *arguments: {})

    def execute(self, path, timeout=-1, *, backend=None, runtime=None,
                inputs=None):
        """Certify the reference like the kernel of a recipe does."""
        super().execute(path, timeout, backend=backend)
        baseline.publish_baseline(
            self.suite.baseline, self.workspaces,
            path.name.removesuffix("_generator.ipynb"), runtime, backend,
            inputs)

    def test_only_certified_references_are_replayed(self):
        self.recipe(FIRST)
        self.recipe("030_sources")
        self.publish(self.originals[0])
        self.rows["030_sources"] = {"replay_execution": {
            "status": "recorded", "recorded": {
                "environment": self.runtime}}}
        with patch.object(suite_run, "check_replays",
                          return_value=[]) as check:
            run, summary = self.run_all(baseline_version=kilin.__version__)
        # The baseline itself has to follow the rules of the suite.
        self.assertIs(check.call_args.kwargs["strict"], True)
        self.assertEqual(run.selected, [FIRST, "030_sources"])
        self.assertIn("Historical/unproven", run.generation[0]["error"])
        self.assertEqual(run.generation[1]["status"], "completed")
        self.assertEqual(self.started(), [
            "record 030_sources", "030_sources", "save_batch"])
        self.assertEqual(summary["baseline"], self.runtime)
        # The reference is there now, and certified.
        run, _ = self.run_all(baseline_version=kilin.__version__,
                              experiments=["030_sources"])
        self.assertEqual(run.status, "completed")

    def test_replay_by_another_kilin_is_found(self):
        self.recipe("030_sources")
        run, summary = self.run_all(baseline_version=kilin.__version__,
                                    experiments=["030_sources"])
        self.assertEqual(run.status, "blocked")
        self.assertEqual(
            summary["ordinary_batch"]["baseline_identity_failures"],
            ["030_sources_original"])

    def test_experiment_outside_the_baseline_is_unknown(self):
        with self.assertRaisesRegex(ValueError, "020_papers"):
            self.create(baseline_version=kilin.__version__,
                        experiments=[SECOND])
        with self.assertRaisesRegex(RuntimeError, "Expected KíLín"):
            self.create(baseline_version="0.0.1")


class TestBundle(RunFixture):

    def _write(self, *names):
        for name in names:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")

    def _names(self, path):
        with ZipFile(path) as bundle:
            return (json.loads(bundle.read("MANIFEST.json")),
                    set(bundle.namelist()))

    def test_bundle_has_everything_about_the_run(self):
        stem = f"workspaces/{FIRST}"
        expected = {
            "workspaces/_suite_summary.json",
            "workspaces/_suite_summary.md", "workspaces/_batch_summary.json",
            f"{stem}_baseline.json", f"{stem}_generator.ipynb",
            f"{stem}_comparison.json", f"{stem}_reference.json",
            f"{stem}_original/logs/traces/project.json",
            f"comments/{FIRST}_gv.json", f"transcripts/{FIRST}.md"}
        self.recipe(FIRST)
        run = self.create(experiments=[FIRST])
        self._write(*expected, f"comments/{SECOND}_gv.json",
                    f"workspaces/{SECOND}_baseline.json")
        (self.root / f"{stem}_baseline.json").write_text(json.dumps({
            "runtime": {"kilin_version": "0.0.9", "git_revision": "4" * 40,
                        "git_dirty": False}}), encoding="utf-8")
        with redirect_stdout(StringIO()) as output:
            path = run.save_bundle()
            small = run.save_bundle(traces=False)
        self.assertIn("Run bundle:", output.getvalue())
        # Only the certificate tells which commit recorded the reference.
        self.assertEqual(path.name, "KiLin 0.0.9 4444444 vs KiLin 0.1.0 "
                                    "topic 1111111.zip")
        manifest, names = self._names(path)
        self.assertEqual(names, {"MANIFEST.json", *expected})
        self.assertEqual(manifest["suite"]["path"], str(self.root))
        self.assertEqual(names - self._names(small)[1], {
            f"{stem}_original/logs/traces/project.json"})

    def test_bundle_that_cannot_be_saved_is_reported(self):
        run = self.create()
        Path(self.root / "_run_bundles").write_text("no folder")
        with redirect_stdout(StringIO()) as output:
            self.assertIsNone(run.save_bundle())
        self.assertIn("REVIEW: Run bundle not saved", output.getvalue())


if __name__ == "__main__":
    unittest.main()
